"""Compare raw image counts with the actual weighted training sampler."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .contracts import (
    ALLOWED_NEG_CATEGORIES, ALLOWED_ORIENTATIONS, ALLOWED_SAMPLE_TYPES, ALLOWED_SCENE_TAGS,
    ALLOWED_SPLITS, ALLOWED_STYLE_TAGS, atomic_write_text_lf, canonical_json_dumps,
    compute_sha256_bytes, compute_sha256_file, exclude_rejected, is_finite_number, load_bucket_policy, read_jsonl,
)
from .errors import PathSafetyError, PolicyViolationError, SchemaValidationError
from .linter import require_valid_records

_FLAGS = ("small", "truncated", "occluded", "blurry")


def _positive(value, name):
    if not is_finite_number(value) or value <= 0:
        raise PolicyViolationError(f"{name} 必须是有限正数。")
    return float(value)


def _leakage(records):
    shoots, digests = defaultdict(set), defaultdict(set)
    for rec in records:
        split = rec.get("split") or "train"  # Same fallback as export.
        shoots[rec["shoot_id"]].add(split)
        digests[rec["sha256"]].add(split)
    overlaps = {key: sorted(splits) for key, splits in sorted(shoots.items()) if len(splits) > 1}
    duplicates = sorted(key for key, splits in digests.items() if len(splits) > 1)
    return {"passed": not (overlaps or duplicates), "shoot_overlap": overlaps, "sha256_overlap": duplicates}


def _stats(records, weights):
    types, clusters, styles, scenes, attributes, orientations, negatives = (Counter() for _ in range(7))
    boxes = 0
    for rec, weight in zip(records, weights):
        kind = rec["sample_type"]
        if kind not in ALLOWED_SAMPLE_TYPES:
            raise SchemaValidationError("样本类型无效。")
        types[kind] += weight
        orientations[rec["orientation"]] += weight
        for tag in set(rec["scene_tags"]):
            scenes[tag] += weight
        if kind == "hard_negative":
            if rec.get("neg_category") not in ALLOWED_NEG_CATEGORIES:
                raise SchemaValidationError("难负例须指定有效类别。")
            negatives[rec["neg_category"]] += weight
        else:
            for tag in set(rec.get("style_tags", [])):
                styles[tag] += weight
            for cluster in set(rec.get("identity_cluster_ids", [])):
                clusters[cluster] += weight
        for ann in rec["annotations"]:
            boxes += weight
            for flag in _FLAGS:
                if ann.get(flag):
                    attributes[flag] += weight

    pos, neg = types["positive"], types["hard_negative"]
    total = pos + neg
    if not is_finite_number(total) or not is_finite_number(boxes):
        raise PolicyViolationError("累计采样权重溢出。")

    def shares(counter, base, keys):
        return {key: counter[key] / base if base else 0.0 for key in sorted(keys)}

    style_shares = shares(styles, pos, ALLOWED_STYLE_TAGS)
    neg_shares = shares(negatives, neg, ALLOWED_NEG_CATEGORIES)
    return {
        "total_weight": total, "positive_weight": pos, "hard_negative_weight": neg,
        "positive_share": pos / total if total else 0.0,
        "hard_negative_share": neg / total if total else 0.0,
        "cluster_shares": shares(clusters, pos, clusters),
        "max_single_cluster_share": max(clusters.values(), default=0) / pos if pos else 0.0,
        "style_shares": style_shares, "scene_shares": shares(scenes, total, ALLOWED_SCENE_TAGS),
        "orientation_shares": shares(orientations, total, ALLOWED_ORIENTATIONS),
        "box_count": boxes, "attribute_counts": {f: attributes[f] for f in _FLAGS},
        "attribute_shares": shares(attributes, boxes, _FLAGS),
        "neg_category_shares": neg_shares, "distinct_neg_categories": len(negatives),
        "max_single_neg_category_share": max(neg_shares.values()),
        "realistic_vs_dog": {"realistic_positive_share": style_shares["realistic"],
                             "dog_negative_share": neg_shares["real_dog"] + neg_shares["fluffy_dog"]},
    }


def _check_policy(stats, policy):
    violations = []

    def check(name, share, low=0.0, high=1.0):
        if not is_finite_number(low) or not is_finite_number(high) or not 0 <= low <= high <= 1:
            raise PolicyViolationError(f"无效的配比区间 {name}。")
        if share < low - 1e-12 or share > high + 1e-12:
            violations.append(f"{name} 有效占比 {share:.2%} 超出 [{low:.2%}, {high:.2%}]。")

    bounds = policy.get("effective_ratio_bounds", {})
    for name, low, high in (("positive_share", 0.60, 0.72), ("hard_negative_share", 0.28, 0.40)):
        check(name, stats[name], bounds.get(name + "_min", low), bounds.get(name + "_max", high))
    check("max_single_cluster_effective_share", stats["max_single_cluster_share"],
          high=policy.get("identity_dedup", {}).get("max_single_cluster_effective_share", 0.08))
    for tag, limit in policy.get("style_max_effective_share", {}).items():
        check(f"style.{tag}", stats["style_shares"].get(tag, 0), high=limit)
    for orientation, default in (("portrait", 0.25), ("landscape", 0.40)):
        check(f"orientation.{orientation}", stats["orientation_shares"][orientation],
              low=policy.get("orientation_bounds", {}).get(orientation + "_min_share", default))
    coverage = policy.get("hard_negative_coverage", {})
    need = coverage.get("min_distinct_categories", 8)
    if type(need) is not int or not 0 <= need <= len(ALLOWED_NEG_CATEGORIES):
        raise PolicyViolationError("难负例类别覆盖目标无效。")
    if stats["distinct_neg_categories"] < need:
        violations.append(f"难负例仅覆盖 {stats['distinct_neg_categories']} 类，至少应覆盖 {need} 类。")
    check("max_single_neg_category_share", stats["max_single_neg_category_share"],
          high=coverage.get("max_single_neg_category_share", 0.30))
    return violations


def _markdown(report):
    raw, effective = report["raw_stats"], report["effective_stats"]
    lines = [
        "# 采样配比审计", "", f"范围 {report['split_filter']}，共 {report['record_count']} 张。",
        f"审计前已排除 {report['excluded_rejected_count']} 张退回图片。",
        "同图多个风格取匹配倍率最大值。多标签逐桶计入，合计可能超过 100%。", "",
        "| 分桶 | 分母 | 原始占比 | 有效占比 |", "|---|---|---:|---:|",
    ]

    def row(name, base, key, tag=None):
        a, b = raw[key], effective[key]
        if tag is not None:
            a, b = a[tag], b[tag]
        lines.append(f"| {name} | {base} | {a:.2%} | {b:.2%} |")

    row("正样本", "全部图片", "positive_share")
    row("难负例", "全部图片", "hard_negative_share")
    row("最大匿名集群", "正样本", "max_single_cluster_share")
    row("双边 · 写实", "正样本", "realistic_vs_dog", "realistic_positive_share")
    row("双边 · 真狗与长毛犬", "难负例", "realistic_vs_dog", "dog_negative_share")
    for key, title, base in (
        ("style_shares", "风格", "正样本"), ("scene_shares", "场景", "全部图片"),
        ("attribute_shares", "属性", "全部框"), ("orientation_shares", "朝向", "全部图片"),
        ("neg_category_shares", "难负例", "难负例"),
    ):
        for tag in raw[key]:
            row(f"{title} · {tag}", base, key, tag)
    lines += ["", "| 统计量 | 原始计数 | 有效权重 |", "|---|---:|---:|"]
    for name, key in (("图片", "total_weight"), ("正样本", "positive_weight"),
                      ("难负例", "hard_negative_weight"), ("标注框", "box_count")):
        lines.append(f"| {name} | {raw[key]:.0f} | {effective[key]:.4f} |")
    for flag in _FLAGS:
        lines.append(f"| {flag} | {raw['attribute_counts'][flag]:.0f} | {effective['attribute_counts'][flag]:.4f} |")
    lines += ["", f"难负例覆盖 {raw['distinct_neg_categories']}/10 类。"]
    for key, title in (("violations", "违规项"), ("warnings", "提示")):
        lines.extend(["", f"## {title}", ""])
        lines.extend(f"- {item}" for item in (report[key] or ["无"]))
    return "\n".join(lines) + "\n"


def audit_manifest(
    manifest_path: Path, *, policy_path: Path | None = None, split_filter: str | None = "train",
    neg_repeat: float = 1.0, style_multipliers: dict[str, float] | None = None,
    report_json_path: Path | None = None, report_md_path: Path | None = None,
    fail_on_violation: bool = False,
) -> dict[str, Any]:
    """Use the largest matching positive style multiplier, or 1 when none match."""
    repeat = _positive(neg_repeat, "neg_repeat")
    styles = {tag: _positive(value, tag) for tag, value in (style_multipliers or {}).items()}
    if styles.keys() - ALLOWED_STYLE_TAGS:
        raise PolicyViolationError("风格倍率包含未知风格。")
    outputs = [p.resolve() for p in (report_json_path, report_md_path) if p is not None]
    inputs = {p.resolve() for p in (manifest_path, policy_path) if p is not None}
    if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
        raise PathSafetyError("审计报告不能相互覆盖或覆盖输入文件。")
    if split_filter not in ALLOWED_SPLITS | {"all", None}:
        raise PolicyViolationError("未知的审计划分。")
    policy = load_bucket_policy(policy_path)
    records, excluded = exclude_rejected(read_jsonl(manifest_path))
    require_valid_records(records, policy=policy, require_reviewed=True)
    leakage = _leakage(records)
    violations, warnings = [], []
    if leakage["shoot_overlap"]:
        violations.append("shoot_id 跨集泄漏 " + ", ".join(leakage["shoot_overlap"]))
    if leakage["sha256_overlap"]:
        violations.append(f"不同集合包含 {len(leakage['sha256_overlap'])} 张完全相同的图片。")
    if split_filter in ALLOWED_SPLITS:
        records = [r for r in records if (r.get("split") or "train") == split_filter]
    else:
        split_filter = "all"
    if not records:
        violations.append("审计范围内没有样本。")
    weights = []
    for rec in records:
        base = rec.get("sample_weight")
        base = 1.0 if base is None else _positive(base, "sample_weight")
        if rec["sample_type"] == "hard_negative":
            multiplier = repeat
        else:
            multiplier = max((styles[t] for t in rec.get("style_tags", []) if t in styles), default=1.0)
        weights.append(_positive(base * multiplier, "有效权重"))
    raw = _stats(records, [1] * len(records))
    effective = _stats(records, weights)
    violations.extend(_check_policy(effective, policy))
    pair = effective["realistic_vs_dog"]
    if not all(pair.values()):
        warnings.append("写实正样本或犬类难负例缺失，无法进行双边比较。")
    if any(r["sample_type"] == "positive" and not r.get("identity_cluster_ids") for r in records):
        warnings.append("部分正样本缺少匿名集群，单集群占比可能低估。")
    sampler = {"neg_repeat": repeat, "style_multipliers": styles, "style_match": "max"}
    report = {
        "ok": not violations, "violations": violations, "warnings": warnings,
        "excluded_rejected_count": excluded,
        "record_count": len(records), "split_filter": split_filter, "leakage_check": leakage,
        "raw_stats": raw, "effective_stats": effective, "sampler": sampler,
        "manifest_sha256": compute_sha256_file(manifest_path),
        "sampler_sha256": compute_sha256_bytes(canonical_json_dumps(sampler).encode("utf-8")),
        "policy_sha256": compute_sha256_bytes(canonical_json_dumps(policy).encode("utf-8")),
    }
    if report_json_path is not None:
        atomic_write_text_lf(report_json_path, canonical_json_dumps(report, indent=2) + "\n")
    if report_md_path is not None:
        atomic_write_text_lf(report_md_path, _markdown(report))
    if fail_on_violation and violations:
        raise PolicyViolationError("采样配比或防泄漏审计未通过。", details={"violations": violations})
    return report
