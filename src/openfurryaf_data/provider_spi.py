"""Validate anonymous external embeddings and advisory QC hints."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import RE_IMAGE_ID, is_finite_number, read_jsonl
from .errors import ProviderSpiError, SchemaValidationError

_HINTS = {
    "missing_head", "suspected_paw_fp", "suspected_plush_fp",
    "possible_false_negative", "low_quality", "review_needed",
}


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Scale before squaring to avoid overflow or underflow. Leave zero rows zero."""
    rows = matrix.astype(np.float64, copy=True)
    scale = np.max(np.abs(rows), axis=1, keepdims=True)
    rows /= np.where(scale == 0, 1, scale)
    rows /= np.where(scale == 0, 1, np.linalg.norm(rows, axis=1, keepdims=True))
    return rows


def load_embeddings_npz(npz_path: Path, *, max_dim: int = 4096) -> dict[str, np.ndarray]:
    try:
        # Own the stream even if the ZIP constructor fails before returning an archive.
        with npz_path.open("rb") as stream:
            archive = np.load(stream, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ProviderSpiError("向量文件必须是 NPZ 容器。")
            with archive:
                if len(set(archive.files)) != len(archive.files):
                    raise ProviderSpiError("NPZ 包含重名数组。")
                keys = archive["item_keys"]
                matrix = archive["embeddings"]
                for name in set(archive.files) - {"item_keys", "embeddings"}:
                    # Force the same pickle prohibition on lazy auxiliary arrays.
                    if not isinstance(archive[name], np.ndarray):
                        raise ProviderSpiError("NPZ 仅允许包含数组。")
    except ProviderSpiError:
        raise
    except Exception as exc:
        # NumPy may defer ZIP, NPY header and object dtype errors until indexing.
        raise ProviderSpiError("NPZ 损坏、缺失必要数组或包含不安全的对象。") from exc

    if not isinstance(keys, np.ndarray) or keys.ndim != 1 or keys.dtype.kind != "U":
        raise ProviderSpiError("item_keys 必须是一维 Unicode 字符串数组。")
    if (not isinstance(matrix, np.ndarray) or matrix.ndim != 2 or matrix.dtype.kind != "f"
            or matrix.shape[0] != len(keys) or not 1 <= matrix.shape[1] <= max_dim):
        raise ProviderSpiError(f"embeddings 必须为与键对应的二维浮点数组，维数须在 1 到 {max_dim} 之间。")
    if not np.isfinite(matrix).all() or not matrix.any(axis=1).all():
        raise ProviderSpiError("向量含非有限值或全零行。")
    result = {}
    for key, vector in zip(keys.tolist(), unit_rows(matrix)):
        image_id, sep, instance = key.partition("#inst:")
        if not RE_IMAGE_ID.fullmatch(image_id) or (sep and not re.fullmatch("[1-9][0-9]*", instance)):
            raise ProviderSpiError("匿名向量键须为 image_id 或 image_id#inst:正整数。")
        if key in result:
            raise ProviderSpiError("匿名向量键重复。")
        result[key] = vector
    return result


def _fraction(value: Any) -> bool:
    return isinstance(value, (int, float)) and 0 <= value <= 1 and is_finite_number(value)


def valid_bbox(box: Any) -> bool:
    return (isinstance(box, list) and len(box) == 4 and all(map(_fraction, box))
            and box[0] < box[2] and box[1] < box[3])


def load_qc_hints_jsonl(hints_path: Path) -> list[dict[str, Any]]:
    try:
        hints = read_jsonl(hints_path)
    except (OSError, ValueError, SchemaValidationError) as exc:
        raise ProviderSpiError("质检提示必须是有效的 UTF-8 JSONL。") from exc
    for index, hint in enumerate(hints, 1):
        if (hint.keys() - {"image_id", "hint_type", "message", "bbox_xyxy", "score"}
                or not isinstance(hint.get("image_id"), str)
                or not RE_IMAGE_ID.fullmatch(hint["image_id"])
                or not isinstance(hint.get("hint_type"), str) or hint["hint_type"] not in _HINTS
                or not isinstance(hint.get("message"), str) or not hint["message"].strip()
                or ("bbox_xyxy" in hint and not valid_bbox(hint["bbox_xyxy"]))
                or ("score" in hint and not _fraction(hint["score"]))):
            raise ProviderSpiError(f"第 {index} 条质检提示的字段、匿名编号、类型、分数或框不合法。")
    return hints
