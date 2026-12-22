"""Structured, AI-Agent-friendly error types with explicit exit codes.

All validation in this package uses explicit checks and raises OfaError subclasses
instead of bare ``assert`` so behavior is identical under ``python`` and ``python -O``.
"""

from __future__ import annotations

from typing import Any


class OfaError(Exception):
    """Base error with machine-readable code, exit status, and Chinese hint."""

    exit_code: int = 2
    error_code: str = "OFA_ERROR"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        exit_code: int | None = None,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if exit_code is not None:
            self.exit_code = exit_code
        self.hint = hint
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error_code": self.error_code,
            "message": self.message,
            "exit_code": self.exit_code,
        }
        if self.hint:
            payload["hint"] = self.hint
        if self.details:
            payload["details"] = self.details
        return payload


class ConsentError(OfaError):
    exit_code = 10
    error_code = "CONSENT_REQUIRED"


class PathSafetyError(OfaError):
    exit_code = 11
    error_code = "PATH_UNSAFE"


class ImageIntegrityError(OfaError):
    exit_code = 12
    error_code = "IMAGE_CORRUPT"


class SchemaValidationError(OfaError):
    exit_code = 13
    error_code = "SCHEMA_INVALID"


class AmbiguousAnnotationError(OfaError):
    exit_code = 14
    error_code = "ANNOTATION_AMBIGUOUS"


class PolicyViolationError(OfaError):
    exit_code = 15
    error_code = "POLICY_VIOLATION"


class ProviderSpiError(OfaError):
    exit_code = 16
    error_code = "PROVIDER_SPI_INVALID"
