"""Custom exception hierarchy for the Adversarial Robustness Benchmark."""

from __future__ import annotations


class ARBError(Exception):
    """Base exception for all ARB errors."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ModelLoadError(ARBError):
    """Raised when a model cannot be loaded or adapted."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(
            f"Failed to load model from '{path}': {reason}",
            details={"path": path, "reason": reason},
        )
        self.path = path
        self.reason = reason


class AttackError(ARBError):
    """Raised when an adversarial attack fails to execute."""

    def __init__(self, attack_name: str, reason: str) -> None:
        super().__init__(
            f"Attack '{attack_name}' failed: {reason}",
            details={"attack_name": attack_name, "reason": reason},
        )
        self.attack_name = attack_name


class DefenseError(ARBError):
    """Raised when a defense mechanism fails to apply."""

    def __init__(self, defense_name: str, reason: str) -> None:
        super().__init__(
            f"Defense '{defense_name}' failed: {reason}",
            details={"defense_name": defense_name, "reason": reason},
        )
        self.defense_name = defense_name


class EvaluationError(ARBError):
    """Raised when the evaluation pipeline encounters an error."""

    def __init__(self, stage: str, reason: str) -> None:
        super().__init__(
            f"Evaluation failed at stage '{stage}': {reason}",
            details={"stage": stage, "reason": reason},
        )
        self.stage = stage


class ReportError(ARBError):
    """Raised when report generation fails."""

    def __init__(self, format_type: str, reason: str) -> None:
        super().__init__(
            f"Report generation failed for format '{format_type}': {reason}",
            details={"format_type": format_type, "reason": reason},
        )
        self.format_type = format_type


class ConfigError(ARBError):
    """Raised when configuration is invalid or missing."""

    def __init__(self, key: str, reason: str) -> None:
        super().__init__(
            f"Configuration error for '{key}': {reason}",
            details={"key": key, "reason": reason},
        )
        self.key = key
