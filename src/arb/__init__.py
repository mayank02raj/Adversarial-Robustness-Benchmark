"""Adversarial Robustness Benchmark (ARB).

Model-agnostic adversarial robustness benchmarking platform with
false champion detection, defense evaluation, and drift monitoring.
"""

__version__ = "0.1.0"

from arb.exceptions import (
    ARBError,
    AttackError,
    DefenseError,
    EvaluationError,
    ModelLoadError,
    ReportError,
)
from arb.models import (
    AttackConfig,
    AttackResult,
    AuditConfig,
    DefenseConfig,
    DefenseResult,
    DriftResult,
    FalseChampion,
    LeaderboardEntry,
    RobustnessReport,
)

__all__ = [
    "ARBError",
    "AttackError",
    "AttackConfig",
    "AttackResult",
    "AuditConfig",
    "DefenseConfig",
    "DefenseError",
    "DefenseResult",
    "DriftResult",
    "EvaluationError",
    "FalseChampion",
    "LeaderboardEntry",
    "ModelLoadError",
    "ReportError",
    "RobustnessReport",
]
