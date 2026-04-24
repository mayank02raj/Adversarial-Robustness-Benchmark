"""Centralized data models for the Adversarial Robustness Benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# --- Enums ---

class AttackType(str, Enum):
    FGSM = "fgsm"
    PGD = "pgd"
    CW = "cw"
    DEEPFOOL = "deepfool"
    BOUNDARY = "boundary"
    AUTOATTACK = "autoattack"


class DefenseType(str, Enum):
    ADVERSARIAL_TRAINING = "adversarial_training"
    INPUT_PREPROCESSING = "input_preprocessing"
    ENSEMBLE = "ensemble"
    FEATURE_SQUEEZING = "feature_squeezing"


class NormType(str, Enum):
    LINF = "Linf"
    L2 = "L2"
    L1 = "L1"
    L0 = "L0"


# --- Configuration Models ---

@dataclass
class AttackConfig:
    """Configuration for an adversarial attack."""

    attack_type: AttackType
    epsilon: float = 0.03
    norm: NormType = NormType.LINF
    steps: int = 20
    step_size: float | None = None
    confidence: float = 0.0
    max_iterations: int = 1000
    max_queries: int = 10000
    targeted: bool = False
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DefenseConfig:
    """Configuration for an adversarial defense."""

    defense_type: DefenseType
    attack_for_training: AttackConfig | None = None
    epsilon: float = 0.03
    num_models: int = 3
    bit_depth: int = 4
    smoothing_sigma: float = 0.1
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AuditConfig:
    """Configuration for a full adversarial audit."""

    model_name: str
    attacks: list[AttackConfig] = field(default_factory=lambda: [
        AttackConfig(attack_type=AttackType.FGSM),
        AttackConfig(attack_type=AttackType.PGD),
    ])
    defenses: list[DefenseConfig] = field(default_factory=list)
    false_champion_clean_threshold: float = 0.85
    false_champion_robust_threshold: float = 0.40
    false_champion_gap_threshold: float = 0.45
    class_names: dict[int, str] = field(default_factory=dict)


# --- Result Models ---

@dataclass
class AttackResult:
    """Result from running a single attack."""

    attack_type: str
    epsilon: float
    clean_accuracy: float
    robust_accuracy: float
    per_class_clean: dict[int, float]
    per_class_robust: dict[int, float]
    perturbation_norms: dict[str, float]
    success_rate: float
    num_samples: int
    elapsed_seconds: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DefenseResult:
    """Result from evaluating a defense mechanism."""

    defense_type: str
    clean_accuracy_before: float
    clean_accuracy_after: float
    robust_accuracy_before: float
    robust_accuracy_after: float
    robustness_gain: float
    clean_accuracy_cost: float
    attack_used: str = ""
    elapsed_seconds: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class FalseChampion:
    """A class flagged as a false champion."""

    class_id: int
    class_name: str | None
    clean_accuracy: float
    robust_accuracy: float
    accuracy_gap: float
    risk_score: float


@dataclass
class DriftResult:
    """Result of a statistical drift detection test."""

    metric_name: str
    statistic: float
    p_value: float
    is_drift: bool
    window_values: list[float]
    reference_values: list[float]
    timestamp: str


@dataclass
class LatencyStats:
    """Inference latency statistics."""

    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


@dataclass
class LeaderboardEntry:
    """Entry in the model leaderboard."""

    model_name: str
    clean_accuracy: float
    robust_accuracy: float
    worst_class_robust: float
    false_champion_count: int
    inference_latency_ms: float
    attack_suite: str
    submitted_at: str


@dataclass
class RobustnessReport:
    """Complete robustness report for a model audit."""

    model_name: str
    attack_results: list[AttackResult]
    defense_results: list[DefenseResult]
    false_champions: list[FalseChampion]
    aggregate_clean_accuracy: float
    aggregate_robust_accuracy: float
    worst_class_robust_accuracy: float
    latency: LatencyStats | None
    class_names: dict[int, str] = field(default_factory=dict)
    drift: DriftResult | None = None
