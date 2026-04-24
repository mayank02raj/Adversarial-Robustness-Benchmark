"""Core benchmarking engine with per-class false champion detection, leaderboard, and drift monitoring."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from arb.attacks.attacks import AttackEngine, ModelAdapter
from arb.defenses.defenses import DefenseEngine
from arb.exceptions import EvaluationError
from arb.models import (
    AttackConfig,
    AttackResult,
    AuditConfig,
    DefenseConfig,
    DefenseResult,
    DriftResult,
    FalseChampion,
    LatencyStats,
    LeaderboardEntry,
    RobustnessReport,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# False Champion Detection
# ---------------------------------------------------------------------------

def detect_false_champions(
    attack_results: list[AttackResult],
    clean_threshold: float = 0.85,
    robust_threshold: float = 0.40,
    gap_threshold: float = 0.45,
    class_names: dict[int, str] | None = None,
) -> list[FalseChampion]:
    """Identify classes with high clean accuracy but low robust accuracy.

    A false champion is a class where:
      1. Clean accuracy >= clean_threshold (appears healthy)
      2. Robust accuracy <= robust_threshold (actually vulnerable)
      3. Gap between clean and robust >= gap_threshold
    """
    if not attack_results:
        return []

    strongest = min(attack_results, key=lambda r: r.robust_accuracy)
    names = class_names or {}
    champions: list[FalseChampion] = []

    for cls in sorted(set(strongest.per_class_clean) & set(strongest.per_class_robust)):
        clean = strongest.per_class_clean[cls]
        robust = strongest.per_class_robust[cls]
        gap = clean - robust
        if clean >= clean_threshold and robust <= robust_threshold and gap >= gap_threshold:
            risk = (clean * (1 - robust) * gap) ** (1 / 3)
            champions.append(FalseChampion(
                class_id=cls, class_name=names.get(cls),
                clean_accuracy=clean, robust_accuracy=robust,
                accuracy_gap=round(gap, 4), risk_score=round(risk, 4),
            ))

    champions.sort(key=lambda c: c.risk_score, reverse=True)
    return champions


# ---------------------------------------------------------------------------
# Drift Monitoring
# ---------------------------------------------------------------------------

class DriftMonitor:
    """Monitors robustness metrics over time using KS-test drift detection."""

    def __init__(self, significance: float = 0.05, window: int = 5) -> None:
        self.significance = significance
        self.window = window
        self._history: dict[str, list[float]] = {}

    def record(self, model_name: str, robust_accuracy: float) -> None:
        self._history.setdefault(model_name, []).append(robust_accuracy)

    def check(self, model_name: str) -> DriftResult | None:
        values = self._history.get(model_name, [])
        if len(values) < 2 * self.window:
            return None
        ref = values[: self.window]
        recent = values[-self.window :]
        ks_stat, p_val = stats.ks_2samp(ref, recent)
        return DriftResult(
            metric_name="robust_accuracy",
            statistic=float(ks_stat),
            p_value=float(p_val),
            is_drift=p_val < self.significance,
            window_values=recent,
            reference_values=ref,
            timestamp=datetime.utcnow().isoformat(),
        )

    def trend(self, model_name: str) -> dict[str, float] | None:
        values = self._history.get(model_name, [])
        if len(values) < 3:
            return None
        x = np.arange(len(values), dtype=np.float64)
        slope, intercept, r, p, se = stats.linregress(x, np.array(values))
        return {
            "slope": round(float(slope), 6),
            "r_squared": round(float(r**2), 4),
            "p_value": round(float(p), 4),
            "direction": "degrading" if slope < 0 else "stable_or_improving",
        }


# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------

class Leaderboard:
    """Persistent JSON-backed model leaderboard."""

    def __init__(self, path: str = "data/results/_leaderboard.json") -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[dict[str, Any]]:
        if self._path.exists():
            return json.loads(self._path.read_text())
        return []

    def _save(self, entries: list[dict[str, Any]]) -> None:
        self._path.write_text(json.dumps(entries, indent=2, default=str))

    def submit(self, entry: LeaderboardEntry) -> None:
        entries = self._load()
        entries.append({
            "model_name": entry.model_name,
            "clean_accuracy": entry.clean_accuracy,
            "robust_accuracy": entry.robust_accuracy,
            "worst_class_robust": entry.worst_class_robust,
            "false_champion_count": entry.false_champion_count,
            "inference_latency_ms": entry.inference_latency_ms,
            "attack_suite": entry.attack_suite,
            "submitted_at": entry.submitted_at,
        })
        self._save(entries)

    def get(self, sort_by: str = "robust_accuracy", limit: int = 50) -> list[dict[str, Any]]:
        entries = self._load()
        reverse = sort_by != "inference_latency_ms"
        return sorted(entries, key=lambda e: e.get(sort_by, 0), reverse=reverse)[:limit]


# ---------------------------------------------------------------------------
# Evaluator (main orchestrator)
# ---------------------------------------------------------------------------

class Evaluator:
    """Core evaluation engine orchestrating attacks, defenses, and reporting."""

    def __init__(self, results_dir: str = "data/results") -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.leaderboard = Leaderboard(str(self.results_dir / "_leaderboard.json"))
        self.drift_monitor = DriftMonitor()

    def run_audit(
        self,
        adapter: ModelAdapter,
        x_test: NDArray[np.float32],
        y_test: NDArray[np.int64],
        config: AuditConfig,
        x_train: NDArray[np.float32] | None = None,
        y_train: NDArray[np.int64] | None = None,
    ) -> RobustnessReport:
        """Execute a complete adversarial audit."""
        logger.info(f"Starting audit for '{config.model_name}'")

        # Latency
        lat_raw = adapter.measure_latency(x_test)
        latency = LatencyStats(**lat_raw)

        # Attacks
        logger.info(f"Running {len(config.attacks)} attacks")
        try:
            attack_results = AttackEngine.run(adapter, x_test, y_test, config.attacks)
        except Exception as e:
            raise EvaluationError("attacks", str(e)) from e

        for r in attack_results:
            logger.info(
                f"  {r.attack_type}: clean={r.clean_accuracy:.3f} "
                f"robust={r.robust_accuracy:.3f} ({r.elapsed_seconds:.1f}s)"
            )

        # Defenses
        defense_results: list[DefenseResult] = []
        if config.defenses and x_train is not None and y_train is not None:
            logger.info(f"Evaluating {len(config.defenses)} defenses")
            try:
                defense_results = DefenseEngine.run(
                    adapter, x_train, y_train, x_test, y_test, config.defenses,
                )
            except Exception as e:
                logger.warning(f"Defense evaluation failed: {e}")

        # False champions
        false_champions = detect_false_champions(
            attack_results,
            clean_threshold=config.false_champion_clean_threshold,
            robust_threshold=config.false_champion_robust_threshold,
            gap_threshold=config.false_champion_gap_threshold,
            class_names=config.class_names,
        )
        if false_champions:
            logger.warning(f"Detected {len(false_champions)} false champion classes")

        # Aggregates
        agg_clean = float(np.mean([r.clean_accuracy for r in attack_results]))
        agg_robust = float(np.mean([r.robust_accuracy for r in attack_results]))
        worst = min(
            (v for r in attack_results for v in r.per_class_robust.values()),
            default=0.0,
        )

        # Drift
        self.drift_monitor.record(config.model_name, agg_robust)
        drift = self.drift_monitor.check(config.model_name)

        report = RobustnessReport(
            model_name=config.model_name,
            attack_results=attack_results,
            defense_results=defense_results,
            false_champions=false_champions,
            aggregate_clean_accuracy=round(agg_clean, 4),
            aggregate_robust_accuracy=round(agg_robust, 4),
            worst_class_robust_accuracy=round(worst, 4),
            latency=latency,
            class_names=config.class_names,
            drift=drift,
        )

        # Auto-submit to leaderboard
        self.leaderboard.submit(LeaderboardEntry(
            model_name=config.model_name,
            clean_accuracy=report.aggregate_clean_accuracy,
            robust_accuracy=report.aggregate_robust_accuracy,
            worst_class_robust=report.worst_class_robust_accuracy,
            false_champion_count=len(false_champions),
            inference_latency_ms=latency.mean_ms,
            attack_suite=",".join(r.attack_type for r in attack_results),
            submitted_at=datetime.utcnow().isoformat(),
        ))

        logger.info(f"Audit complete for '{config.model_name}'")
        return report
