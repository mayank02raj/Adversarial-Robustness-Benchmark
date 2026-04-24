"""Report generation: JSON and human-readable text formats."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from arb.exceptions import ReportError
from arb.models import RobustnessReport


class ReportGenerator:
    """Generates JSON and text reports from RobustnessReport objects."""

    @staticmethod
    def to_dict(report: RobustnessReport) -> dict[str, Any]:
        """Convert a RobustnessReport to a JSON-serializable dict."""
        return {
            "model_name": report.model_name,
            "generated_at": datetime.utcnow().isoformat(),
            "summary": {
                "aggregate_clean_accuracy": report.aggregate_clean_accuracy,
                "aggregate_robust_accuracy": report.aggregate_robust_accuracy,
                "worst_class_robust_accuracy": report.worst_class_robust_accuracy,
                "false_champion_count": len(report.false_champions),
            },
            "latency": asdict(report.latency) if report.latency else None,
            "attacks": [asdict(r) for r in report.attack_results],
            "defenses": [asdict(r) for r in report.defense_results],
            "false_champions": [asdict(fc) for fc in report.false_champions],
            "drift": asdict(report.drift) if report.drift else None,
            "class_names": {str(k): v for k, v in report.class_names.items()},
        }

    @staticmethod
    def to_json(report: RobustnessReport, indent: int = 2) -> str:
        """Serialize a RobustnessReport to a JSON string."""
        try:
            return json.dumps(ReportGenerator.to_dict(report), indent=indent, default=str)
        except Exception as e:
            raise ReportError("json", str(e)) from e

    @staticmethod
    def to_text(report: RobustnessReport) -> str:
        """Generate a human-readable text report."""
        try:
            lines: list[str] = []
            lines.append("=" * 70)
            lines.append(f"ADVERSARIAL ROBUSTNESS REPORT: {report.model_name}")
            lines.append(f"Generated: {datetime.utcnow().isoformat()}")
            lines.append("=" * 70)

            lines.append("")
            lines.append("SUMMARY")
            lines.append("-" * 40)
            lines.append(f"  Clean Accuracy:        {report.aggregate_clean_accuracy:.1%}")
            lines.append(f"  Robust Accuracy:       {report.aggregate_robust_accuracy:.1%}")
            lines.append(f"  Worst Class Robust:    {report.worst_class_robust_accuracy:.1%}")
            lines.append(f"  False Champions:       {len(report.false_champions)}")

            if report.latency:
                lines.append("")
                lines.append("INFERENCE LATENCY")
                lines.append("-" * 40)
                lines.append(f"  Mean:  {report.latency.mean_ms:.2f} ms")
                lines.append(f"  P95:   {report.latency.p95_ms:.2f} ms")
                lines.append(f"  P99:   {report.latency.p99_ms:.2f} ms")

            lines.append("")
            lines.append("ATTACK RESULTS")
            lines.append("-" * 40)
            for r in report.attack_results:
                lines.append(
                    f"  {r.attack_type:<12} eps={r.epsilon:.3f}  "
                    f"clean={r.clean_accuracy:.3f}  robust={r.robust_accuracy:.3f}  "
                    f"success={r.success_rate:.3f}  ({r.elapsed_seconds:.1f}s)"
                )

            if report.defense_results:
                lines.append("")
                lines.append("DEFENSE RESULTS")
                lines.append("-" * 40)
                for d in report.defense_results:
                    lines.append(
                        f"  {d.defense_type:<25} "
                        f"robust: {d.robust_accuracy_before:.3f} -> {d.robust_accuracy_after:.3f} "
                        f"(+{d.robustness_gain:+.3f})  "
                        f"clean cost: {d.clean_accuracy_cost:+.3f}"
                    )

            if report.false_champions:
                lines.append("")
                lines.append("FALSE CHAMPION CLASSES")
                lines.append("-" * 40)
                for fc in report.false_champions:
                    name = fc.class_name or f"Class {fc.class_id}"
                    lines.append(
                        f"  [{fc.class_id}] {name:<20} "
                        f"clean={fc.clean_accuracy:.3f}  robust={fc.robust_accuracy:.3f}  "
                        f"gap={fc.accuracy_gap:.3f}  risk={fc.risk_score:.3f}"
                    )

            if report.drift:
                lines.append("")
                lines.append("DRIFT DETECTION")
                lines.append("-" * 40)
                status = "DRIFT DETECTED" if report.drift.is_drift else "No drift"
                lines.append(f"  Status:    {status}")
                lines.append(f"  KS stat:   {report.drift.statistic:.4f}")
                lines.append(f"  p-value:   {report.drift.p_value:.4f}")

            lines.append("")
            lines.append("=" * 70)
            return "\n".join(lines)

        except Exception as e:
            raise ReportError("text", str(e)) from e

    @staticmethod
    def save(report: RobustnessReport, path: str, fmt: str = "json") -> Path:
        """Save report to file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "json":
            out.write_text(ReportGenerator.to_json(report))
        elif fmt == "text":
            out.write_text(ReportGenerator.to_text(report))
        else:
            raise ReportError(fmt, f"Unknown format '{fmt}'. Use 'json' or 'text'.")
        return out
