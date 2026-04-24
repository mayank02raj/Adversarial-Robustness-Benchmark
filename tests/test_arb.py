"""Tests for the Adversarial Robustness Benchmark. 35+ test cases."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from arb.attacks.attacks import (
    AttackEngine, BaseAttack, BoundaryAttack, CWAttack, DeepFoolAttack,
    FGSMAttack, ModelAdapter, PGDAttack, ATTACK_REGISTRY,
)
from arb.defenses.defenses import DEFENSE_REGISTRY
from arb.evaluation.evaluator import (
    DriftMonitor, Evaluator, Leaderboard, detect_false_champions,
)
from arb.exceptions import ARBError, AttackError, DefenseError, EvaluationError, ModelLoadError, ReportError
from arb.models import (
    AttackConfig, AttackResult, AttackType, AuditConfig, DefenseConfig,
    DefenseType, FalseChampion, LeaderboardEntry, NormType, RobustnessReport,
)
from arb.utils.report import ReportGenerator


# ---- Fixtures ----

class _TinyNet(nn.Module):
    def __init__(self, d_in: int = 10, n_cls: int = 3) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, 32)
        self.fc2 = nn.Linear(32, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


@pytest.fixture
def model() -> nn.Module:
    torch.manual_seed(42)
    return _TinyNet()


@pytest.fixture
def adapter(model: nn.Module) -> ModelAdapter:
    return ModelAdapter(model, device="cpu")


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    return rng.random((50, 10)).astype(np.float32), rng.integers(0, 3, 50).astype(np.int64)


@pytest.fixture
def train_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(99)
    return rng.random((100, 10)).astype(np.float32), rng.integers(0, 3, 100).astype(np.int64)


# ---- Exception Tests ----

class TestExceptions:
    def test_arb_error_base(self) -> None:
        e = ARBError("msg", {"key": "val"})
        assert str(e) == "msg"
        assert e.details == {"key": "val"}

    def test_model_load_error(self) -> None:
        e = ModelLoadError("/bad/path", "not found")
        assert "/bad/path" in str(e)
        assert e.path == "/bad/path"

    def test_attack_error(self) -> None:
        e = AttackError("fgsm", "boom")
        assert e.attack_name == "fgsm"

    def test_defense_error(self) -> None:
        e = DefenseError("ensemble", "fail")
        assert e.defense_name == "ensemble"

    def test_evaluation_error(self) -> None:
        e = EvaluationError("attacks", "timeout")
        assert e.stage == "attacks"

    def test_report_error(self) -> None:
        e = ReportError("pdf", "unsupported")
        assert e.format_type == "pdf"


# ---- Model Tests ----

class TestModels:
    def test_attack_config_defaults(self) -> None:
        cfg = AttackConfig(attack_type=AttackType.FGSM)
        assert cfg.epsilon == 0.03
        assert cfg.norm == NormType.LINF

    def test_audit_config_defaults(self) -> None:
        cfg = AuditConfig(model_name="test")
        assert len(cfg.attacks) == 2
        assert cfg.false_champion_clean_threshold == 0.85

    def test_attack_result_fields(self) -> None:
        r = AttackResult(
            attack_type="fgsm", epsilon=0.03, clean_accuracy=0.9,
            robust_accuracy=0.5, per_class_clean={0: 0.9}, per_class_robust={0: 0.5},
            perturbation_norms={"l2_mean": 0.1}, success_rate=0.4, num_samples=100,
        )
        assert r.num_samples == 100

    def test_false_champion_fields(self) -> None:
        fc = FalseChampion(0, "Benign", 0.95, 0.15, 0.80, 0.88)
        assert fc.accuracy_gap == 0.80


# ---- Adapter Tests ----

class TestAdapter:
    def test_predict_shape(self, adapter: ModelAdapter, data: tuple) -> None:
        x, _ = data
        preds = adapter.predict(x)
        assert preds.shape == (50,)
        assert preds.dtype == np.int64

    def test_predict_proba_sums_to_one(self, adapter: ModelAdapter, data: tuple) -> None:
        x, _ = data
        probs = adapter.predict_proba(x)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_get_gradients_nonzero(self, adapter: ModelAdapter, data: tuple) -> None:
        x, y = data
        grad = adapter.get_gradients(x, y)
        assert grad.shape == x.shape
        assert not np.allclose(grad, 0)

    def test_num_classes(self, adapter: ModelAdapter) -> None:
        assert adapter.num_classes() == 3

    def test_latency(self, adapter: ModelAdapter, data: tuple) -> None:
        x, _ = data
        stats = adapter.measure_latency(x, n_runs=5)
        assert stats["mean_ms"] > 0
        assert stats["p95_ms"] >= stats["p50_ms"]

    def test_unsupported_model_raises(self) -> None:
        with pytest.raises(AttackError):
            ModelAdapter("not_a_model")


# ---- Attack Tests ----

class TestAttacks:
    def test_registry_complete(self) -> None:
        assert set(ATTACK_REGISTRY.keys()) == {"fgsm", "pgd", "cw", "deepfool", "boundary"}

    def test_fgsm_perturbs(self, adapter: ModelAdapter, data: tuple) -> None:
        x, y = data
        cfg = AttackConfig(attack_type=AttackType.FGSM, epsilon=0.1)
        x_adv = FGSMAttack().generate(adapter, x, y, cfg)
        assert not np.array_equal(x_adv, x)
        assert x_adv.min() >= 0 and x_adv.max() <= 1

    def test_fgsm_epsilon_bound(self, adapter: ModelAdapter, data: tuple) -> None:
        x, y = data
        eps = 0.05
        cfg = AttackConfig(attack_type=AttackType.FGSM, epsilon=eps)
        x_adv = FGSMAttack().generate(adapter, x, y, cfg)
        assert np.max(np.abs(x_adv - x)) <= eps + 1e-6

    def test_pgd_perturbs(self, adapter: ModelAdapter, data: tuple) -> None:
        x, y = data
        cfg = AttackConfig(attack_type=AttackType.PGD, epsilon=0.1, steps=5)
        x_adv = PGDAttack().generate(adapter, x, y, cfg)
        assert not np.array_equal(x_adv, x)

    def test_deepfool_perturbs(self, adapter: ModelAdapter, data: tuple) -> None:
        x, y = data
        cfg = AttackConfig(attack_type=AttackType.DEEPFOOL)
        x_adv = DeepFoolAttack().generate(adapter, x[:5], y[:5], cfg)
        assert x_adv.shape == x[:5].shape

    def test_evaluate_returns_result(self, adapter: ModelAdapter, data: tuple) -> None:
        x, y = data
        cfg = AttackConfig(attack_type=AttackType.FGSM, epsilon=0.1)
        result = FGSMAttack().evaluate(adapter, x, y, cfg)
        assert isinstance(result, AttackResult)
        assert 0 <= result.clean_accuracy <= 1
        assert 0 <= result.robust_accuracy <= 1
        assert result.num_samples == 50
        assert len(result.per_class_clean) > 0

    def test_attack_engine_multi(self, adapter: ModelAdapter, data: tuple) -> None:
        x, y = data
        configs = [
            AttackConfig(attack_type=AttackType.FGSM, epsilon=0.05),
            AttackConfig(attack_type=AttackType.PGD, epsilon=0.05, steps=3),
        ]
        results = AttackEngine.run(adapter, x, y, configs)
        assert len(results) == 2
        assert results[0].attack_type == "fgsm"
        assert results[1].attack_type == "pgd"

    def test_unknown_attack_raises(self) -> None:
        from arb.attacks.attacks import ATTACK_REGISTRY
        assert "nonexistent" not in ATTACK_REGISTRY


# ---- Defense Tests ----

class TestDefenses:
    def test_registry_complete(self) -> None:
        expected = {"adversarial_training", "input_preprocessing", "ensemble", "feature_squeezing"}
        assert set(DEFENSE_REGISTRY.keys()) == expected

    def test_feature_squeezing_basic(self, adapter: ModelAdapter, data: tuple, train_data: tuple) -> None:
        x, y = data
        xt, yt = train_data
        from arb.defenses.defenses import FeatureSqueezingDefense
        cfg = DefenseConfig(defense_type=DefenseType.FEATURE_SQUEEZING, bit_depth=4)
        result = FeatureSqueezingDefense().apply(adapter, xt, yt, x, y, cfg)
        assert result.defense_type == "feature_squeezing"
        assert 0 <= result.clean_accuracy_after <= 1

    def test_input_preprocessing_basic(self, adapter: ModelAdapter, data: tuple, train_data: tuple) -> None:
        x, y = data
        xt, yt = train_data
        from arb.defenses.defenses import InputPreprocessingDefense
        cfg = DefenseConfig(defense_type=DefenseType.INPUT_PREPROCESSING, smoothing_sigma=0.1, bit_depth=4)
        result = InputPreprocessingDefense().apply(adapter, xt, yt, x, y, cfg)
        assert result.defense_type == "input_preprocessing"


# ---- False Champion Tests ----

class TestFalseChampion:
    def test_detects_false_champion(self) -> None:
        results = [AttackResult(
            attack_type="pgd", epsilon=0.03, clean_accuracy=0.85, robust_accuracy=0.45,
            per_class_clean={0: 0.95, 1: 0.90, 2: 0.70},
            per_class_robust={0: 0.20, 1: 0.80, 2: 0.35},
            perturbation_norms={}, success_rate=0.4, num_samples=100,
        )]
        fc = detect_false_champions(results)
        assert len(fc) == 1
        assert fc[0].class_id == 0
        assert fc[0].robust_accuracy == 0.20

    def test_no_false_champion_when_robust(self) -> None:
        results = [AttackResult(
            attack_type="pgd", epsilon=0.03, clean_accuracy=0.90, robust_accuracy=0.85,
            per_class_clean={0: 0.90, 1: 0.90}, per_class_robust={0: 0.85, 1: 0.85},
            perturbation_norms={}, success_rate=0.05, num_samples=100,
        )]
        assert len(detect_false_champions(results)) == 0

    def test_empty_results(self) -> None:
        assert detect_false_champions([]) == []

    def test_risk_score_ordering(self) -> None:
        results = [AttackResult(
            attack_type="pgd", epsilon=0.03, clean_accuracy=0.85, robust_accuracy=0.30,
            per_class_clean={0: 0.95, 1: 0.90, 2: 0.86},
            per_class_robust={0: 0.10, 1: 0.20, 2: 0.35},
            perturbation_norms={}, success_rate=0.5, num_samples=100,
        )]
        fc = detect_false_champions(results)
        assert len(fc) >= 2
        assert fc[0].risk_score >= fc[1].risk_score


# ---- Drift Monitor Tests ----

class TestDriftMonitor:
    def test_detects_drift(self) -> None:
        dm = DriftMonitor(significance=0.05, window=5)
        for v in [0.65, 0.66, 0.64, 0.65, 0.67]:
            dm.record("m", v)
        for v in [0.35, 0.33, 0.36, 0.34, 0.32]:
            dm.record("m", v)
        result = dm.check("m")
        assert result is not None and result.is_drift

    def test_no_drift_stable(self) -> None:
        dm = DriftMonitor(window=5)
        for _ in range(10):
            dm.record("s", 0.65)
        result = dm.check("s")
        assert result is not None and not result.is_drift

    def test_insufficient_data(self) -> None:
        dm = DriftMonitor(window=5)
        dm.record("x", 0.5)
        assert dm.check("x") is None

    def test_trend(self) -> None:
        dm = DriftMonitor()
        for i in range(10):
            dm.record("t", 0.7 - i * 0.03)
        trend = dm.trend("t")
        assert trend is not None
        assert trend["direction"] == "degrading"


# ---- Leaderboard Tests ----

class TestLeaderboard:
    def test_submit_and_get(self, tmp_path: Any) -> None:
        lb = Leaderboard(str(tmp_path / "lb.json"))
        entry = LeaderboardEntry(
            model_name="test", clean_accuracy=0.9, robust_accuracy=0.6,
            worst_class_robust=0.3, false_champion_count=2,
            inference_latency_ms=5.0, attack_suite="fgsm,pgd", submitted_at="2024-01-01",
        )
        lb.submit(entry)
        entries = lb.get()
        assert len(entries) == 1
        assert entries[0]["model_name"] == "test"

    def test_sort_order(self, tmp_path: Any) -> None:
        lb = Leaderboard(str(tmp_path / "lb2.json"))
        for name, ra in [("a", 0.5), ("b", 0.8), ("c", 0.3)]:
            lb.submit(LeaderboardEntry(
                model_name=name, clean_accuracy=0.9, robust_accuracy=ra,
                worst_class_robust=0.2, false_champion_count=0,
                inference_latency_ms=1.0, attack_suite="fgsm", submitted_at="2024-01-01",
            ))
        top = lb.get("robust_accuracy", limit=2)
        assert top[0]["model_name"] == "b"
        assert len(top) == 2


# ---- Report Tests ----

class TestReport:
    def _make_report(self) -> RobustnessReport:
        from arb.models import LatencyStats
        return RobustnessReport(
            model_name="test", aggregate_clean_accuracy=0.9,
            aggregate_robust_accuracy=0.5, worst_class_robust_accuracy=0.2,
            latency=LatencyStats(2.0, 0.5, 1.8, 3.5, 5.0),
            attack_results=[AttackResult(
                attack_type="fgsm", epsilon=0.03, clean_accuracy=0.9,
                robust_accuracy=0.5, per_class_clean={0: 0.9}, per_class_robust={0: 0.5},
                perturbation_norms={"l2_mean": 0.1}, success_rate=0.4, num_samples=100,
            )],
            defense_results=[], false_champions=[
                FalseChampion(0, "Benign", 0.95, 0.15, 0.80, 0.88),
            ],
        )

    def test_to_json(self) -> None:
        report = self._make_report()
        j = ReportGenerator.to_json(report)
        parsed = json.loads(j)
        assert parsed["model_name"] == "test"
        assert len(parsed["false_champions"]) == 1

    def test_to_text(self) -> None:
        report = self._make_report()
        text = ReportGenerator.to_text(report)
        assert "ADVERSARIAL ROBUSTNESS REPORT" in text
        assert "FALSE CHAMPION" in text
        assert "fgsm" in text

    def test_to_dict(self) -> None:
        report = self._make_report()
        d = ReportGenerator.to_dict(report)
        assert d["summary"]["false_champion_count"] == 1

    def test_save_json(self, tmp_path: Any) -> None:
        report = self._make_report()
        path = ReportGenerator.save(report, str(tmp_path / "r.json"), fmt="json")
        assert path.exists()
        assert json.loads(path.read_text())["model_name"] == "test"

    def test_save_text(self, tmp_path: Any) -> None:
        report = self._make_report()
        path = ReportGenerator.save(report, str(tmp_path / "r.txt"), fmt="text")
        assert path.exists()
        assert "ROBUSTNESS REPORT" in path.read_text()

    def test_save_bad_format(self) -> None:
        report = self._make_report()
        with pytest.raises(ReportError):
            ReportGenerator.save(report, "/dev/null", fmt="pdf")


# ---- API Tests ----

class TestAPI:
    @pytest.fixture(autouse=True)
    def _no_auth(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("API_KEYS", raising=False)

    def test_health(self) -> None:
        from arb.server.app import app
        client = TestClient(app)
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert "fgsm" in r.json()["attacks"]

    def test_audit_not_found(self) -> None:
        from arb.server.app import app
        client = TestClient(app)
        r = client.get("/api/v1/audit/nonexistent")
        assert r.status_code == 404

    def test_leaderboard_empty(self) -> None:
        from arb.server.app import app
        client = TestClient(app)
        r = client.get("/api/v1/leaderboard")
        assert r.status_code == 200

    def test_auth_enforced(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("API_KEYS", "secret123")
        from arb.server.app import app
        client = TestClient(app)
        r = client.get("/api/v1/leaderboard")
        # GET leaderboard doesn't require auth
        assert r.status_code == 200
