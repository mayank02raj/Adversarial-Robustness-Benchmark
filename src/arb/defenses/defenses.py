"""Adversarial defense implementations.

Supports: adversarial training, input preprocessing (smoothing/quantization),
ensemble defense, and feature squeezing.
"""

from __future__ import annotations

import copy
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from arb.attacks.attacks import ModelAdapter, FGSMAttack, PGDAttack
from arb.exceptions import DefenseError
from arb.models import AttackConfig, AttackType, DefenseConfig, DefenseResult, DefenseType


class BaseDefense(ABC):
    """Abstract base class for adversarial defenses."""

    name: str = "base"

    @abstractmethod
    def apply(
        self,
        adapter: ModelAdapter,
        x_train: NDArray[np.float32],
        y_train: NDArray[np.int64],
        x_test: NDArray[np.float32],
        y_test: NDArray[np.int64],
        config: DefenseConfig,
        attack_config: AttackConfig | None = None,
    ) -> DefenseResult:
        ...


class AdversarialTrainingDefense(BaseDefense):
    """Adversarial training: augment training data with adversarial examples.

    Trains a copy of the model on a mix of clean and adversarially-perturbed
    samples, improving robustness at a potential cost to clean accuracy.
    """

    name = "adversarial_training"

    def apply(
        self,
        adapter: ModelAdapter,
        x_train: NDArray[np.float32],
        y_train: NDArray[np.int64],
        x_test: NDArray[np.float32],
        y_test: NDArray[np.int64],
        config: DefenseConfig,
        attack_config: AttackConfig | None = None,
    ) -> DefenseResult:
        t0 = time.perf_counter()
        atk_cfg = attack_config or AttackConfig(attack_type=AttackType.PGD, epsilon=config.epsilon, steps=7)
        attack_name = atk_cfg.attack_type.value

        # Measure baseline
        clean_before = float(np.mean(adapter.predict(x_test) == y_test))
        pgd = PGDAttack()
        x_adv_test = pgd.generate(adapter, x_test, y_test, atk_cfg)
        robust_before = float(np.mean(adapter.predict(x_adv_test) == y_test))

        if not isinstance(adapter.model, nn.Module):
            raise DefenseError(self.name, "Adversarial training requires a PyTorch model")

        # Generate adversarial training data
        x_adv_train = pgd.generate(adapter, x_train, y_train, atk_cfg)
        x_aug = np.concatenate([x_train, x_adv_train])
        y_aug = np.concatenate([y_train, y_train])

        # Fine-tune a copy
        model_copy = copy.deepcopy(adapter.model).train()
        optimizer = torch.optim.Adam(model_copy.parameters(), lr=1e-3)
        device = adapter.device
        epochs = config.extra_params.get("epochs", 10)
        batch_size = config.extra_params.get("batch_size", 64)

        for _ in range(epochs):
            perm = np.random.permutation(len(x_aug))
            for start in range(0, len(x_aug), batch_size):
                idx = perm[start : start + batch_size]
                xb = torch.tensor(x_aug[idx], dtype=torch.float32, device=device)
                yb = torch.tensor(y_aug[idx], dtype=torch.long, device=device)
                loss = nn.functional.cross_entropy(model_copy(xb), yb)
                optimizer.zero_grad(); loss.backward(); optimizer.step()

        # Evaluate defended model
        defended = ModelAdapter(model_copy.eval(), device)
        clean_after = float(np.mean(defended.predict(x_test) == y_test))
        x_adv_post = pgd.generate(defended, x_test, y_test, atk_cfg)
        robust_after = float(np.mean(defended.predict(x_adv_post) == y_test))

        return DefenseResult(
            defense_type=self.name,
            clean_accuracy_before=round(clean_before, 4),
            clean_accuracy_after=round(clean_after, 4),
            robust_accuracy_before=round(robust_before, 4),
            robust_accuracy_after=round(robust_after, 4),
            robustness_gain=round(robust_after - robust_before, 4),
            clean_accuracy_cost=round(clean_before - clean_after, 4),
            attack_used=attack_name,
            elapsed_seconds=round(time.perf_counter() - t0, 2),
        )


class InputPreprocessingDefense(BaseDefense):
    """Input preprocessing: Gaussian smoothing and quantization to remove perturbations."""

    name = "input_preprocessing"

    def apply(
        self,
        adapter: ModelAdapter,
        x_train: NDArray[np.float32],
        y_train: NDArray[np.int64],
        x_test: NDArray[np.float32],
        y_test: NDArray[np.int64],
        config: DefenseConfig,
        attack_config: AttackConfig | None = None,
    ) -> DefenseResult:
        t0 = time.perf_counter()
        atk_cfg = attack_config or AttackConfig(attack_type=AttackType.FGSM, epsilon=config.epsilon)
        fgsm = FGSMAttack()

        clean_before = float(np.mean(adapter.predict(x_test) == y_test))
        x_adv = fgsm.generate(adapter, x_test, y_test, atk_cfg)
        robust_before = float(np.mean(adapter.predict(x_adv) == y_test))

        # Apply smoothing + quantization
        sigma = config.smoothing_sigma
        bits = config.bit_depth
        x_smoothed = self._smooth(x_adv, sigma)
        x_quantized = self._quantize(x_smoothed, bits)

        clean_after = float(np.mean(adapter.predict(self._quantize(self._smooth(x_test, sigma), bits)) == y_test))
        robust_after = float(np.mean(adapter.predict(x_quantized) == y_test))

        return DefenseResult(
            defense_type=self.name,
            clean_accuracy_before=round(clean_before, 4),
            clean_accuracy_after=round(clean_after, 4),
            robust_accuracy_before=round(robust_before, 4),
            robust_accuracy_after=round(robust_after, 4),
            robustness_gain=round(robust_after - robust_before, 4),
            clean_accuracy_cost=round(clean_before - clean_after, 4),
            attack_used=atk_cfg.attack_type.value,
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            params={"sigma": sigma, "bit_depth": bits},
        )

    @staticmethod
    def _smooth(x: NDArray, sigma: float) -> NDArray[np.float32]:
        noise = np.random.normal(0, sigma, x.shape).astype(np.float32)
        return np.clip(x + noise, 0, 1).astype(np.float32)

    @staticmethod
    def _quantize(x: NDArray, bits: int) -> NDArray[np.float32]:
        levels = 2**bits - 1
        return (np.round(x * levels) / levels).astype(np.float32)


class EnsembleDefense(BaseDefense):
    """Ensemble defense: majority vote across multiple model copies with diverse training."""

    name = "ensemble"

    def apply(
        self,
        adapter: ModelAdapter,
        x_train: NDArray[np.float32],
        y_train: NDArray[np.int64],
        x_test: NDArray[np.float32],
        y_test: NDArray[np.int64],
        config: DefenseConfig,
        attack_config: AttackConfig | None = None,
    ) -> DefenseResult:
        t0 = time.perf_counter()
        atk_cfg = attack_config or AttackConfig(attack_type=AttackType.FGSM, epsilon=config.epsilon)
        fgsm = FGSMAttack()

        clean_before = float(np.mean(adapter.predict(x_test) == y_test))
        x_adv = fgsm.generate(adapter, x_test, y_test, atk_cfg)
        robust_before = float(np.mean(adapter.predict(x_adv) == y_test))

        if not isinstance(adapter.model, nn.Module):
            raise DefenseError(self.name, "Ensemble requires PyTorch models")

        # Train diverse ensemble members
        members: list[nn.Module] = []
        device = adapter.device
        for m_idx in range(config.num_models):
            model_copy = copy.deepcopy(adapter.model).train()
            optimizer = torch.optim.Adam(model_copy.parameters(), lr=1e-3)
            # Bootstrap sampling for diversity
            rng = np.random.default_rng(seed=m_idx)
            idx = rng.choice(len(x_train), len(x_train), replace=True)
            for _ in range(5):
                perm = rng.permutation(len(idx))
                for s in range(0, len(idx), 64):
                    bi = idx[perm[s:s+64]]
                    xb = torch.tensor(x_train[bi], dtype=torch.float32, device=device)
                    yb = torch.tensor(y_train[bi], dtype=torch.long, device=device)
                    loss = nn.functional.cross_entropy(model_copy(xb), yb)
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
            members.append(model_copy.eval())

        # Majority vote
        def ensemble_predict(x_in: NDArray) -> NDArray[np.int64]:
            votes = np.stack([
                ModelAdapter(m, device).predict(x_in) for m in members
            ], axis=0)
            from scipy import stats as sp_stats
            mode_result = sp_stats.mode(votes, axis=0, keepdims=False)
            return mode_result.mode.astype(np.int64)

        clean_after = float(np.mean(ensemble_predict(x_test) == y_test))
        robust_after = float(np.mean(ensemble_predict(x_adv) == y_test))

        return DefenseResult(
            defense_type=self.name,
            clean_accuracy_before=round(clean_before, 4),
            clean_accuracy_after=round(clean_after, 4),
            robust_accuracy_before=round(robust_before, 4),
            robust_accuracy_after=round(robust_after, 4),
            robustness_gain=round(robust_after - robust_before, 4),
            clean_accuracy_cost=round(clean_before - clean_after, 4),
            attack_used=atk_cfg.attack_type.value,
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            params={"num_models": config.num_models},
        )


class FeatureSqueezingDefense(BaseDefense):
    """Feature squeezing: detect adversarial examples by comparing predictions
    on original vs squeezed inputs (Xu et al., 2018)."""

    name = "feature_squeezing"

    def apply(
        self,
        adapter: ModelAdapter,
        x_train: NDArray[np.float32],
        y_train: NDArray[np.int64],
        x_test: NDArray[np.float32],
        y_test: NDArray[np.int64],
        config: DefenseConfig,
        attack_config: AttackConfig | None = None,
    ) -> DefenseResult:
        t0 = time.perf_counter()
        atk_cfg = attack_config or AttackConfig(attack_type=AttackType.FGSM, epsilon=config.epsilon)
        fgsm = FGSMAttack()

        clean_before = float(np.mean(adapter.predict(x_test) == y_test))
        x_adv = fgsm.generate(adapter, x_test, y_test, atk_cfg)
        robust_before = float(np.mean(adapter.predict(x_adv) == y_test))

        bits = config.bit_depth
        x_squeezed = self._squeeze(x_adv, bits)

        # Prediction on squeezed input (perturbations reduced)
        robust_after = float(np.mean(adapter.predict(x_squeezed) == y_test))

        x_test_sq = self._squeeze(x_test, bits)
        clean_after = float(np.mean(adapter.predict(x_test_sq) == y_test))

        # Detection: flag samples where original and squeezed predictions differ
        preds_orig = adapter.predict(x_adv)
        preds_sq = adapter.predict(x_squeezed)
        detection_rate = float(np.mean(preds_orig != preds_sq))

        return DefenseResult(
            defense_type=self.name,
            clean_accuracy_before=round(clean_before, 4),
            clean_accuracy_after=round(clean_after, 4),
            robust_accuracy_before=round(robust_before, 4),
            robust_accuracy_after=round(robust_after, 4),
            robustness_gain=round(robust_after - robust_before, 4),
            clean_accuracy_cost=round(clean_before - clean_after, 4),
            attack_used=atk_cfg.attack_type.value,
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            params={"bit_depth": bits, "detection_rate": round(detection_rate, 4)},
        )

    @staticmethod
    def _squeeze(x: NDArray, bits: int) -> NDArray[np.float32]:
        levels = 2**bits - 1
        return (np.round(x * levels) / levels).astype(np.float32)


# ---------------------------------------------------------------------------
# Registry & Engine
# ---------------------------------------------------------------------------

DEFENSE_REGISTRY: dict[str, type[BaseDefense]] = {
    DefenseType.ADVERSARIAL_TRAINING.value: AdversarialTrainingDefense,
    DefenseType.INPUT_PREPROCESSING.value: InputPreprocessingDefense,
    DefenseType.ENSEMBLE.value: EnsembleDefense,
    DefenseType.FEATURE_SQUEEZING.value: FeatureSqueezingDefense,
}


class DefenseEngine:
    """Runs one or more defenses and collects results."""

    @staticmethod
    def run(
        adapter: ModelAdapter,
        x_train: NDArray[np.float32],
        y_train: NDArray[np.int64],
        x_test: NDArray[np.float32],
        y_test: NDArray[np.int64],
        configs: list[DefenseConfig],
        attack_config: AttackConfig | None = None,
    ) -> list[DefenseResult]:
        results: list[DefenseResult] = []
        for cfg in configs:
            cls = DEFENSE_REGISTRY.get(cfg.defense_type.value)
            if cls is None:
                raise DefenseError(cfg.defense_type.value, "Unknown defense type")
            defense = cls()
            results.append(defense.apply(adapter, x_train, y_train, x_test, y_test, cfg, attack_config))
        return results
