"""Adversarial attack implementations: FGSM, PGD, C&W, DeepFool, Boundary.

All attacks operate on numpy arrays and use the ModelAdapter interface,
keeping them model-agnostic across PyTorch and scikit-learn classifiers.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from arb.exceptions import AttackError
from arb.models import AttackConfig, AttackResult, AttackType


# ---------------------------------------------------------------------------
# Model adapter (unified interface for PyTorch / sklearn)
# ---------------------------------------------------------------------------

class ModelAdapter:
    """Unified interface wrapping PyTorch or sklearn models for attack evaluation."""

    def __init__(self, model: Any, device: str = "cpu") -> None:
        self._is_torch = isinstance(model, nn.Module)
        self.device = device

        if self._is_torch:
            self.model = model.to(device).eval()
        elif hasattr(model, "predict_proba"):
            self.model = model
        else:
            raise AttackError("adapter", "Model must be nn.Module or support predict_proba")

    def predict(self, x: NDArray[np.float32]) -> NDArray[np.int64]:
        if self._is_torch:
            with torch.no_grad():
                t = torch.tensor(x, dtype=torch.float32, device=self.device)
                return self.model(t).argmax(dim=-1).cpu().numpy().astype(np.int64)
        return self.model.predict(x).astype(np.int64)

    def predict_proba(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        if self._is_torch:
            with torch.no_grad():
                t = torch.tensor(x, dtype=torch.float32, device=self.device)
                return torch.softmax(self.model(t), dim=-1).cpu().numpy().astype(np.float32)
        return self.model.predict_proba(x).astype(np.float32)

    def get_gradients(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> NDArray[np.float32]:
        if not self._is_torch:
            return self._numerical_grad(x, y)
        xt = torch.tensor(x, dtype=torch.float32, device=self.device, requires_grad=True)
        yt = torch.tensor(y, dtype=torch.long, device=self.device)
        loss = nn.functional.cross_entropy(self.model(xt), yt)
        loss.backward()
        assert xt.grad is not None
        return xt.grad.cpu().numpy().astype(np.float32)

    def _numerical_grad(
        self, x: NDArray[np.float32], y: NDArray[np.int64], delta: float = 1e-4
    ) -> NDArray[np.float32]:
        grad = np.zeros_like(x)
        flat = x.reshape(len(x), -1)
        grad_flat = grad.reshape(len(x), -1)
        probs = self.predict_proba(x)
        base_loss = -np.log(np.array([probs[i, y[i]] for i in range(len(x))]) + 1e-10)
        dims = np.random.choice(flat.shape[1], min(50, flat.shape[1]), replace=False)
        for d in dims:
            xp = flat.copy(); xp[:, d] += delta
            pp = self.predict_proba(xp.reshape(x.shape))
            loss_p = -np.log(np.array([pp[i, y[i]] for i in range(len(x))]) + 1e-10)
            grad_flat[:, d] = (loss_p - base_loss) / delta
        return grad.astype(np.float32)

    def num_classes(self) -> int:
        if self._is_torch:
            for m in reversed(list(self.model.modules())):
                if isinstance(m, nn.Linear):
                    return m.out_features
            raise AttackError("adapter", "Cannot infer num_classes from model")
        return len(self.model.classes_)

    def measure_latency(self, x: NDArray[np.float32], n_runs: int = 50) -> dict[str, float]:
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            self.predict(x[:1])
            times.append((time.perf_counter() - t0) * 1000)
        arr = np.array(times)
        return {
            "mean_ms": float(np.mean(arr)), "std_ms": float(np.std(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
        }


# ---------------------------------------------------------------------------
# Base attack class
# ---------------------------------------------------------------------------

class BaseAttack(ABC):
    """Abstract base class for adversarial attacks."""

    name: str = "base"

    @abstractmethod
    def generate(
        self, adapter: ModelAdapter, x: NDArray[np.float32], y: NDArray[np.int64],
        config: AttackConfig,
    ) -> NDArray[np.float32]:
        ...

    def evaluate(
        self, adapter: ModelAdapter, x: NDArray[np.float32], y: NDArray[np.int64],
        config: AttackConfig,
    ) -> AttackResult:
        t0 = time.perf_counter()
        clean_preds = adapter.predict(x)
        clean_correct = clean_preds == y

        try:
            x_adv = self.generate(adapter, x, y, config)
        except Exception as e:
            raise AttackError(self.name, str(e)) from e

        x_adv = np.clip(x_adv, 0.0, 1.0)
        adv_preds = adapter.predict(x_adv)
        adv_correct = adv_preds == y

        classes = sorted(set(y.tolist()))
        pc_clean: dict[int, float] = {}
        pc_robust: dict[int, float] = {}
        for c in classes:
            mask = y == c
            if mask.sum() > 0:
                pc_clean[c] = float(np.mean(clean_correct[mask]))
                pc_robust[c] = float(np.mean(adv_correct[mask]))

        delta = (x_adv - x).reshape(len(x), -1)
        norms = {
            "l2_mean": float(np.mean(np.sqrt(np.sum(delta**2, axis=1)))),
            "linf_mean": float(np.mean(np.max(np.abs(delta), axis=1))),
            "linf_max": float(np.max(np.abs(delta))),
        }

        return AttackResult(
            attack_type=self.name, epsilon=config.epsilon,
            clean_accuracy=float(np.mean(clean_correct)),
            robust_accuracy=float(np.mean(adv_correct)),
            per_class_clean=pc_clean, per_class_robust=pc_robust,
            perturbation_norms=norms,
            success_rate=float(np.mean(clean_correct & ~adv_correct)),
            num_samples=len(x),
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            params={"epsilon": config.epsilon},
        )


# ---------------------------------------------------------------------------
# FGSM
# ---------------------------------------------------------------------------

class FGSMAttack(BaseAttack):
    """Fast Gradient Sign Method (Goodfellow et al., 2014)."""
    name = "fgsm"

    def generate(
        self, adapter: ModelAdapter, x: NDArray[np.float32], y: NDArray[np.int64],
        config: AttackConfig,
    ) -> NDArray[np.float32]:
        grad = adapter.get_gradients(x, y)
        return np.clip(x + config.epsilon * np.sign(grad), 0, 1).astype(np.float32)


# ---------------------------------------------------------------------------
# PGD
# ---------------------------------------------------------------------------

class PGDAttack(BaseAttack):
    """Projected Gradient Descent (Madry et al., 2018)."""
    name = "pgd"

    def generate(
        self, adapter: ModelAdapter, x: NDArray[np.float32], y: NDArray[np.int64],
        config: AttackConfig,
    ) -> NDArray[np.float32]:
        eps = config.epsilon
        step_size = config.step_size or eps / max(config.steps // 4, 1)
        x_adv = x + np.random.uniform(-eps, eps, x.shape).astype(np.float32)
        x_adv = np.clip(x_adv, 0, 1)

        for _ in range(config.steps):
            grad = adapter.get_gradients(x_adv, y)
            x_adv = x_adv + step_size * np.sign(grad)
            x_adv = np.clip(x + np.clip(x_adv - x, -eps, eps), 0, 1).astype(np.float32)
        return x_adv


# ---------------------------------------------------------------------------
# C&W L2
# ---------------------------------------------------------------------------

class CWAttack(BaseAttack):
    """Carlini & Wagner L2 attack (Carlini and Wagner, 2017)."""
    name = "cw"

    def generate(
        self, adapter: ModelAdapter, x: NDArray[np.float32], y: NDArray[np.int64],
        config: AttackConfig,
    ) -> NDArray[np.float32]:
        if not isinstance(adapter.model, nn.Module):
            return x.copy()  # C&W requires differentiable model

        device = adapter.device
        x_adv = x.copy()
        for i in range(len(x)):
            x_adv[i] = self._single(adapter.model, x[i], int(y[i]), device, config)
        return np.clip(x_adv, 0, 1).astype(np.float32)

    @staticmethod
    def _single(
        model: nn.Module, x_np: NDArray, label: int, device: str, cfg: AttackConfig,
    ) -> NDArray[np.float32]:
        x_t = torch.tensor(x_np[np.newaxis], dtype=torch.float32, device=device)
        w = torch.atanh(x_t.clamp(-0.999, 0.999)).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=0.01)
        best, best_l2 = x_t.clone(), float("inf")
        c = 1e-3

        for _ in range(min(cfg.max_iterations, 300)):
            xa = (torch.tanh(w) + 1) / 2
            l2 = torch.sum((xa - x_t) ** 2)
            logits = model(xa)
            real = logits[0, label]
            other_max = torch.cat([logits[0, :label], logits[0, label+1:]]).max()
            f = torch.clamp(real - other_max + cfg.confidence, min=0)
            loss = l2 + c * f
            opt.zero_grad(); loss.backward(); opt.step()

            with torch.no_grad():
                if model(xa).argmax(-1).item() != label and l2.item() < best_l2:
                    best, best_l2 = xa.clone(), l2.item()
        return best.detach().cpu().numpy()[0]


# ---------------------------------------------------------------------------
# DeepFool
# ---------------------------------------------------------------------------

class DeepFoolAttack(BaseAttack):
    """DeepFool: minimal perturbation to cross decision boundary (Moosavi-Dezfooli et al., 2016)."""
    name = "deepfool"

    def generate(
        self, adapter: ModelAdapter, x: NDArray[np.float32], y: NDArray[np.int64],
        config: AttackConfig,
    ) -> NDArray[np.float32]:
        x_adv = np.zeros_like(x)
        for i in range(len(x)):
            x_adv[i] = self._single(adapter, x[i], int(y[i]), config)
        return np.clip(x_adv, 0, 1).astype(np.float32)

    @staticmethod
    def _single(
        adapter: ModelAdapter, x0: NDArray, label: int, cfg: AttackConfig,
        max_iter: int = 50, overshoot: float = 0.02,
    ) -> NDArray[np.float32]:
        x_i = x0.copy()
        n_classes = adapter.num_classes()

        for _ in range(max_iter):
            probs = adapter.predict_proba(x_i[np.newaxis])[0]
            pred = int(np.argmax(probs))
            if pred != label:
                break

            # Estimate gradients for all classes
            grads: list[NDArray] = []
            for c in range(n_classes):
                fake_y = np.array([c], dtype=np.int64)
                g = adapter.get_gradients(x_i[np.newaxis], fake_y)[0]
                grads.append(g)

            grad_orig = grads[label]
            min_pert = float("inf")
            best_delta = np.zeros_like(x0)

            for k in range(n_classes):
                if k == label:
                    continue
                w_k = grads[k] - grad_orig
                f_k = float(probs[k] - probs[label])
                w_norm = float(np.linalg.norm(w_k.ravel())) + 1e-10
                pert = abs(f_k) / w_norm
                if pert < min_pert:
                    min_pert = pert
                    best_delta = (pert + 1e-4) * w_k / w_norm

            x_i = x_i + (1 + overshoot) * best_delta

        return x_i.astype(np.float32)


# ---------------------------------------------------------------------------
# Boundary Attack
# ---------------------------------------------------------------------------

class BoundaryAttack(BaseAttack):
    """Decision-based Boundary Attack (Brendel et al., 2018)."""
    name = "boundary"

    def generate(
        self, adapter: ModelAdapter, x: NDArray[np.float32], y: NDArray[np.int64],
        config: AttackConfig,
    ) -> NDArray[np.float32]:
        x_adv = np.zeros_like(x)
        for i in range(len(x)):
            x_adv[i] = self._single(adapter, x[i], int(y[i]), config)
        return np.clip(x_adv, 0, 1).astype(np.float32)

    @staticmethod
    def _single(
        adapter: ModelAdapter, x0: NDArray, label: int, cfg: AttackConfig,
    ) -> NDArray[np.float32]:
        # Find adversarial starting point
        x_adv: NDArray | None = None
        for _ in range(500):
            x_rand = np.random.uniform(0, 1, x0.shape).astype(np.float32)
            if adapter.predict(x_rand[np.newaxis])[0] != label:
                x_adv = x_rand; break
        if x_adv is None:
            return x0.copy()

        best_dist = float(np.linalg.norm(x_adv.ravel() - x0.ravel()))
        sp_step, src_step = 0.01, 0.01

        for step in range(min(cfg.max_queries, 3000)):
            flat = x_adv.ravel() - x0.ravel()
            pert = np.random.randn(len(flat)).astype(np.float32)
            pert -= np.dot(pert, flat) / (np.dot(flat, flat) + 1e-10) * flat
            pert /= (np.linalg.norm(pert) + 1e-10)

            cand = x_adv.ravel() + sp_step * best_dist * pert
            diff = cand - x0.ravel()
            cand = x0.ravel() + diff / (np.linalg.norm(diff) + 1e-10) * best_dist
            cand = cand + src_step * (x0.ravel() - cand)
            cand = np.clip(cand, 0, 1).reshape(x0.shape)

            if adapter.predict(cand[np.newaxis])[0] != label:
                d = float(np.linalg.norm(cand.ravel() - x0.ravel()))
                if d < best_dist:
                    x_adv, best_dist = cand, d

            if step % 200 == 199:
                sp_step *= 0.9; src_step *= 0.9

        return x_adv.astype(np.float32)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ATTACK_REGISTRY: dict[str, type[BaseAttack]] = {
    AttackType.FGSM.value: FGSMAttack,
    AttackType.PGD.value: PGDAttack,
    AttackType.CW.value: CWAttack,
    AttackType.DEEPFOOL.value: DeepFoolAttack,
    AttackType.BOUNDARY.value: BoundaryAttack,
}


class AttackEngine:
    """Runs one or more attacks and collects results."""

    @staticmethod
    def run(
        adapter: ModelAdapter, x: NDArray[np.float32], y: NDArray[np.int64],
        configs: list[AttackConfig],
    ) -> list[AttackResult]:
        results: list[AttackResult] = []
        for cfg in configs:
            cls = ATTACK_REGISTRY.get(cfg.attack_type.value)
            if cls is None:
                raise AttackError(cfg.attack_type.value, "Unknown attack type")
            attack = cls()
            results.append(attack.evaluate(adapter, x, y, cfg))
        return results
