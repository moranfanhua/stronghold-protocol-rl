"""Zero-dependency pure-Python linear scorers for immediate end-to-end training & verification.

Even before installing PyTorch, these models support:
  - Softmax cross-entropy Behavior Cloning & Return-Weighted BC over variable candidate action sets
  - Logistic regression battle/deploy outcome prediction
  - JSON checkpoint persistence & hot-reloading in the policy server
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence


def _dot(w: Sequence[float], x: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(w, x))


def _softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not logits:
        return []
    t = max(1e-4, temperature)
    scaled = [v / t for v in logits]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class LinearActionScorer:
    """Scores each candidate action x_i via s_i = w · x_i + b and trains with weighted cross-entropy."""

    def __init__(self, input_dim: int) -> None:
        self.input_dim = input_dim
        self.weights: list[float] = [0.0] * input_dim
        self.bias: float = 0.0

    def score_candidates(self, feat_list: Sequence[Sequence[float]]) -> list[float]:
        return [_dot(self.weights, x) + self.bias for x in feat_list]

    def action_probs(self, feat_list: Sequence[Sequence[float]], temperature: float = 1.0) -> list[float]:
        return _softmax(self.score_candidates(feat_list), temperature=temperature)

    def fit(
        self,
        samples: Sequence[tuple[list[list[float]], int, float]],
        epochs: int = 30,
        lr: float = 0.05,
        l2: float = 1e-4,
    ) -> dict[str, float]:
        """Train on [(candidate_feats, chosen_idx, sample_weight), ...]."""
        if not samples:
            return {"loss": 0.0, "accuracy": 0.0, "num_samples": 0}

        last_loss = 0.0
        last_acc = 0.0
        total_w = sum(max(1e-6, w) for _, _, w in samples)

        for _ in range(epochs):
            grad_w = [0.0] * self.input_dim
            loss_sum = 0.0
            correct = 0

            for feats, target_idx, weight in samples:
                w_s = max(1e-6, float(weight))
                logits = self.score_candidates(feats)
                probs = _softmax(logits, temperature=1.0)
                if probs.index(max(probs)) == target_idx:
                    correct += 1
                p_t = max(1e-12, probs[target_idx])
                loss_sum += -w_s * math.log(p_t)

                for i, feat in enumerate(feats):
                    diff = (probs[i] - (1.0 if i == target_idx else 0.0)) * w_s
                    for d in range(self.input_dim):
                        grad_w[d] += diff * feat[d]

            inv = 1.0 / total_w
            for d in range(self.input_dim):
                self.weights[d] -= lr * (grad_w[d] * inv + l2 * self.weights[d])

            last_loss = loss_sum * inv
            last_acc = correct / len(samples)

        return {
            "loss": round(last_loss, 6),
            "accuracy": round(last_acc, 4),
            "num_samples": len(samples),
        }

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "linear_action_scorer_v1",
            "input_dim": self.input_dim,
            "weights": self.weights,
            "bias": self.bias,
            "meta": meta or {},
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LinearActionScorer":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(int(raw["input_dim"]))
        model.weights = [float(v) for v in raw["weights"]]
        model.bias = float(raw.get("bias", 0.0))
        return model


class LinearBinaryScorer:
    """Predicts round survival / win probability for a candidate deploy tile."""

    def __init__(self, input_dim: int) -> None:
        self.input_dim = input_dim
        self.weights: list[float] = [0.0] * input_dim
        self.bias: float = 0.0

    def predict(self, feat: Sequence[float]) -> float:
        return _sigmoid(_dot(self.weights, feat) + self.bias)

    def fit(
        self,
        samples: Sequence[tuple[list[float], float]],
        epochs: int = 40,
        lr: float = 0.05,
        l2: float = 1e-4,
    ) -> dict[str, float]:
        if not samples:
            return {"bce_loss": 0.0, "num_samples": 0}

        n = len(samples)
        last_loss = 0.0
        for _ in range(epochs):
            grad_w = [0.0] * self.input_dim
            grad_b = 0.0
            loss_sum = 0.0
            for feat, y in samples:
                p = _sigmoid(_dot(self.weights, feat) + self.bias)
                p_clip = min(1.0 - 1e-9, max(1e-9, p))
                loss_sum += -(y * math.log(p_clip) + (1.0 - y) * math.log(1.0 - p_clip))
                err = p - y
                grad_b += err
                for d in range(self.input_dim):
                    grad_w[d] += err * feat[d]
            for d in range(self.input_dim):
                self.weights[d] -= lr * (grad_w[d] / n + l2 * self.weights[d])
            self.bias -= lr * (grad_b / n)
            last_loss = loss_sum / n

        return {"bce_loss": round(last_loss, 6), "num_samples": n}

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "linear_binary_scorer_v1",
            "input_dim": self.input_dim,
            "weights": self.weights,
            "bias": self.bias,
            "meta": meta or {},
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LinearBinaryScorer":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(int(raw["input_dim"]))
        model.weights = [float(v) for v in raw["weights"]]
        model.bias = float(raw.get("bias", 0.0))
        return model
