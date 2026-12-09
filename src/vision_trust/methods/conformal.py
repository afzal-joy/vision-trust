"""Split conformal prediction for distribution-free uncertainty & abstention.

References:
- Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction and
  Distribution-Free Uncertainty Quantification" (2021).
- Sadinle et al., "Least Ambiguous Set-Valued Classifiers with Bounded Error
  Levels" (2019) for LAC (`1 - p[y]`).
- Romano et al., "Classification with Valid and Adaptive Coverage" (NeurIPS 2020)
  for Adaptive Prediction Sets (APS).

Provides finite-sample coverage guarantees P(Y in C(X)) >= 1 - alpha under
exchangeability, plus an explicit abstention signal when |C(X)| != 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class ConformalCalibrationResult:
    """Fitted split-conformal quantile state."""

    alpha: float
    score: str
    qhat: float
    n_calibration: int


@dataclass(frozen=True)
class ConformalMetrics:
    """Evaluation summary for conformal prediction sets."""

    alpha: float
    target_coverage: float
    empirical_coverage: float
    avg_set_size: float
    singleton_rate: float
    empty_set_rate: float
    abstain_rate: float
    singleton_accuracy: float
    qhat: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "target_coverage": self.target_coverage,
            "empirical_coverage": self.empirical_coverage,
            "avg_set_size": self.avg_set_size,
            "singleton_rate": self.singleton_rate,
            "empty_set_rate": self.empty_set_rate,
            "abstain_rate": self.abstain_rate,
            "singleton_accuracy": self.singleton_accuracy,
            "qhat": self.qhat,
            "n": self.n,
        }


def _validate_inputs(
    probs: np.ndarray, targets: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] == 0:
        raise ValueError(f"probs must have non-empty shape [N, C], got {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("probs must contain only finite values")
    if targets is None:
        return p, None
    t = np.asarray(targets, dtype=int).reshape(-1)
    if len(t) != len(p):
        raise ValueError("probs and targets must have the same length")
    if int(t.min()) < 0 or int(t.max()) >= p.shape[1]:
        raise ValueError(
            f"targets must be valid class indices in [0, {p.shape[1] - 1}]"
        )
    return p, t


class SplitConformalClassifier:
    """Split conformal classifier producing valid prediction sets."""

    name = "conformal"
    cost = "cheap"

    def __init__(
        self,
        alpha: float = 0.1,
        score: Literal["lac", "aps"] = "aps",
        *,
        randomized: bool = True,
        seed: int = 0,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if score not in ("lac", "aps"):
            raise ValueError(f"score must be 'lac' or 'aps', got {score!r}")
        self.alpha = float(alpha)
        self.score = score
        self.randomized = bool(randomized)
        self.seed = int(seed)
        self.qhat: float | None = None
        self.n_calibration: int = 0

    def _nonconformity_scores(
        self, probs: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        if self.score == "lac":
            true_probs = probs[np.arange(len(targets)), targets]
            result: np.ndarray = 1.0 - true_probs
            return result
        order = np.argsort(-probs, axis=1, kind="stable")
        sorted_probs = np.take_along_axis(probs, order, axis=1)
        cum_probs = np.cumsum(sorted_probs, axis=1)
        ranks = np.argmax(order == targets[:, None], axis=1)
        rows = np.arange(len(targets))
        if not self.randomized:
            aps_scores: np.ndarray = cum_probs[rows, ranks]
            return aps_scores
        cum_before = cum_probs - sorted_probs
        u = np.random.default_rng(self.seed).uniform(0.0, 1.0, size=len(targets))
        rand_scores: np.ndarray = (
            cum_before[rows, ranks] + u * sorted_probs[rows, ranks]
        )
        return rand_scores

    def fit(self, probs: np.ndarray, targets: np.ndarray) -> ConformalCalibrationResult:
        """Fit the finite-sample conformal quantile on a calibration split."""
        p, t = _validate_inputs(probs, targets)
        assert t is not None
        scores = self._nonconformity_scores(p, t)
        n = len(scores)
        k = math.ceil((n + 1) * (1.0 - self.alpha))
        qhat = float("inf") if k > n else float(np.sort(scores)[k - 1])
        self.qhat = qhat
        self.n_calibration = n
        return ConformalCalibrationResult(
            alpha=self.alpha,
            score=self.score,
            qhat=qhat,
            n_calibration=n,
        )

    def predict_sets(self, probs: np.ndarray) -> list[list[int]]:
        """Return conformal prediction sets for each sample."""
        if self.qhat is None:
            raise RuntimeError(
                "SplitConformalClassifier must be fitted before predict_sets"
            )
        p, _ = _validate_inputs(probs)
        qhat = self.qhat
        if self.score == "lac":
            threshold = 1.0 - qhat
            return [[int(c) for c in np.where(row >= threshold)[0]] for row in p]

        order = np.argsort(-p, axis=1, kind="stable")
        sorted_probs = np.take_along_axis(p, order, axis=1)
        cum_inclusive = np.cumsum(sorted_probs, axis=1)
        cum_before = cum_inclusive - sorted_probs
        sets: list[list[int]] = []
        if not self.randomized:
            for i in range(len(p)):
                if math.isinf(qhat):
                    chosen = order[i]
                else:
                    # Stop at the first class reaching cumulative mass >= qhat
                    # (ignoring trailing p == 0 classes unless qhat == inf).
                    target_mass = (
                        min(qhat, float(cum_inclusive[i, -1]) - 1e-12)
                        if qhat >= 1.0 - 1e-12
                        else qhat
                    )
                    stop_idx = int(
                        np.searchsorted(cum_inclusive[i], target_mass, side="left")
                    )
                    if stop_idx >= len(order[i]):
                        chosen = order[i]
                    elif qhat == 0.0 and sorted_probs[i, 0] > 0.0:
                        chosen = order[i][:0]
                    else:
                        chosen = order[i][: stop_idx + 1]
                sets.append([int(c) for c in chosen])
            return sets

        u = np.random.default_rng(self.seed + 1).uniform(0.0, 1.0, size=len(p))
        for i in range(len(p)):
            if math.isinf(qhat):
                chosen = order[i]
            else:
                keep = (cum_before[i] + u[i] * sorted_probs[i]) <= qhat
                chosen = order[i][keep]
            sets.append([int(c) for c in chosen])
        return sets

    def evaluate(self, probs: np.ndarray, targets: np.ndarray) -> ConformalMetrics:
        """Evaluate empirical coverage, set size, and abstention metrics."""
        p, t = _validate_inputs(probs, targets)
        assert t is not None
        sets = self.predict_sets(p)
        n = len(sets)
        covered = sum(1 for s, y in zip(sets, t, strict=True) if int(y) in s)
        sizes = np.array([len(s) for s in sets], dtype=float)
        singleton_mask = sizes == 1
        empty_mask = sizes == 0
        singleton_correct = sum(
            1
            for s, y, is_single in zip(sets, t, singleton_mask, strict=True)
            if is_single and s[0] == int(y)
        )
        n_single = int(singleton_mask.sum())
        return ConformalMetrics(
            alpha=self.alpha,
            target_coverage=1.0 - self.alpha,
            empirical_coverage=covered / n,
            avg_set_size=float(sizes.mean()),
            singleton_rate=n_single / n,
            empty_set_rate=float(empty_mask.mean()),
            abstain_rate=float((~singleton_mask).mean()),
            singleton_accuracy=(singleton_correct / n_single) if n_single > 0 else 0.0,
            qhat=float(self.qhat if self.qhat is not None else 0.0),
            n=n,
        )
