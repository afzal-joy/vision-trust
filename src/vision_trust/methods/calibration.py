"""Post-hoc calibration methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TemperatureScalingResult:
    temperature: float


def _nll_and_grad_beta(
    logits: np.ndarray, targets: np.ndarray, beta: float
) -> tuple[float, float, float]:
    """Compute NLL, dNLL/dbeta, and d2NLL/dbeta2 for inverse temperature beta=1/T."""
    scaled = logits * beta
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    rows = np.arange(n)
    true_logits = logits[rows, targets]
    # NLL = mean(logsumexp(beta * z) - beta * z_y)
    lse = scaled.max(axis=1) + np.log(exp.sum(axis=1))
    loss = float(np.mean(lse - scaled[rows, targets]))
    ez = np.sum(probs * logits, axis=1)
    grad = float(np.mean(ez - true_logits))
    ez2 = np.sum(probs * (logits**2), axis=1)
    hess = float(np.mean(np.maximum(ez2 - ez**2, 0.0)))
    return loss, grad, hess


class TemperatureScaler:
    """Fit a single temperature parameter on logits (pure NumPy, torch-free)."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
        *,
        max_iter: int = 100,
        lr: float = 0.01,
    ) -> TemperatureScalingResult:
        del lr  # Retained for API compatibility.
        logits_arr = np.asarray(logits, dtype=np.float64)
        targets_arr = np.asarray(targets, dtype=np.int64).reshape(-1)
        if logits_arr.ndim != 2 or logits_arr.shape[0] == 0 or logits_arr.shape[1] == 0:
            raise ValueError(
                f"logits must have non-empty shape [N, C], got {logits_arr.shape}"
            )
        if len(targets_arr) != logits_arr.shape[0]:
            raise ValueError("logits and targets must have the same length")
        if not np.all(np.isfinite(logits_arr)):
            raise ValueError("logits must contain only finite values")
        min_t = int(targets_arr.min())
        max_t = int(targets_arr.max())
        if min_t < 0 or max_t >= logits_arr.shape[1]:
            raise ValueError(
                f"targets must be valid class indices in [0, {logits_arr.shape[1] - 1}]"
            )

        if logits_arr.shape[1] == 1:
            self.temperature = 1.0
            return TemperatureScalingResult(temperature=1.0)

        # Safeguarded Newton-bisection over beta = 1 / T in [1e-3, 1e3].
        lo, hi = 1e-3, 1e3
        _, g_lo, _ = _nll_and_grad_beta(logits_arr, targets_arr, lo)
        if g_lo >= 0.0:
            beta = lo
        else:
            _, g_hi, _ = _nll_and_grad_beta(logits_arr, targets_arr, hi)
            if g_hi <= 0.0:
                beta = hi
            else:
                beta = 1.0
                for _ in range(max(1, max_iter)):
                    _, grad, hess = _nll_and_grad_beta(logits_arr, targets_arr, beta)
                    if abs(grad) < 1e-10:
                        break
                    if grad > 0.0:
                        hi = beta
                    else:
                        lo = beta
                    cand = beta - grad / hess if hess > 1e-12 else 0.5 * (lo + hi)
                    if not (lo < cand < hi):
                        cand = 0.5 * (lo + hi)
                    if abs(cand - beta) < 1e-12:
                        beta = cand
                        break
                    beta = cand

        self.temperature = max(1.0 / beta, 1e-3)
        return TemperatureScalingResult(temperature=float(self.temperature))

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("logits must contain only finite values")
        temp = max(float(self.temperature), 1e-3)
        return np.asarray(arr / temp, dtype=np.float64)

    @staticmethod
    def logits_to_probs(logits: np.ndarray) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(
                f"logits must have non-empty shape [N, C], got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("logits must contain only finite values")
        shifted = arr - arr.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return np.asarray(exp / exp.sum(axis=1, keepdims=True), dtype=np.float64)


class IsotonicCalibrator:
    """Isotonic regression calibration on the top-label confidence.

    Reference: Zadrozny & Elkan, "Transforming Classifier Scores into Accurate
    Multiclass Probability Estimates" (2002). Non-parametric and monotone, so it
    can beat temperature scaling when the calibration curve is not sigmoid — but
    it needs more fitting data to avoid overfitting.
    """

    name = "isotonic"
    cost = "cheap"

    def __init__(self) -> None:
        self._x: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def fit(self, probs: np.ndarray, targets: np.ndarray) -> None:
        probs_arr = np.asarray(probs, dtype=float)
        targets_arr = np.asarray(targets, dtype=int).reshape(-1)
        if probs_arr.ndim != 2 or probs_arr.shape[0] == 0 or probs_arr.shape[1] == 0:
            raise ValueError(
                f"probs must have non-empty shape [N, C], got {probs_arr.shape}"
            )
        if len(targets_arr) != probs_arr.shape[0]:
            raise ValueError("probs and targets must have the same length")
        if not np.all(np.isfinite(probs_arr)):
            raise ValueError("probs must contain only finite values")
        min_t = int(targets_arr.min())
        max_t = int(targets_arr.max())
        if min_t < 0 or max_t >= probs_arr.shape[1]:
            raise ValueError(
                f"targets must be valid class indices in [0, {probs_arr.shape[1] - 1}]"
            )

        confidences = probs_arr.max(axis=1)
        correct = (probs_arr.argmax(axis=1) == targets_arr).astype(float)

        unique_x, inverse = np.unique(confidences, return_inverse=True)
        sums = np.zeros(len(unique_x))
        counts = np.zeros(len(unique_x))
        for position, x_index in enumerate(inverse):
            sums[x_index] += correct[position]
            counts[x_index] += 1.0

        # Pool-adjacent-violators over [x_lo, x_hi, sum, count] blocks so merged
        # plateaus preserve both endpoints for piecewise-linear interpolation.
        blocks: list[list[float]] = [
            [float(x), float(x), float(sum_), float(count)]
            for x, sum_, count in zip(unique_x, sums, counts, strict=True)
        ]
        index = 0
        while index < len(blocks) - 1:
            left, right = blocks[index], blocks[index + 1]
            left_mean = left[2] / max(left[3], 1.0)
            right_mean = right[2] / max(right[3], 1.0)
            if left_mean <= right_mean + 1e-12:
                index += 1
                continue
            merged = [left[0], right[1], left[2] + right[2], left[3] + right[3]]
            blocks[index] = merged
            del blocks[index + 1]
            index = max(index - 1, 0)

        xs: list[float] = []
        ys: list[float] = []
        for x_lo, x_hi, block_sum, block_count in blocks:
            y_val = block_sum / max(block_count, 1.0)
            xs.append(x_lo)
            ys.append(y_val)
            if x_hi > x_lo:
                xs.append(x_hi)
                ys.append(y_val)
        self._x = np.array(xs, dtype=float)
        self._y = np.array(ys, dtype=float)

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Return probabilities whose top-label confidence follows the isotonic map.

        The calibrated confidence replaces the top-class probability and the
        remaining mass is redistributed proportionally over the other classes, so
        rows still sum to 1 and the predicted class is unchanged.
        """
        if self._x is None or self._y is None:
            raise RuntimeError("IsotonicCalibrator must be fitted before transform")
        probs = np.asarray(probs, dtype=float)
        if probs.ndim != 2 or probs.shape[1] == 0:
            raise ValueError(f"probs must have shape [N, C], got {probs.shape}")
        if not np.all(np.isfinite(probs)):
            raise ValueError("probs must contain only finite values")
        if probs.shape[0] == 0:
            return np.empty_like(probs)
        confidences = probs.max(axis=1)
        calibrated = np.interp(confidences, self._x, self._y)
        # Keep the map inside a valid probability range.
        calibrated = np.clip(calibrated, 1e-6, 1.0 - 1e-6)

        out = np.empty_like(probs)
        top = probs.argmax(axis=1)
        for row in range(probs.shape[0]):
            mask = np.ones(probs.shape[1], dtype=bool)
            mask[top[row]] = False
            others = probs[row, mask]
            other_total = float(others.sum())
            remainder = max(1.0 - calibrated[row], 0.0)
            if other_total > 0:
                out[row, mask] = others / other_total * remainder
            else:
                out[row, mask] = remainder / max(int(mask.sum()), 1)
            # Calibration must not change the predicted class: keep the top class
            # above every other class.
            runner_up = float(out[row, mask].max()) if mask.any() else 0.0
            out[row, top[row]] = max(calibrated[row], min(1.0, runner_up + 1e-6))
            total = out[row].sum()
            if total > 0:
                out[row] /= total
        return out
