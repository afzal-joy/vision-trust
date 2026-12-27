"""OOD scoring methods for classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class MahalanobisState:
    mean: np.ndarray
    inv_cov: np.ndarray


def fit_mahalanobis(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    shrinkage: float = 0.05,
) -> dict[int, MahalanobisState]:
    """Fit tied class-conditional Gaussian parameters for Mahalanobis scoring.

    Uses a shared (tied) covariance matrix across classes with shrinkage toward
    the scaled identity (Lee et al. 2018), which remains well-conditioned even
    when per-class sample counts are smaller than the embedding dimension.
    """
    embeddings = np.asarray(embeddings, dtype=float)
    labels = np.asarray(labels)
    if embeddings.ndim != 2 or embeddings.shape[1] == 0:
        raise ValueError("embeddings must have shape [N, D] with D > 0")
    if len(embeddings) != len(labels):
        raise ValueError("embeddings and labels must have the same length")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("embeddings must contain only finite values")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0, 1]")

    means: dict[int, np.ndarray] = {}
    residuals: list[np.ndarray] = []
    for cls in np.unique(labels):
        cls_emb = embeddings[labels == cls]
        if len(cls_emb) == 0:
            continue
        mean = cls_emb.mean(axis=0)
        means[int(cls)] = mean
        residuals.append(cls_emb - mean)

    if len(means) < 1 or len(embeddings) < 2:
        raise ValueError("Could not fit Mahalanobis: insufficient class samples")

    all_res = np.vstack(residuals)
    denom = max(len(all_res) - len(means), 1)
    emp_cov = (all_res.T @ all_res) / denom
    dim = emp_cov.shape[0]
    avg_var = float(np.trace(emp_cov)) / max(dim, 1)
    reg_scale = max(avg_var, 1e-6)
    cov = (1.0 - shrinkage) * emp_cov + shrinkage * reg_scale * np.eye(dim)
    cov += np.eye(dim) * 1e-6
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(cov)

    return {
        cls_id: MahalanobisState(mean=mean, inv_cov=inv_cov)
        for cls_id, mean in means.items()
    }


def mahalanobis_scores(
    embeddings: np.ndarray, states: dict[int, MahalanobisState]
) -> np.ndarray:
    """Return ID-likeness scores (higher means more ID-like)."""
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be [N, D], got {embeddings.shape}")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("embeddings must contain only finite values")
    if not states:
        raise ValueError("states must not be empty")
    scores = []
    for emb in embeddings:
        dists = []
        for state in states.values():
            diff = emb - state.mean
            dist = float(diff.T @ state.inv_cov @ diff)
            dists.append(dist)
        scores.append(-min(dists))
    return np.array(scores, dtype=float)


def max_logit_scores(logits: np.ndarray) -> np.ndarray:
    """Max-logit OOD score (higher = more ID-like).

    Reference: Hendrycks & Gimpel, "A Baseline for Detecting Misclassified and
    Out-of-Distribution Examples" (2017). Simpler than MSP and often similar,
    because it does not squash through softmax.
    """
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2 or logits.shape[1] == 0:
        raise ValueError(f"logits must be [N, C] with C > 0, got {logits.shape}")
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits must contain only finite values")
    return np.asarray(logits.max(axis=1), dtype=float)


def feature_norm_scores(embeddings: np.ndarray) -> np.ndarray:
    """Feature-norm OOD score (higher L2 norm = more ID-like).

    Reference: feature-norm baselines from Lee et al. (2018) and Sun et al. (2022).
    ID samples elicit stronger feature activations than OOD inputs, so positive
    L2 norm measures ID-likeness directly.
    """
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2 or embeddings.shape[1] == 0:
        raise ValueError(
            f"embeddings must be [N, D] with D > 0, got {embeddings.shape}"
        )
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("embeddings must contain only finite values")
    norms: np.ndarray = np.linalg.norm(embeddings, axis=1)
    return norms


def _l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized: np.ndarray = embeddings / np.maximum(norms, 1e-12)
    return normalized


class KNNDetector:
    """KNN distance OOD detector over an ID feature bank.

    Reference: Sun et al., "Out-of-Distribution Detection with Deep Nearest
    Neighbors" (2022). Set ``normalize=True`` to compute distances on
    L2-normalized embeddings; defaults to ``normalize=False`` (raw Euclidean
    feature space).
    """

    name = "knn"
    cost = "cheap"

    def __init__(self, k: int = 10, normalize: bool = False) -> None:
        if k <= 0:
            raise ValueError("k must be > 0")
        self.k = k
        self.normalize = normalize
        self._bank: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray) -> None:
        embeddings = np.asarray(embeddings, dtype=float)
        if embeddings.ndim != 2 or embeddings.shape[1] == 0:
            raise ValueError(
                f"embeddings must be [N, D] with D > 0, got {embeddings.shape}"
            )
        if len(embeddings) == 0:
            raise ValueError("cannot fit KNN on an empty feature bank")
        if not np.all(np.isfinite(embeddings)):
            raise ValueError("embeddings must contain only finite values")
        self._bank = _l2_normalize(embeddings) if self.normalize else embeddings

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """Return ID-likeness (negative mean distance to the k nearest ID points)."""
        if self._bank is None:
            raise RuntimeError("KNNDetector must be fitted first")
        queries = np.asarray(embeddings, dtype=float)
        if queries.ndim != 2 or queries.shape[1] == 0:
            raise ValueError(
                f"embeddings must be [N, D] with D > 0, got {queries.shape}"
            )
        if not np.all(np.isfinite(queries)):
            raise ValueError("embeddings must contain only finite values")
        if self.normalize:
            queries = _l2_normalize(queries)
        k = min(self.k, len(self._bank))
        scores = np.empty(len(queries), dtype=float)
        for index, query in enumerate(queries):
            distances = np.linalg.norm(self._bank - query, axis=1)
            nearest = np.partition(distances, k - 1)[:k]
            scores[index] = -float(nearest.mean())
        return scores


# Backwards-compatible alias
KNNMahalanobisDetector = KNNDetector


def odin_scores(
    model: Any,
    inputs: Any,
    *,
    temperature: float = 1000.0,
    epsilon: float = 0.0014,
) -> np.ndarray:
    """Full input-perturbation ODIN OOD score (higher = more ID-like).

    Reference: Liang et al., "Enhancing The Reliability of Out-of-distribution
    Image Detection in Neural Networks" (2018). Computes the gradient of the
    log temperature-scaled max-softmax w.r.t. the input image, perturbs the input
    along ``-epsilon * sign(grad)``, and returns max-softmax(f(x') / T).
    """
    import torch

    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if epsilon < 0:
        raise ValueError("epsilon must be >= 0")

    was_training = getattr(model, "training", False)
    model.eval()
    try:
        with torch.enable_grad():
            x = inputs.clone().detach().requires_grad_(True)
            logits = model(x)
            if not isinstance(logits, torch.Tensor):
                raise TypeError("Model must return a torch.Tensor of logits for ODIN")
            scaled = logits / temperature
            log_probs = torch.log_softmax(scaled, dim=1)
            preds = logits.detach().argmax(dim=1)
            target_log_prob = log_probs.gather(1, preds.view(-1, 1)).squeeze(1)
            model.zero_grad(set_to_none=True)
            (-target_log_prob.sum()).backward()  # type: ignore[no-untyped-call]
            if x.grad is None:
                raise RuntimeError("ODIN input gradient is missing")
            perturbed = x.detach() - epsilon * x.grad.sign()
        with torch.no_grad():
            perturbed_logits = model(perturbed)
            probs = torch.softmax(perturbed_logits / temperature, dim=1)
            scores: np.ndarray = probs.max(dim=1).values.detach().cpu().numpy()
        return scores.astype(float)
    finally:
        if was_training:
            model.train()


def odin_preprocess(
    logits: np.ndarray,
    temperature: float = 1000.0,
    epsilon: float = 0.0014,
    input_gradient: np.ndarray | None = None,
) -> np.ndarray:
    """Logit-only temperature-scaled MSP helper (degraded ODIN without model).

    Use `odin_scores(model, inputs, ...)` for true input-perturbation ODIN.
    """
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2:
        raise ValueError(f"logits must be [N, C], got {logits.shape}")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    scaled = logits / temperature
    if input_gradient is not None:
        gradient = np.asarray(input_gradient, dtype=float)
        if gradient.shape != logits.shape:
            raise ValueError(
                "input_gradient must match logits shape, got "
                f"{gradient.shape} vs {logits.shape}"
            )
        scaled = scaled - epsilon * np.sign(gradient)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return np.asarray(probs.max(axis=1), dtype=float)
