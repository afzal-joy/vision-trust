"""Pure-NumPy distribution drift monitoring across runs and data slices."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _as_finite_1d(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _as_labels(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    int_arr = arr.astype(np.int64)
    if not np.all(int_arr == arr):
        raise ValueError(f"{name} must contain integer class labels")
    if np.any(int_arr < 0):
        raise ValueError(f"{name} must contain non-negative class labels")
    return int_arr


def _as_embeddings(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty 2D [N, D], got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _psi_from_proportions(
    ref_p: np.ndarray, cur_p: np.ndarray, eps: float = 1e-6
) -> float:
    p = np.maximum(np.asarray(ref_p, dtype=float), eps)
    q = np.maximum(np.asarray(cur_p, dtype=float), eps)
    p = p / p.sum()
    q = q / q.sum()
    val = float(np.sum((q - p) * np.log(q / p)))
    return max(0.0, val)


def compute_confidence_drift(
    ref_confidences: Any,
    cur_confidences: Any,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute KS statistic, 1D Wasserstein-1 distance, and PSI for confidences."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    ref = np.sort(_as_finite_1d(ref_confidences, "ref_confidences"))
    cur = np.sort(_as_finite_1d(cur_confidences, "cur_confidences"))

    grid = np.unique(np.concatenate([ref, cur]))
    cdf_ref = np.searchsorted(ref, grid, side="right") / float(ref.size)
    cdf_cur = np.searchsorted(cur, grid, side="right") / float(cur.size)
    ks_stat = float(np.max(np.abs(cdf_ref - cdf_cur)))

    if grid.size > 1:
        deltas = np.diff(grid)
        # CDF values on interval [grid[i], grid[i+1]) equal cdf_*[:-1].
        w1 = float(np.sum(np.abs(cdf_ref[:-1] - cdf_cur[:-1]) * deltas))
    else:
        w1 = 0.0

    lo = float(min(ref[0], cur[0]))
    hi = float(max(ref[-1], cur[-1]))
    if 0.0 <= lo and hi <= 1.0:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif hi > lo:
        edges = np.linspace(lo, hi, n_bins + 1)
    else:
        edges = np.linspace(lo - 0.5, hi + 0.5, n_bins + 1)

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)
    psi = _psi_from_proportions(
        ref_hist / float(ref.size),
        cur_hist / float(cur.size),
    )

    return {
        "ks_statistic": ks_stat,
        "wasserstein_1": w1,
        "psi": psi,
        "n_ref": int(ref.size),
        "n_cur": int(cur.size),
    }


def compute_prediction_drift(
    ref_labels: Any,
    cur_labels: Any,
    *,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Compute PSI, base-2 JS divergence, and TV distance for discrete predictions."""
    if num_classes is not None and int(num_classes) < 1:
        raise ValueError("num_classes must be >= 1")
    ref = _as_labels(ref_labels, "ref_labels")
    cur = _as_labels(cur_labels, "cur_labels")
    max_obs = int(max(ref.max(), cur.max()))
    k = max(max_obs + 1, int(num_classes)) if num_classes is not None else max_obs + 1

    ref_counts = np.bincount(ref, minlength=k)[:k]
    cur_counts = np.bincount(cur, minlength=k)[:k]
    p = ref_counts.astype(float) / float(ref.size)
    q = cur_counts.astype(float) / float(cur.size)

    tv = float(0.5 * np.sum(np.abs(p - q)))
    m = 0.5 * (p + q)
    js = 0.0
    for dist in (p, q):
        mask = dist > 0.0
        js += 0.5 * float(np.sum(dist[mask] * np.log2(dist[mask] / m[mask])))
    js = float(np.clip(js, 0.0, 1.0))
    psi = _psi_from_proportions(p, q)

    return {
        "psi": psi,
        "js_divergence": js,
        "tv_distance": tv,
        "n_ref": int(ref.size),
        "n_cur": int(cur.size),
        "ref_counts": [int(v) for v in ref_counts.tolist()],
        "cur_counts": [int(v) for v in cur_counts.tolist()],
    }


def _covariance(arr: np.ndarray) -> np.ndarray:
    n, d = arr.shape
    if n <= 1:
        return np.zeros((d, d), dtype=float)
    cov = np.cov(arr, rowvar=False, ddof=1)
    return np.asarray(cov, dtype=float).reshape(d, d)


def _symmetric_sqrt(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, 0.0)
    return np.asarray((vecs * np.sqrt(vals)) @ vecs.T, dtype=float)


def compute_embedding_drift(
    ref_embeddings: Any,
    cur_embeddings: Any,
    *,
    gamma: float | None = None,
) -> dict[str, Any]:
    """Compute pure-NumPy Frechet distance and RBF-kernel MMD on embeddings."""
    ref = _as_embeddings(ref_embeddings, "ref_embeddings")
    cur = _as_embeddings(cur_embeddings, "cur_embeddings")
    if ref.shape[1] != cur.shape[1]:
        raise ValueError(
            f"Embedding dimensions must match, got {ref.shape[1]} and {cur.shape[1]}"
        )
    if gamma is not None and (not np.isfinite(gamma) or gamma <= 0.0):
        raise ValueError("gamma must be a finite value > 0")

    mu_ref = ref.mean(axis=0)
    mu_cur = cur.mean(axis=0)
    cov_ref = _covariance(ref)
    cov_cur = _covariance(cur)

    mean_diff_sq = float(np.sum((mu_ref - mu_cur) ** 2))
    sqrt_ref = _symmetric_sqrt(cov_ref)
    mid = sqrt_ref @ cov_cur @ sqrt_ref
    cov_sqrt = _symmetric_sqrt(mid)
    trace_term = float(np.trace(cov_ref + cov_cur - 2.0 * cov_sqrt))
    frechet = max(0.0, mean_diff_sq + trace_term)

    if gamma is None:
        pooled = np.vstack([ref, cur])
        if pooled.shape[0] > 256:
            idx = np.linspace(0, pooled.shape[0] - 1, 256, dtype=int)
            pooled = pooled[idx]
        p_sq = np.sum(pooled * pooled, axis=1, keepdims=True)
        pdists = np.maximum(0.0, p_sq + p_sq.T - 2.0 * (pooled @ pooled.T))
        tri = pdists[np.triu_indices(pooled.shape[0], k=1)]
        pos = tri[tri > 0.0]
        med = float(np.median(pos)) if pos.size > 0 else 1.0
        eff_gamma = 1.0 / (2.0 * med) if med > 0.0 else 1.0
    else:
        eff_gamma = float(gamma)

    def _rbf(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_sq = np.sum(a * a, axis=1, keepdims=True)
        b_sq = np.sum(b * b, axis=1, keepdims=True)
        d2 = np.maximum(0.0, a_sq + b_sq.T - 2.0 * (a @ b.T))
        return np.asarray(np.exp(-eff_gamma * d2), dtype=float)

    k_rr = _rbf(ref, ref)
    k_cc = _rbf(cur, cur)
    k_rc = _rbf(ref, cur)
    n_ref, n_cur = ref.shape[0], cur.shape[0]

    if n_ref >= 2 and n_cur >= 2:
        sum_rr = float(np.sum(k_rr) - np.trace(k_rr))
        sum_cc = float(np.sum(k_cc) - np.trace(k_cc))
        mmd2 = (
            sum_rr / (n_ref * (n_ref - 1))
            + sum_cc / (n_cur * (n_cur - 1))
            - 2.0 * float(np.mean(k_rc))
        )
    else:
        mmd2 = float(np.mean(k_rr) + np.mean(k_cc) - 2.0 * np.mean(k_rc))
    mmd2_clamped = max(0.0, float(mmd2))
    mmd = float(np.sqrt(mmd2_clamped))

    return {
        "frechet_distance": frechet,
        "mmd_squared": mmd2_clamped,
        "mmd": mmd,
        "gamma": eff_gamma,
        "dim": int(ref.shape[1]),
        "n_ref": int(n_ref),
        "n_cur": int(n_cur),
    }


def _extract_slice_value(record: dict[str, Any], slice_key: str) -> str | None:
    meta = record.get("metadata")
    if isinstance(meta, dict) and slice_key in meta and meta[slice_key] is not None:
        return str(meta[slice_key])
    if slice_key in record and record[slice_key] is not None:
        return str(record[slice_key])
    return None


def compute_slice_drift(
    ref_records: list[dict[str, Any]],
    cur_records: list[dict[str, Any]],
    *,
    slice_key: str,
) -> dict[str, Any]:
    """Group prediction records by `slice_key` and compute per-slice drift."""
    ref_groups: dict[str, list[dict[str, Any]]] = {}
    cur_groups: dict[str, list[dict[str, Any]]] = {}
    for row in ref_records:
        sv = _extract_slice_value(row, slice_key)
        if sv is not None:
            ref_groups.setdefault(sv, []).append(row)
    for row in cur_records:
        sv = _extract_slice_value(row, slice_key)
        if sv is not None:
            cur_groups.setdefault(sv, []).append(row)

    out: dict[str, Any] = {}
    for key in sorted(set(ref_groups) | set(cur_groups)):
        r_rows = ref_groups.get(key, [])
        c_rows = cur_groups.get(key, [])
        if not r_rows or not c_rows:
            out[key] = {
                "n_ref": len(r_rows),
                "n_cur": len(c_rows),
                "status": "unpaired_slice",
            }
            continue
        r_conf = [float(r["confidence"]) for r in r_rows if "confidence" in r]
        c_conf = [float(r["confidence"]) for r in c_rows if "confidence" in r]
        r_lbl = [int(r["pred_label"]) for r in r_rows if "pred_label" in r]
        c_lbl = [int(r["pred_label"]) for r in c_rows if "pred_label" in r]
        entry: dict[str, Any] = {"n_ref": len(r_rows), "n_cur": len(c_rows)}
        if r_conf and c_conf:
            entry["confidence_drift"] = compute_confidence_drift(r_conf, c_conf)
        if r_lbl and c_lbl:
            entry["prediction_drift"] = compute_prediction_drift(r_lbl, c_lbl)
        out[key] = entry
    return out


@dataclass
class DriftReport:
    """Structured drift comparison between a baseline run and a current run."""

    baseline_run: str
    current_run: str
    confidence_drift: dict[str, Any] = field(default_factory=dict)
    prediction_drift: dict[str, Any] = field(default_factory=dict)
    embedding_drift: dict[str, Any] | None = None
    per_slice: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, float | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _extract_run_signals(
    run_dir: Path,
) -> tuple[list[dict[str, Any]], list[float], list[int], np.ndarray | None]:
    cls_file = run_dir / "predictions" / "classification_predictions.jsonl"
    if cls_file.exists():
        rows = _read_jsonl(cls_file)
        confs = [float(r["confidence"]) for r in rows if "confidence" in r]
        labels = [int(r["pred_label"]) for r in rows if "pred_label" in r]
        embs_raw = [r["embedding"] for r in rows if r.get("embedding") is not None]
        emb_arr = (
            np.asarray(embs_raw, dtype=float)
            if len(embs_raw) == len(rows) and embs_raw
            else None
        )
        return rows, confs, labels, emb_arr

    det_file = run_dir / "predictions" / "detection_predictions.jsonl"
    if det_file.exists():
        raw_rows = _read_jsonl(det_file)
        confs = []
        labels = []
        flat_rows: list[dict[str, Any]] = []
        for r in raw_rows:
            scores = r.get("scores") or []
            lbls = r.get("labels") or []
            for sc, lb in zip(scores, lbls, strict=False):
                confs.append(float(sc))
                labels.append(int(lb))
                flat_rows.append(
                    {
                        "sample_id": r.get("sample_id"),
                        "confidence": float(sc),
                        "pred_label": int(lb),
                        "metadata": r.get("metadata", {}),
                    }
                )
        return flat_rows, confs, labels, None

    report_path = run_dir / "report.json"
    if report_path.exists():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        cal = rep.get("sections", {}).get("calibration", {}) or {}
        bins = cal.get("reliability_bins", {}) or {}
        counts = bins.get("counts") or []
        b_confs = bins.get("confidences") or []
        reconstructed: list[float] = []
        for cnt, cval in zip(counts, b_confs, strict=False):
            if int(cnt) > 0:
                reconstructed.extend([float(cval)] * int(cnt))
        if not reconstructed and isinstance(cal.get("avg_confidence"), (int, float)):
            reconstructed = [float(cal["avg_confidence"])]
        return [], reconstructed, [], None

    raise FileNotFoundError(f"Neither predictions nor report.json found in {run_dir}")


def compute_run_drift(
    baseline_run: str | Path,
    current_run: str | Path,
    *,
    slice_key: str | None = None,
    output_path: str | Path | None = None,
) -> DriftReport:
    """Compute confidence, prediction, embedding, and optional slice drift."""
    base_dir = Path(baseline_run)
    curr_dir = Path(current_run)

    base_rep_path = base_dir / "report.json"
    curr_rep_path = curr_dir / "report.json"
    base_id = (
        str(json.loads(base_rep_path.read_text()).get("manifest", {}).get("run_id"))
        if base_rep_path.exists()
        else base_dir.name
    )
    curr_id = (
        str(json.loads(curr_rep_path.read_text()).get("manifest", {}).get("run_id"))
        if curr_rep_path.exists()
        else curr_dir.name
    )

    ref_rows, ref_conf, ref_lbl, ref_emb = _extract_run_signals(base_dir)
    cur_rows, cur_conf, cur_lbl, cur_emb = _extract_run_signals(curr_dir)

    conf_drift = (
        compute_confidence_drift(ref_conf, cur_conf) if ref_conf and cur_conf else {}
    )
    pred_drift = (
        compute_prediction_drift(ref_lbl, cur_lbl) if ref_lbl and cur_lbl else {}
    )
    emb_drift = (
        compute_embedding_drift(ref_emb, cur_emb)
        if ref_emb is not None and cur_emb is not None
        else None
    )
    per_slice = (
        compute_slice_drift(ref_rows, cur_rows, slice_key=slice_key)
        if slice_key and ref_rows and cur_rows
        else {}
    )

    summary: dict[str, float | None] = {
        "confidence_drift": (
            float(conf_drift["ks_statistic"]) if "ks_statistic" in conf_drift else None
        ),
        "prediction_drift": (
            float(pred_drift["tv_distance"]) if "tv_distance" in pred_drift else None
        ),
        "embedding_drift": (
            float(emb_drift["mmd"]) if emb_drift and "mmd" in emb_drift else None
        ),
    }

    report = DriftReport(
        baseline_run=base_id,
        current_run=curr_id,
        confidence_drift=conf_drift,
        prediction_drift=pred_drift,
        embedding_drift=emb_drift,
        per_slice=per_slice,
        summary=summary,
    )
    if output_path is not None:
        report.save(output_path)
    return report
