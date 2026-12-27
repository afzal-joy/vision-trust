"""Plotting helpers for vision-trust reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _new_figure(figsize: tuple[float, float]) -> tuple[Figure, Any]:
    """Create an offscreen Agg Figure without changing global matplotlib backend."""
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig, fig.add_subplot(111)


def save_reliability_diagram(
    bins: dict[str, Any], path: str | Path, title: str = "Reliability Diagram"
) -> Path:
    """Standard reliability diagram.

    Blue bars are observed accuracy per confidence bin; orange dots are the mean
    confidence of that bin. Bars below the diagonal mean overconfidence, bars
    above mean underconfidence. Bins with very few samples are drawn faded and
    labelled with their count, because a single sample can look dramatic and mean
    nothing.

    An earlier version drew the gap as a stacked bar, which rendered a
    *negative* gap as a full-height grey block and made well-calibrated bins look
    broken. Gaps are now shown as the distance between bar and dot instead.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    confidences = np.array(bins.get("confidences", []), dtype=float)
    accuracies = np.array(bins.get("accuracies", []), dtype=float)
    counts = np.array(bins.get("counts", []), dtype=float)

    n_bins = max(len(confidences), 1)
    width = 1.0 / n_bins
    centers = np.arange(n_bins) * width + width / 2
    filled = counts > 0
    sparse = filled & (counts < 5)

    fig, ax = _new_figure((6.5, 4.4))
    dense = filled & ~sparse
    if dense.any():
        ax.bar(
            centers[dense],
            accuracies[dense],
            width=width * 0.85,
            alpha=0.85,
            color="#4c78a8",
            label="Accuracy (n >= 5)",
        )
    if sparse.any():
        ax.bar(
            centers[sparse],
            accuracies[sparse],
            width=width * 0.85,
            alpha=0.35,
            color="#4c78a8",
            label="Accuracy (n < 5, noisy)",
        )
    ax.plot(
        centers[filled],
        confidences[filled],
        "o",
        color="#f58518",
        markersize=5,
        label="Mean confidence",
    )
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="Perfect")

    def _compact_count(raw: float) -> str:
        c = int(round(raw))
        if c >= 1_000_000:
            return f"{c / 1_000_000:.1f}M"
        if c >= 10_000:
            return f"{c / 1_000:.0f}k"
        if c >= 1_000:
            return f"{c / 1_000:.1f}k"
        return str(c)

    for center, count in zip(centers[filled], counts[filled], strict=True):
        ax.annotate(
            _compact_count(float(count)),
            xy=(center, -0.015),
            ha="center",
            va="top",
            fontsize=6,
            color="#666666",
            annotation_clip=False,
        )

    ax.tick_params(axis="x", pad=12)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    if counts.sum() > 0:
        fig.text(
            0.5,
            0.01,
            f"n={int(counts.sum())}  |  numbers below axis = sample count per bin",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#666666",
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.clear()
    return path


def save_ood_histogram(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    path: str | Path,
    title: str = "OOD Score Distribution",
    xlabel: str = "ID-likeness score",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    id_arr = np.asarray(id_scores, dtype=float).ravel()
    ood_arr = np.asarray(ood_scores, dtype=float).ravel()
    id_arr = id_arr[np.isfinite(id_arr)]
    ood_arr = ood_arr[np.isfinite(ood_arr)]

    fig, ax = _new_figure((6, 4))
    combined = (
        np.concatenate([id_arr, ood_arr])
        if (id_arr.size or ood_arr.size)
        else np.array([0.0, 1.0])
    )
    lo, hi = float(combined.min()), float(combined.max())
    if hi <= lo:
        lo -= 0.5
        hi += 0.5
    bins = np.linspace(lo, hi, 21).tolist()

    if id_arr.size:
        ax.hist(
            id_arr,
            bins=bins,
            weights=np.ones(len(id_arr)) / len(id_arr),
            alpha=0.6,
            label="ID",
        )
    if ood_arr.size:
        ax.hist(
            ood_arr,
            bins=bins,
            weights=np.ones(len(ood_arr)) / len(ood_arr),
            alpha=0.6,
            label="OOD",
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of samples")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.clear()
    return path


def save_corruption_plot(
    by_corruption: dict[str, dict[int, float]],
    path: str | Path,
    title: str = "Corruption Accuracy",
    ylabel: str = "Accuracy",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = _new_figure((8.0, 4.8))
    all_xs: set[int] = set()
    for name, severities in by_corruption.items():
        xs = sorted(int(s) for s in severities.keys())
        all_xs.update(xs)
        ys = [float(severities[s]) for s in xs]
        ax.plot(xs, ys, marker="o", label=name)
    if all_xs:
        ax.set_xticks(sorted(all_xs))
    ax.set_xlabel("Severity")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.08)
    ax.set_title(title)
    if by_corruption:
        ncols = min(4, max(1, len(by_corruption)))
        ax.legend(
            fontsize=7.5,
            ncol=ncols,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            framealpha=0.9,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    fig.clear()
    return path


def save_per_class_bar(
    per_class: dict[Any, float],
    path: str | Path,
    title: str = "Per-class metric",
    ylabel: str = "score",
    class_names: dict[int, str] | None = None,
    highlight_below: float | None = None,
) -> Path:
    """Horizontal bar chart for per-class metrics.

    Bars below `highlight_below` are drawn in a warning colour so the worst
    classes are impossible to miss.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not per_class:
        return path

    keys = sorted(per_class, key=lambda k: int(k))
    labels = [
        (class_names or {}).get(int(k), str(k)) if class_names else str(k) for k in keys
    ]
    values = [float(per_class[k]) for k in keys]
    colours = [
        "#c44e52"
        if (highlight_below is not None and v < highlight_below)
        else "#4c72b0"
        for v in values
    ]

    height = max(2.4, 0.32 * len(keys) + 1.2)
    fig, ax = _new_figure((7, height))
    positions = np.arange(len(values))
    ax.barh(positions, values, color=colours)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, 1.14)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(ylabel)
    ax.set_title(title)
    for position, value in zip(positions, values, strict=True):
        ax.text(
            min(value + 0.015, 1.02),
            float(position),
            f"{value:.3f}",
            va="center",
            fontsize=7.5,
        )
    if highlight_below is not None:
        ax.axvline(highlight_below, color="#c44e52", linestyle="--", linewidth=1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.clear()
    return path


def save_score_histogram(
    scores: np.ndarray,
    path: str | Path,
    title: str = "Prediction score distribution",
    xlabel: str = "score",
    threshold: float | None = None,
) -> Path:
    """Histogram of detector confidence scores, with an optional threshold line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores_arr = np.asarray(scores, dtype=float)
    scores_arr = scores_arr[np.isfinite(scores_arr)]
    fig, ax = _new_figure((6, 4))
    if scores_arr.size > 0:
        lo = float(scores_arr.min())
        hi = float(scores_arr.max())
        if threshold is not None and np.isfinite(threshold):
            lo = min(lo, float(threshold))
            hi = max(hi, float(threshold))
        pad = max(0.05, 0.05 * (hi - lo))
        x_lo, x_hi = lo - pad, hi + pad
        b_lo, b_hi = (lo, hi) if hi > lo else (x_lo, x_hi)
        bin_edges = np.linspace(b_lo, b_hi, 21).tolist()
        ax.hist(
            scores_arr, bins=bin_edges, color="#4c72b0", alpha=0.82, edgecolor="#fff"
        )
        ax.set_xlim(x_lo, x_hi)
    else:
        ax.hist(scores_arr, bins=20, color="#4c72b0", alpha=0.82)
    ax.margins(y=0.12)
    if threshold is not None:
        ax.axvline(threshold, color="#c44e52", linestyle="--", label="threshold")
        ax.legend(fontsize=8, loc="upper right", framealpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.clear()
    return path
