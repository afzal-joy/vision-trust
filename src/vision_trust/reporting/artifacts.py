"""Artifact saving helpers for attribution and predictions."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from vision_trust.methods.attribution import AttributionResult


def save_attribution_artifacts(
    results: list[AttributionResult],
    images: list[Image.Image],
    out_dir: str | Path,
    *,
    save_arrays: bool = True,
) -> list[dict[str, Any]]:
    """Save attribution overlays and optionally raw arrays. Returns metadata records."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for res, image in zip(results, images, strict=False):
        base = f"{_safe_name(res.sample_id)}_{res.method}"
        overlay_path = out / f"{base}.png"
        json_path = out / f"{base}.json"
        overlay = overlay_heatmap(image, res.attribution)
        overlay.save(overlay_path)
        meta: dict[str, Any] = {
            "sample_id": res.sample_id,
            "method": res.method,
            "target_class": res.target_class,
            "overlay": str(overlay_path),
            **res.metadata,
        }
        if save_arrays:
            npz_path = out / f"{base}.npz"
            np.savez_compressed(npz_path, attribution=res.attribution)
            meta["array"] = str(npz_path)
        json_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        records.append(meta)
    return records


def overlay_heatmap(
    image: Image.Image,
    attribution: np.ndarray,
    alpha: float = 0.55,
    gamma: float = 0.6,
) -> Image.Image:
    """Overlay an attribution heatmap on an RGB image.

    A plain linear red wash at low alpha is hard to see against real photographs
    — the user could barely make out the earlier version. This applies a gamma
    boost to mid-range values (so weak-but-real attribution still shows) and uses
    a black-red-orange-yellow ramp, which reads clearly on both light and dark
    backgrounds. Areas with zero attribution stay untouched so the underlying
    photograph is still legible.
    """
    img = image.convert("RGB")
    att = np.asarray(attribution, dtype=np.float32)
    att_min = float(att.min())
    att_max = float(att.max())
    denom = att_max - att_min
    att = (att - att_min) / denom if denom > 0 else np.zeros_like(att)
    att = np.clip(att, 0.0, 1.0) ** gamma

    att_image = Image.fromarray((att * 255).astype(np.uint8), mode="L")
    att_image = att_image.resize(img.size, resample=Image.Resampling.BILINEAR)
    att = np.asarray(att_image).astype(np.float32) / 255.0

    # black -> red -> orange -> yellow ramp
    ramp_r = np.clip(att * 3.0, 0.0, 1.0)
    ramp_g = np.clip(att * 3.0 - 1.5, 0.0, 1.0)
    ramp_b = np.zeros_like(att)
    heat = np.stack([ramp_r, ramp_g, ramp_b], axis=-1)

    arr = np.asarray(img).astype(np.float32) / 255.0
    # Weight the blend by the attribution itself: zero stays untouched.
    weight = (att * alpha)[..., None]
    blended = np.clip(arr * (1.0 - weight) + heat * weight, 0.0, 1.0)
    return Image.fromarray((blended * 255).astype(np.uint8), mode="RGB")


def _erode(mask: np.ndarray) -> np.ndarray:
    """4-neighbour erosion of a binary mask, used to draw its outline."""
    padded = np.pad(mask, 1, mode="constant")
    core = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    eroded: np.ndarray = core.astype(np.uint8)
    return eroded


def _safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in value)


def save_detection_overlay(
    image: Image.Image,
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    path: str | Path,
    class_names: dict[int, str] | None = None,
    gt_boxes: np.ndarray | None = None,
    gt_labels: np.ndarray | None = None,
    iou_matched: np.ndarray | None = None,
    pred_masks: np.ndarray | None = None,
    gt_masks: np.ndarray | None = None,
    mask_alpha: float = 0.42,
) -> Path:
    """Draw predicted boxes/masks on the image, with ground truth as dashed outlines.

    Predicted boxes are solid; ground truth is dashed. Boxes flagged in
    `iou_matched` as false (unmatched predictions) are drawn in red so missed or
    spurious detections are visually obvious. When `pred_masks` / `gt_masks`
    are provided, semi-transparent instance masks and outlines are rendered.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas = image.convert("RGB").copy()
    canvas = canvas.resize((max(canvas.width, 160), max(canvas.height, 160)))
    sx = canvas.width / image.width
    sy = canvas.height / image.height

    if (pred_masks is not None and len(pred_masks)) or (
        gt_masks is not None and len(gt_masks)
    ):
        arr = np.asarray(canvas, dtype=np.float32)
        if gt_masks is not None and len(gt_masks):
            for m in gt_masks:
                gm = np.asarray(m, dtype=bool)
                if gm.shape != (canvas.height, canvas.width):
                    gm = (
                        np.asarray(
                            Image.fromarray(gm.astype(np.uint8) * 255).resize(
                                canvas.size, resample=Image.Resampling.NEAREST
                            )
                        )
                        > 127
                    )
                if np.any(gm):
                    padded = np.pad(gm, 1, mode="constant", constant_values=False)
                    interior = (
                        padded[:-2, 1:-1]
                        & padded[2:, 1:-1]
                        & padded[1:-1, :-2]
                        & padded[1:-1, 2:]
                    )
                    edge = np.logical_and(gm, ~interior)
                    arr[edge] = (0.0, 180.0, 255.0)
        if pred_masks is not None and len(pred_masks):
            for idx, m in enumerate(pred_masks):
                pm = np.asarray(m, dtype=bool)
                if pm.shape != (canvas.height, canvas.width):
                    pm = (
                        np.asarray(
                            Image.fromarray(pm.astype(np.uint8) * 255).resize(
                                canvas.size, resample=Image.Resampling.NEAREST
                            )
                        )
                        > 127
                    )
                if np.any(pm):
                    col = _SEGMENT_PALETTE[(idx % (len(_SEGMENT_PALETTE) - 1)) + 1]
                    arr[pm] = (1.0 - mask_alpha) * arr[pm] + mask_alpha * np.asarray(
                        col, dtype=np.float32
                    )
        canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    draw = ImageDraw.Draw(canvas)

    if gt_boxes is not None and len(gt_boxes):
        for box in gt_boxes:
            x1, y1, x2, y2 = _scaled(box, sx, sy)
            # Dashed cyan-blue outline for ground-truth boxes.
            for bx in range(int(x1), int(x2), 8):
                end_x = min(bx + 4, x2)
                draw.line([(bx, y1), (end_x, y1)], fill=(0, 180, 255), width=2)
                draw.line([(bx, y2), (end_x, y2)], fill=(0, 180, 255), width=2)
            for by in range(int(y1), int(y2), 8):
                end_y = min(by + 4, y2)
                draw.line([(x1, by), (x1, end_y)], fill=(0, 180, 255), width=2)
                draw.line([(x2, by), (x2, end_y)], fill=(0, 180, 255), width=2)

    placed_pills: list[tuple[float, float, float, float]] = []

    def _overlaps(
        a: tuple[float, float, float, float],
        b: tuple[float, float, float, float],
    ) -> bool:
        return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]

    for index, (box, label, score) in enumerate(
        zip(boxes, labels, scores, strict=False)
    ):
        matched = True if iou_matched is None else bool(iou_matched[index])
        colour = (60, 190, 60) if matched else (220, 60, 60)
        xyxy = _scaled(box, sx, sy)
        draw.rectangle(xyxy, outline=colour, width=2)
        name = (class_names or {}).get(int(label), str(int(label)))
        caption = f"{name} {score:.2f}"
        tx = max(0.0, xyxy[0] + 2)
        ty = max(0.0, xyxy[1] - 12)
        tb = draw.textbbox((tx, ty), caption)
        pill = (tb[0] - 2, tb[1] - 1, tb[2] + 2, tb[3] + 1)
        pill_h = max(1.0, pill[3] - pill[1])
        step = pill_h + 2
        max_ty = max(0.0, canvas.height - pill_h)
        base_ty = ty
        direction = 1
        for _ in range(6):
            if not any(_overlaps(pill, existing) for existing in placed_pills):
                break
            next_ty = ty + direction * step
            if direction > 0 and next_ty > max_ty:
                direction = -1
                next_ty = max(0.0, base_ty - step)
            else:
                next_ty = min(max(0.0, next_ty), max_ty)
            if next_ty == ty:
                break
            ty = next_ty
            tb = draw.textbbox((tx, ty), caption)
            pill = (tb[0] - 2, tb[1] - 1, tb[2] + 2, tb[3] + 1)
        placed_pills.append(pill)
        draw.rectangle(pill, fill=(15, 23, 42))
        draw.text((tx, ty), caption, fill=colour)

    canvas.save(path)
    return path


def _scaled(box: np.ndarray, sx: float, sy: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return (x1 * sx, y1 * sy, x2 * sx, y2 * sy)


_SEGMENT_PALETTE = [
    (0, 0, 0),
    (40, 180, 99),
    (245, 130, 48),
    (0, 130, 200),
    (255, 225, 25),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
    (170, 110, 40),
    (255, 250, 200),
    (128, 0, 0),
    (170, 255, 195),
    (128, 128, 0),
    (255, 215, 180),
    (0, 0, 128),
    (128, 128, 128),
    (255, 255, 255),
]


def colourise_mask(mask: np.ndarray, ignore_index: int = 255) -> np.ndarray:
    """Map class indices to distinct RGB colours."""
    mask = np.asarray(mask)
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id in np.unique(mask):
        if int(class_id) == ignore_index:
            rgb[mask == class_id] = (128, 128, 128)
        else:
            rgb[mask == class_id] = _SEGMENT_PALETTE[
                int(class_id) % len(_SEGMENT_PALETTE)
            ]
    return rgb


def save_segmentation_overlay(
    image: Image.Image,
    prediction: np.ndarray,
    path: str | Path,
    target: np.ndarray | None = None,
    ignore_index: int = 255,
    alpha: float = 0.55,
) -> Path:
    """Blend the colourised predicted mask over the image.

    When a target is given, misclassified pixels are drawn in red so errors are
    visible without comparing two images side by side.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = image.convert("RGB").resize((max(image.width, 128), max(image.height, 128)))
    prediction = np.asarray(prediction)
    pred_rgb = colourise_mask(prediction, ignore_index)
    if pred_rgb.shape[:2] != (base.height, base.width):
        pred_rgb = np.asarray(
            Image.fromarray(pred_rgb).resize(
                base.size, resample=Image.Resampling.NEAREST
            )
        )

    blended = (1 - alpha) * np.asarray(base).astype(
        np.float32
    ) + alpha * pred_rgb.astype(np.float32)

    if target is not None:
        target = np.asarray(target)
        if target.shape == prediction.shape:
            errors = (prediction != target) & (target != ignore_index)
            errors = (
                np.asarray(
                    Image.fromarray((errors * 255).astype(np.uint8)).resize(
                        base.size, resample=Image.Resampling.NEAREST
                    )
                )
                > 127
            )
            blended[errors] = (220, 40, 40)

    Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB").save(path)
    return path


def save_detection_predictions(
    predictions: list[Any],
    path: str | Path,
) -> Path:
    """Write detection predictions as JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(
                json.dumps(
                    {
                        "sample_id": prediction.sample_id,
                        "boxes": np.asarray(prediction.boxes).tolist(),
                        "scores": np.asarray(prediction.scores).tolist(),
                        "labels": np.asarray(prediction.labels).tolist(),
                    },
                    default=str,
                )
                + "\n"
            )
    return path


def save_segmentation_predictions(
    predictions: list[Any],
    path: str | Path,
) -> Path:
    """Write one PNG per predicted mask."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    for prediction in predictions:
        name = f"{_safe_name(prediction.sample_id)}.png"
        mask = np.asarray(prediction.semantic_mask).astype(np.uint8)
        Image.fromarray(mask, mode="L").save(path / name)
        index.append({"sample_id": prediction.sample_id, "mask": name})
    (path / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return path


def save_region_attribution_artifacts(
    results: list[Any],
    images: list[Image.Image],
    out_dir: str | Path,
    *,
    region_boxes: Sequence[np.ndarray | None] | None = None,
    region_masks: Sequence[np.ndarray | None] | None = None,
    save_arrays: bool = True,
) -> list[dict[str, Any]]:
    """Save box/mask attribution overlays together with optional raw arrays.

    `region_boxes` optionally supplies, per result, an `xyxy` box (for detection)
    that is drawn on the overlay so you can see *which* detection a heatmap
    explains. Passing None draws no box.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for index, (res, image) in enumerate(zip(results, images, strict=False)):
        base = f"{_safe_name(res.sample_id)}_{res.method}_{_safe_name(res.region_id)}"
        overlay_path = out / f"{base}.png"
        json_path = out / f"{base}.json"

        canvas = overlay_heatmap(image, res.attribution)
        draw = ImageDraw.Draw(canvas)
        if region_boxes is not None and index < len(region_boxes):
            box = region_boxes[index]
            if box is not None and len(box) >= 4:
                draw.rectangle(
                    (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    outline=(40, 220, 40),
                    width=2,
                )
        if region_masks is not None and index < len(region_masks):
            # Outline the region being explained so a reader can see whether the
            # heat is on it. Without this, "is the heat in the right place?" is
            # unanswerable from the overlay alone.
            mask = region_masks[index]
            if mask is not None:
                m_ = np.asarray(mask)
                if m_.ndim == 3:
                    m_ = m_[0]
                binary = (m_ > 0).astype(np.uint8)
                edge = binary - _erode(binary)
                ys, xs = np.nonzero(edge)
                if len(xs):
                    step = max(1, len(xs) // 4000)
                    for y, x in zip(ys[::step], xs[::step], strict=False):
                        draw.point((int(x), int(y)), fill=(0, 255, 255))
        canvas.save(overlay_path)
        meta: dict[str, Any] = {
            "sample_id": res.sample_id,
            "method": res.method,
            "region_id": res.region_id,
            "overlay": str(overlay_path),
            **res.metadata,
        }
        if save_arrays:
            npz_path = out / f"{base}.npz"
            np.savez_compressed(npz_path, attribution=res.attribution)
            meta["array"] = str(npz_path)
        json_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        records.append(meta)
    return records


def save_classification_failure_card(
    image: Image.Image,
    path: str | Path,
    *,
    true_label: str,
    pred_label: str,
    confidence: float,
    sample_id: str,
    attribution_overlay: Image.Image | None = None,
) -> Path:
    """Save a readable failure card for a misclassified sample."""
    del sample_id  # Preserved in signature/call sites for consistent artifact naming.
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rgb = image.convert("RGB")
    min_side = max(1, min(rgb.width, rgb.height))
    if min_side < 192:
        scale = 192.0 / min_side
        resample = (
            Image.Resampling.NEAREST if min_side <= 64 else Image.Resampling.BILINEAR
        )
        new_size = (
            max(1, int(round(rgb.width * scale))),
            max(1, int(round(rgb.height * scale))),
        )
        rgb = rgb.resize(new_size, resample=resample)

    banner_h = 28
    divider = 4
    if attribution_overlay is not None:
        overlay_rgb = attribution_overlay.convert("RGB")
        ov_min = max(1, min(overlay_rgb.width, overlay_rgb.height))
        ov_resample = (
            Image.Resampling.NEAREST if ov_min <= 64 else Image.Resampling.BILINEAR
        )
        overlay_resized = overlay_rgb.resize(rgb.size, resample=ov_resample)
        total_w = rgb.width * 2 + divider
        canvas = Image.new("RGB", (total_w, rgb.height + banner_h), (31, 41, 55))
        canvas.paste(rgb, (0, banner_h))
        canvas.paste(overlay_resized, (rgb.width + divider, banner_h))
    else:
        canvas = Image.new("RGB", (rgb.width, rgb.height + banner_h), (31, 41, 55))
        canvas.paste(rgb, (0, banner_h))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, banner_h), fill=(31, 41, 55))
    caption = f"True: {true_label} | Pred: {pred_label} ({confidence:.1%})"
    draw.text((8, 8), caption, fill=(249, 250, 251))
    canvas.save(out_path)
    return out_path
