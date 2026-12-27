"""ViT / Transformer and model-agnostic attribution methods."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image

from vision_trust.core.types import DetectionInput
from vision_trust.data._image_io import open_sample_image
from vision_trust.metrics.detection import box_iou

if TYPE_CHECKING:
    import torch
    from torch import nn

    from vision_trust.methods.attribution import AttributionResult
    from vision_trust.methods.region_attribution import RegionAttributionResult


def _extract_logits(output: Any) -> torch.Tensor:
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits") and isinstance(output.logits, torch.Tensor):
        res: torch.Tensor = output.logits
        return res
    if isinstance(output, dict) and isinstance(output.get("logits"), torch.Tensor):
        res_d: torch.Tensor = output["logits"]
        return res_d
    if isinstance(output, (tuple, list)) and isinstance(output[0], torch.Tensor):
        res_t: torch.Tensor = output[0]
        return res_t
    raise TypeError(f"Unsupported model output type for attribution: {type(output)!r}")


def _normalize_batch_maps(heat: torch.Tensor) -> np.ndarray:
    arr = heat.detach().cpu().numpy().astype(np.float32)
    out = np.zeros_like(arr, dtype=np.float32)
    for i in range(arr.shape[0]):
        m = arr[i]
        lo, hi = float(m.min()), float(m.max())
        if hi > lo:
            out[i] = (m - lo) / (hi - lo)
    return out


def _infer_grid_tokens(
    tokens: torch.Tensor,
) -> tuple[torch.Tensor, int, int]:
    """Slice away leading CLS / register tokens if needed so `N = gh * gw`."""
    if tokens.ndim == 4:
        # [B, H, W, D]
        b, h, w, d = tokens.shape
        return tokens.reshape(b, h * w, d), int(h), int(w)
    if tokens.ndim != 3:
        raise ValueError(
            "Expected 3D [B, T, D] or 4D [B, H, W, D] tensor, "
            f"got {tuple(tokens.shape)}"
        )
    b, t, d = tokens.shape
    for drop in (0, 1, 2, 4, 5):
        rem = t - drop
        if rem <= 0:
            continue
        side = math.isqrt(rem)
        if side * side == rem:
            return tokens[:, drop:, :], side, side
    raise ValueError(
        f"Cannot reshape token sequence length T={t} into a square patch grid"
    )


def _auto_token_layer(model: nn.Module) -> str:
    """Pick a transformer block whose spatial tokens have non-zero CLS downstream grads.

    In CLS-token ViTs, only index 0 (`CLS`) of the *final* block feeds the head,
    so patch tokens `1..N` at the final block have zero gradient. Picking the
    penultimate attention/block layer (index -2 when `>= 2` blocks exist) ensures
    gradients flow richly into every spatial patch token.
    """
    from torch import nn

    ln_names: list[str] = []
    attn_parent_names: list[str] = []
    for name, mod in model.named_modules():
        if not name:
            continue
        if isinstance(mod, nn.LayerNorm):
            ln_names.append(name)
        elif isinstance(mod, nn.MultiheadAttention):
            parent = name.rsplit(".", 1)[0] if "." in name else name
            if parent not in attn_parent_names:
                attn_parent_names.append(parent)
        elif type(mod).__name__.lower().endswith("attention") and (
            name not in attn_parent_names
        ):
            attn_parent_names.append(name)
    if len(attn_parent_names) >= 2:
        return attn_parent_names[-2]
    if attn_parent_names:
        return attn_parent_names[-1]
    if len(ln_names) >= 2:
        return ln_names[-2]
    if ln_names:
        return ln_names[-1]
    raise ValueError(
        "Could not infer a transformer token layer; specify `target_layer` explicitly."
    )


class TokenGradCAMAttribution:
    """Gradient x Activation CAM over Vision Transformer / Swin token grids."""

    name = "token_grad_cam"

    def __init__(self, target_layer: str | None = None) -> None:
        self.target_layer = target_layer

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        import torch
        import torch.nn.functional as F

        from vision_trust.methods.attribution import AttributionResult

        was_training = model.training
        model.eval()
        try:
            layer_name = self.target_layer or _auto_token_layer(model)
            module = dict(model.named_modules()).get(layer_name)
            if module is None:
                raise ValueError(f"Unknown target_layer: {layer_name!r}")

            captured: dict[str, torch.Tensor] = {}

            def fwd_hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
                tensor = out[0] if isinstance(out, (tuple, list)) else out
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError("Target token layer output must be a Tensor")
                if tensor.requires_grad:
                    tensor.retain_grad()
                captured["act"] = tensor
                return out

            handle = module.register_forward_hook(fwd_hook)
            try:
                with torch.enable_grad():
                    grad_inputs = inputs.detach().clone().requires_grad_(True)
                    logits = _extract_logits(model(grad_inputs))
                    scores = logits.gather(1, targets.view(-1, 1)).squeeze(1)
                    model.zero_grad(set_to_none=True)
                    scores.sum().backward()  # type: ignore[no-untyped-call]
                act = captured.get("act")
                if act is None or act.grad is None:
                    raise RuntimeError(
                        f"No token activations/gradients captured on {layer_name!r}"
                    )
                grad = act.grad.detach()
                act_det = act.detach()
            finally:
                handle.remove()
        finally:
            if was_training:
                model.train()

        spatial_act, gh, gw = _infer_grid_tokens(act_det)
        spatial_grad, _, _ = _infer_grid_tokens(grad)
        raw_tokens = (spatial_act * spatial_grad).sum(dim=-1)
        cam_tokens = F.relu(raw_tokens)
        zero_mask = cam_tokens.amax(dim=-1, keepdim=True) <= 0
        cam_tokens = torch.where(zero_mask, raw_tokens.abs(), cam_tokens)
        cam_grid = cam_tokens.reshape(-1, 1, gh, gw)
        upsampled = F.interpolate(
            cam_grid,
            size=inputs.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        maps = _normalize_batch_maps(upsampled)
        return [
            AttributionResult(
                sample_id=sid,
                method=self.name,
                target_class=int(targets[i].item()),
                attribution=maps[i],
                metadata={"target_layer": layer_name, "grid": [gh, gw]},
            )
            for i, sid in enumerate(sample_ids)
        ]


class AttentionRolloutAttribution:
    """Abnar & Zuidema (2020) Attention Rollout for ViTs using MultiheadAttention."""

    name = "attention_rollout"

    def __init__(self, head_fusion: str = "mean", discard_ratio: float = 0.0) -> None:
        if head_fusion not in {"mean", "max", "min"}:
            raise ValueError("head_fusion must be one of 'mean', 'max', 'min'")
        ratio = float(discard_ratio)
        if not (0.0 <= ratio < 1.0):
            raise ValueError("discard_ratio must be in [0.0, 1.0)")
        self.head_fusion = head_fusion
        self.discard_ratio = ratio

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        import torch
        import torch.nn.functional as F
        from torch import nn

        from vision_trust.methods.attribution import AttributionResult

        was_training = model.training
        model.eval()
        attn_maps: list[torch.Tensor] = []
        qk_attn_maps: list[torch.Tensor] = []
        handles: list[Any] = []

        def mha_pre_hook(
            _m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> Any:
            new_kw = dict(kwargs)
            new_kw["need_weights"] = True
            new_kw["average_attn_weights"] = False
            return args, new_kw

        def mha_fwd_hook(_m: nn.Module, _inp: Any, out: Any) -> None:
            if (
                isinstance(out, tuple)
                and len(out) >= 2
                and isinstance(out[1], torch.Tensor)
            ):
                attn_maps.append(out[1].detach())

        for mod in model.modules():
            if isinstance(mod, nn.MultiheadAttention):
                handles.append(
                    mod.register_forward_pre_hook(mha_pre_hook, with_kwargs=True)
                )
                handles.append(mod.register_forward_hook(mha_fwd_hook))
            elif hasattr(mod, "last_attn"):

                def _custom_hook(m: nn.Module, _i: Any, _o: Any) -> None:
                    val = getattr(m, "last_attn", None)
                    if isinstance(val, torch.Tensor):
                        attn_maps.append(val.detach())

                handles.append(mod.register_forward_hook(_custom_hook))
            elif (
                hasattr(mod, "query")
                and hasattr(mod, "key")
                and hasattr(mod, "num_attention_heads")
                and hasattr(mod, "attention_head_size")
            ):
                qk_pair: dict[str, torch.Tensor] = {}

                def _make_q_hook(
                    store: dict[str, torch.Tensor],
                ) -> Any:
                    def _q_hook(_m: nn.Module, _i: Any, out: Any) -> None:
                        if isinstance(out, torch.Tensor):
                            store["q"] = out.detach()

                    return _q_hook

                def _make_k_hook(
                    store: dict[str, torch.Tensor],
                    n_heads: int,
                    head_dim: int,
                ) -> Any:
                    def _k_hook(_m: nn.Module, _i: Any, out: Any) -> None:
                        if isinstance(out, torch.Tensor) and "q" in store:
                            q = store.pop("q")
                            k = out.detach()
                            bsz, seq_l, _ = q.shape
                            q_h = q.view(bsz, seq_l, n_heads, head_dim).transpose(1, 2)
                            k_h = k.view(bsz, seq_l, n_heads, head_dim).transpose(1, 2)
                            scores = torch.matmul(
                                q_h, k_h.transpose(-1, -2)
                            ) / math.sqrt(max(head_dim, 1))
                            qk_attn_maps.append(torch.softmax(scores, dim=-1))

                    return _k_hook

                raw_heads: Any = mod.num_attention_heads
                raw_dim: Any = mod.attention_head_size
                n_heads = int(raw_heads)
                head_dim = int(raw_dim)
                q_mod = mod.query
                k_mod = mod.key
                if isinstance(q_mod, nn.Module) and isinstance(k_mod, nn.Module):
                    handles.append(q_mod.register_forward_hook(_make_q_hook(qk_pair)))
                    handles.append(
                        k_mod.register_forward_hook(
                            _make_k_hook(qk_pair, n_heads, head_dim)
                        )
                    )

        cfg: Any = getattr(model, "config", None)
        has_cfg_out = cfg is not None and hasattr(cfg, "output_attentions")
        prev_out_attn = getattr(cfg, "output_attentions", None) if has_cfg_out else None
        has_cfg_impl = cfg is not None and hasattr(cfg, "_attn_implementation")
        prev_attn_impl = (
            getattr(cfg, "_attn_implementation", None) if has_cfg_impl else None
        )
        if cfg is not None and has_cfg_impl and prev_attn_impl not in (None, "eager"):
            set_impl = getattr(model, "set_attn_implementation", None)
            if callable(set_impl):
                try:
                    set_impl("eager")
                except Exception:  # noqa: BLE001
                    cfg._attn_implementation = "eager"
            else:
                cfg._attn_implementation = "eager"
        if cfg is not None and has_cfg_out:
            cfg.output_attentions = True

        out: Any = None
        try:
            with torch.no_grad():
                try:
                    out = model(inputs, output_attentions=True)
                except TypeError:
                    out = model(inputs)
        finally:
            for h in handles:
                h.remove()
            if cfg is not None and has_cfg_out:
                cfg.output_attentions = prev_out_attn
            if (
                cfg is not None
                and has_cfg_impl
                and prev_attn_impl not in (None, "eager")
            ):
                set_impl = getattr(model, "set_attn_implementation", None)
                if callable(set_impl) and prev_attn_impl is not None:
                    try:
                        set_impl(prev_attn_impl)
                    except Exception:  # noqa: BLE001
                        cfg._attn_implementation = prev_attn_impl
                else:
                    cfg._attn_implementation = prev_attn_impl
            if was_training:
                model.train()

        if not attn_maps and out is not None:
            out_attns = (
                out.get("attentions")
                if isinstance(out, dict)
                else getattr(out, "attentions", None)
            )
            if isinstance(out_attns, (tuple, list)):
                attn_maps.extend(
                    a.detach() for a in out_attns if isinstance(a, torch.Tensor)
                )
        if not attn_maps and qk_attn_maps:
            attn_maps.extend(qk_attn_maps)

        if not attn_maps:
            raise RuntimeError(
                "AttentionRolloutAttribution captured zero attention matrices; "
                "model must expose nn.MultiheadAttention, `.last_attn`, or "
                "Hugging Face attention outputs."
            )

        batch_size = inputs.shape[0]
        seq_len = attn_maps[0].shape[-1]
        rollout = (
            torch.eye(seq_len, device=inputs.device)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
            .clone()
        )

        for attn in attn_maps:
            # attn shape: [B, H, T, T] or [B, T, T]
            if attn.ndim == 4:
                if self.head_fusion == "mean":
                    fused = attn.mean(dim=1)
                elif self.head_fusion == "max":
                    fused = attn.max(dim=1).values
                else:
                    fused = attn.min(dim=1).values
            elif attn.ndim == 3:
                fused = attn
            else:
                continue

            if self.discard_ratio > 0.0:
                flat = fused.reshape(batch_size, -1)
                k = int(flat.shape[1] * self.discard_ratio)
                if k > 0:
                    thresh = torch.kthvalue(flat, k, dim=1).values.view(
                        batch_size, 1, 1
                    )
                    fused = torch.where(fused < thresh, torch.zeros_like(fused), fused)

            eye = torch.eye(fused.shape[-1], device=fused.device).unsqueeze(0)
            a_aug = 0.5 * fused + 0.5 * eye
            a_aug = a_aug / torch.clamp(a_aug.sum(dim=-1, keepdim=True), min=1e-12)
            rollout = torch.bmm(a_aug, rollout)

        # Determine whether CLS token exists: if (T - 1) is square, read CLS row!
        drop: int | None = None
        for d_cand in (1, 0, 2, 4, 5):
            rem = seq_len - d_cand
            if rem > 0 and math.isqrt(rem) * math.isqrt(rem) == rem:
                drop = d_cand
                break
        if drop is None:
            raise ValueError(
                f"Cannot reshape attention sequence length T={seq_len} "
                "into a square patch grid"
            )
        side = math.isqrt(seq_len - drop)
        if drop >= 1:
            patch_scores = rollout[:, 0, drop:]
        else:
            patch_scores = rollout.mean(dim=1)
        grid = patch_scores.reshape(batch_size, 1, side, side)
        upsampled = F.interpolate(
            grid, size=inputs.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze(1)
        maps = _normalize_batch_maps(upsampled)
        return [
            AttributionResult(
                sample_id=sid,
                method=self.name,
                target_class=int(targets[i].item()),
                attribution=maps[i],
                metadata={"n_layers": len(attn_maps), "head_fusion": self.head_fusion},
            )
            for i, sid in enumerate(sample_ids)
        ]


class BatchedOcclusionAttribution:
    """Fast batched occlusion sensitivity map for CNNs, ViTs, and general modules."""

    name = "batched_occlusion"

    def __init__(
        self,
        patch_size: int = 8,
        stride: int = 4,
        baseline: float = 0.0,
        batch_size: int = 32,
    ) -> None:
        if patch_size <= 0 or stride <= 0:
            raise ValueError("patch_size and stride must be > 0")
        self.patch_size = patch_size
        self.stride = stride
        self.baseline = baseline
        self.batch_size = max(1, int(batch_size))

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        import torch

        from vision_trust.methods.attribution import AttributionResult

        was_training = model.training
        model.eval()
        _, _, height, width = inputs.shape
        ps = min(self.patch_size, height, width)
        st = max(1, min(self.stride, ps))

        windows: list[tuple[int, int, int, int]] = []
        ys = list(range(0, max(1, height - ps + 1), st))
        xs = list(range(0, max(1, width - ps + 1), st))
        if ys[-1] + ps < height:
            ys.append(height - ps)
        if xs[-1] + ps < width:
            xs.append(width - ps)
        for y in ys:
            for x in xs:
                windows.append((y, y + ps, x, x + ps))

        results: list[AttributionResult] = []
        try:
            with torch.no_grad():
                base_logits = _extract_logits(model(inputs))
                base_scores = base_logits.gather(1, targets.view(-1, 1)).squeeze(1)

                for i, sid in enumerate(sample_ids):
                    x_img = inputs[i : i + 1]
                    target_idx = int(targets[i].item())
                    base_val = float(base_scores[i].item())
                    heat = np.zeros((height, width), dtype=np.float32)
                    counts = np.zeros((height, width), dtype=np.float32)

                    for start in range(0, len(windows), self.batch_size):
                        chunk = windows[start : start + self.batch_size]
                        perturbed = x_img.repeat(len(chunk), 1, 1, 1)
                        for k, (y1, y2, x1, x2) in enumerate(chunk):
                            perturbed[k, :, y1:y2, x1:x2] = self.baseline
                        logits = _extract_logits(model(perturbed))
                        drops = base_val - logits[:, target_idx].detach().cpu().numpy()
                        for (y1, y2, x1, x2), drop in zip(chunk, drops, strict=True):
                            heat[y1:y2, x1:x2] += max(0.0, float(drop))
                            counts[y1:y2, x1:x2] += 1.0

                    heat /= np.maximum(counts, 1.0)
                    hi = float(np.max(heat))
                    if hi > 0:
                        heat = heat / hi
                    results.append(
                        AttributionResult(
                            sample_id=sid,
                            method=self.name,
                            target_class=target_idx,
                            attribution=heat,
                            metadata={"patch_size": ps, "stride": st},
                        )
                    )
        finally:
            if was_training:
                model.train()
        return results


class DRISEBoxAttribution:
    """Petsiuk et al. (CVPR 2021) randomized input sampling for any DetectorAdapter."""

    name = "d_rise"

    def __init__(
        self,
        *,
        n_masks: int = 120,
        grid_size: int = 7,
        p_keep: float = 0.4,
        seed: int = 42,
    ) -> None:
        self.n_masks = max(4, int(n_masks))
        self.grid_size = max(2, int(grid_size))
        self.p_keep = float(p_keep)
        self.seed = int(seed)

    def explain_adapter(
        self,
        adapter: Any,
        sample: DetectionInput,
        *,
        box_index: int = 0,
        target_box: np.ndarray,
        target_label: int,
    ) -> RegionAttributionResult:
        """Estimate box importance via black-box `adapter.predict` on masked copies."""
        from dataclasses import dataclass, field

        @dataclass
        class _FallbackRegionResult:
            sample_id: str
            method: str
            region_id: str
            attribution: np.ndarray
            metadata: dict[str, Any] = field(default_factory=dict)

        result_cls: Any
        try:
            from vision_trust.methods.region_attribution import RegionAttributionResult

            result_cls = RegionAttributionResult
        except ImportError:
            result_cls = _FallbackRegionResult

        pil_img = open_sample_image(sample).convert("RGB")
        width, height = pil_img.size
        img_arr = np.asarray(pil_img, dtype=np.float32)
        fill = img_arr.mean(axis=(0, 1), keepdims=True)
        rng = np.random.default_rng(self.seed)

        # Petsiuk et al. (RISE / D-RISE): upsample (grid_size + 1) grid and take
        # a random phase-shifted crop so fixed grid lines do not create artifacts.
        cell_h = max(1, math.ceil(height / self.grid_size))
        cell_w = max(1, math.ceil(width / self.grid_size))
        up_h = (self.grid_size + 1) * cell_h
        up_w = (self.grid_size + 1) * cell_w

        masked_inputs: list[DetectionInput] = []
        up_masks: list[np.ndarray] = []
        for idx in range(self.n_masks):
            low = (
                rng.random((self.grid_size + 1, self.grid_size + 1)) < self.p_keep
            ).astype(np.float32)
            up_pil = Image.fromarray((low * 255).astype(np.uint8)).resize(
                (up_w, up_h), resample=Image.Resampling.BILINEAR
            )
            oy = int(rng.integers(0, cell_h)) if cell_h > 1 else 0
            ox = int(rng.integers(0, cell_w)) if cell_w > 1 else 0
            cropped_pil = up_pil.crop((ox, oy, ox + width, oy + height))
            mask = (np.asarray(cropped_pil, dtype=np.float32) / 255.0)[..., None]
            comp = np.clip(mask * img_arr + (1.0 - mask) * fill, 0, 255).astype(
                np.uint8
            )
            masked_inputs.append(
                DetectionInput(
                    sample_id=f"{sample.sample_id}_drise_{idx}",
                    image=Image.fromarray(comp, mode="RGB"),
                )
            )
            up_masks.append(mask[..., 0])

        preds = adapter.predict(masked_inputs)
        box_xyxy = np.asarray(target_box, dtype=float)[:4]
        weights = np.zeros(len(up_masks), dtype=np.float32)
        for idx, pred in enumerate(preds):
            if len(pred.boxes) == 0:
                continue
            same_cls = np.asarray(pred.labels, dtype=int) == int(target_label)
            if not np.any(same_cls):
                continue
            cand_boxes = np.asarray(pred.boxes[same_cls], dtype=float)
            cand_scores = np.asarray(pred.scores[same_cls], dtype=float)
            ious = box_iou(box_xyxy, cand_boxes)
            weights[idx] = float(np.max(ious * np.clip(cand_scores, 0.0, 1.0)))

        mask_stack = np.stack(up_masks, axis=0)
        mean_w = float(np.mean(weights))
        if float(np.std(weights)) > 1e-8:
            # Variance-reduced control-variate covariance cancels background noise.
            w_centered = weights - mean_w
            m_mean = np.mean(mask_stack, axis=0, keepdims=True)
            cov = np.mean(w_centered[:, None, None] * (mask_stack - m_mean), axis=0)
            saliency = np.maximum(cov, 0.0).astype(np.float32)
        else:
            saliency = np.zeros((height, width), dtype=np.float32)
        lo, hi = float(np.min(saliency)), float(np.max(saliency))
        if hi > lo:
            saliency = (saliency - lo) / (hi - lo)

        return cast(
            "RegionAttributionResult",
            result_cls(
                sample_id=sample.sample_id,
                method=self.name,
                region_id=f"box:{box_index}",
                attribution=saliency.astype(np.float32),
                metadata={
                    "target_label": int(target_label),
                    "n_masks": self.n_masks,
                    "grid_size": self.grid_size,
                    "box": box_xyxy.tolist(),
                },
            ),
        )
