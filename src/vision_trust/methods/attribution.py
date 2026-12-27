"""Attribution methods for classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass
class AttributionResult:
    sample_id: str
    method: str
    target_class: int
    attribution: np.ndarray  # [H, W]
    metadata: dict[str, Any]


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits") and isinstance(output.logits, torch.Tensor):
        res: torch.Tensor = output.logits
        return res
    if isinstance(output, dict):
        for key in ("logits", "out"):
            val = output.get(key)
            if isinstance(val, torch.Tensor):
                return val
    if (
        isinstance(output, (tuple, list))
        and output
        and isinstance(output[0], torch.Tensor)
    ):
        return output[0]
    raise TypeError("Model output must be a torch.Tensor")


class SaliencyAttribution:
    """Input-gradient saliency."""

    name = "saliency"

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        was_training = model.training
        model.eval()
        try:
            with torch.enable_grad():
                grad_inputs = inputs.clone().detach().requires_grad_(True)
                outputs = _extract_logits(model(grad_inputs))
                scores = outputs.gather(1, targets.view(-1, 1)).squeeze(1)
                model.zero_grad(set_to_none=True)
                if not scores.requires_grad:
                    grads = np.zeros(
                        (len(sample_ids), inputs.shape[-2], inputs.shape[-1]),
                        dtype=np.float32,
                    )
                    meta: dict[str, Any] = {
                        "warning": (
                            "model output does not depend on input (zero gradient)"
                        )
                    }
                else:
                    scores.sum().backward()  # type: ignore[no-untyped-call]
                    if grad_inputs.grad is None:
                        raise RuntimeError("Saliency gradient is missing")
                    grads = (
                        grad_inputs.grad.detach().abs().max(dim=1).values.cpu().numpy()
                    )
                    meta = {}
        finally:
            if was_training:
                model.train()
        results = []
        for i, sid in enumerate(sample_ids):
            results.append(
                AttributionResult(
                    sample_id=sid,
                    method=self.name,
                    target_class=int(targets[i].item()),
                    attribution=grads[i],
                    metadata=dict(meta),
                )
            )
        return results


class IntegratedGradientsAttribution:
    """Integrated Gradients attribution."""

    name = "integrated_gradients"

    def __init__(self, steps: int = 32, baseline: float = 0.0) -> None:
        if steps <= 0:
            raise ValueError("steps must be > 0")
        self.steps = steps
        self.baseline = baseline

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        was_training = model.training
        model.eval()
        baseline = torch.full_like(inputs, self.baseline)
        total_grad = torch.zeros_like(inputs)
        zero_grad_warning = False
        try:
            with torch.enable_grad():
                for step in range(1, self.steps + 1):
                    alpha = step / self.steps
                    scaled = baseline + alpha * (inputs - baseline)
                    scaled = scaled.clone().detach().requires_grad_(True)
                    outputs = _extract_logits(model(scaled))
                    scores = outputs.gather(1, targets.view(-1, 1)).squeeze(1)
                    model.zero_grad(set_to_none=True)
                    if not scores.requires_grad:
                        zero_grad_warning = True
                        break
                    scores.sum().backward()  # type: ignore[no-untyped-call]
                    if scaled.grad is None:
                        raise RuntimeError("Integrated Gradients gradient is missing")
                    total_grad += scaled.grad.detach()
        finally:
            if was_training:
                model.train()
        avg_grad = total_grad / self.steps
        ig = ((inputs - baseline) * avg_grad).abs().max(dim=1).values.cpu().numpy()
        results = []
        for i, sid in enumerate(sample_ids):
            meta: dict[str, Any] = {"steps": self.steps, "baseline": self.baseline}
            if zero_grad_warning:
                meta["warning"] = (
                    "model output does not depend on input (zero gradient)"
                )
            results.append(
                AttributionResult(
                    sample_id=sid,
                    method=self.name,
                    target_class=int(targets[i].item()),
                    attribution=ig[i],
                    metadata=meta,
                )
            )
        return results


class GradCAMAttribution:
    """Grad-CAM attribution for convolutional models."""

    name = "grad_cam"

    def __init__(self, target_layer: str) -> None:
        self.target_layer = target_layer

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        was_training = model.training
        model.eval()
        modules = dict(model.named_modules())
        if self.target_layer not in modules:
            if was_training:
                model.train()
            raise ValueError(
                f"Target layer not found for Grad-CAM: {self.target_layer}"
            )
        layer = modules[self.target_layer]

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def forward_hook(_module: nn.Module, _inp: Any, output: Any) -> None:
            if not isinstance(output, torch.Tensor):
                raise TypeError("Grad-CAM target layer output must be a torch.Tensor")
            activations.append(output)
            if output.requires_grad:
                output.register_hook(lambda grad: gradients.append(grad))  # type: ignore[no-untyped-call]

        handle = layer.register_forward_hook(forward_hook)
        non_diff = False
        try:
            with torch.enable_grad():
                grad_inputs = inputs.clone().detach().requires_grad_(True)
                outputs = _extract_logits(model(grad_inputs))
                scores = outputs.gather(1, targets.view(-1, 1)).squeeze(1)
                model.zero_grad(set_to_none=True)
                if not scores.requires_grad:
                    non_diff = True
                else:
                    scores.sum().backward()  # type: ignore[no-untyped-call]
        finally:
            handle.remove()
            if was_training:
                model.train()

        if non_diff:
            shape_hw = (
                tuple(activations[0].shape[-2:])
                if activations and activations[0].ndim >= 2
                else (inputs.shape[-2], inputs.shape[-1])
            )
            return [
                AttributionResult(
                    sample_id=sid,
                    method=self.name,
                    target_class=int(targets[i].item()),
                    attribution=np.zeros(shape_hw, dtype=np.float32),
                    metadata={
                        "target_layer": self.target_layer,
                        "warning": (
                            "model output does not depend on input (zero gradient)"
                        ),
                    },
                )
                for i, sid in enumerate(sample_ids)
            ]

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")
        acts = activations[0].detach()  # [B, C, H, W]
        grads = gradients[0].detach()  # [B, C, H, W]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1)
        cam = torch.relu(cam)
        # normalize per sample
        cam_np = cam.cpu().numpy()
        results: list[AttributionResult] = []
        for i, sid in enumerate(sample_ids):
            c = cam_np[i]
            denom = c.max() - c.min()
            if denom > 0:
                c = (c - c.min()) / denom
            else:
                c = np.zeros_like(c)
            results.append(
                AttributionResult(
                    sample_id=sid,
                    method=self.name,
                    target_class=int(targets[i].item()),
                    attribution=c.astype(np.float32),
                    metadata={"target_layer": self.target_layer},
                )
            )
        return results


class GuidedBackpropAttribution:
    """Guided backpropagation.

    Reference: Springenberg et al., "Striving for Simplicity: The All
    Convolutional Net" (2015). ReLU backward passes only keep positive gradients
    flowing into positive activations.
    """

    name = "guided_backprop"
    cost = "cheap"

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        was_training = model.training
        model.eval()
        saved_inplace: list[tuple[nn.ReLU, bool]] = []
        for module in model.modules():
            if isinstance(module, nn.ReLU) and module.inplace:
                saved_inplace.append((module, True))
                module.inplace = False
        handles = _register_guided_relu(model)
        non_diff = False
        try:
            with torch.enable_grad():
                grad_inputs = inputs.clone().detach().requires_grad_(True)
                outputs = _extract_logits(model(grad_inputs))
                scores = outputs.gather(1, targets.view(-1, 1)).squeeze(1)
                model.zero_grad(set_to_none=True)
                if not scores.requires_grad:
                    non_diff = True
                else:
                    scores.sum().backward()  # type: ignore[no-untyped-call]
        finally:
            for handle in handles:
                handle.remove()
            for relu_module, was_inplace in saved_inplace:
                relu_module.inplace = was_inplace
            if was_training:
                model.train()

        if non_diff:
            grads = np.zeros(
                (len(sample_ids), inputs.shape[-2], inputs.shape[-1]), dtype=np.float32
            )
            meta: dict[str, Any] = {
                "warning": "model output does not depend on input (zero gradient)"
            }
        else:
            if grad_inputs.grad is None:
                raise RuntimeError("Guided backprop gradient is missing")
            grads = grad_inputs.grad.detach().abs().max(dim=1).values.cpu().numpy()
            meta = {}
        return [
            AttributionResult(
                sample_id=sid,
                method=self.name,
                target_class=int(targets[i].item()),
                attribution=grads[i],
                metadata=dict(meta),
            )
            for i, sid in enumerate(sample_ids)
        ]


def _register_guided_relu(model: nn.Module) -> list[Any]:
    handles: list[Any] = []
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            handles.append(module.register_full_backward_hook(_guided_relu_hook))
    return handles


def _guided_relu_hook(
    _module: nn.Module,
    grad_input: tuple[torch.Tensor, ...] | torch.Tensor,
    grad_output: tuple[torch.Tensor, ...] | torch.Tensor,
) -> tuple[torch.Tensor, ...] | torch.Tensor:
    if isinstance(grad_input, torch.Tensor):
        return torch.clamp(grad_input, min=0)
    return tuple(
        torch.clamp(value, min=0) if isinstance(value, torch.Tensor) else value
        for value in grad_input
    )


class OcclusionAttribution:
    """Occlusion sensitivity.

    Reference: Zeiler & Fergus, "Visualizing and Understanding Convolutional
    Networks" (2014). Slides a grey patch over the image and measures the drop in
    the target class probability.
    """

    name = "occlusion"
    cost = "expensive"

    def __init__(self, patch_size: int = 8, stride: int = 4, fill: float = 0.0) -> None:
        if patch_size <= 0 or stride <= 0:
            raise ValueError("patch_size and stride must be > 0")
        self.patch_size = patch_size
        self.stride = stride
        self.fill = fill

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                baseline = torch.softmax(_extract_logits(model(inputs)), dim=1)
                base_scores = baseline.gather(1, targets.view(-1, 1)).squeeze(1)

            _, _, height, width = inputs.shape
            ps_h = min(self.patch_size, height)
            ps_w = min(self.patch_size, width)
            ys = list(range(0, max(1, height - ps_h + 1), self.stride))
            xs = list(range(0, max(1, width - ps_w + 1), self.stride))
            if ys[-1] + ps_h < height:
                ys.append(height - ps_h)
            if xs[-1] + ps_w < width:
                xs.append(width - ps_w)
            heatmaps = np.zeros((len(inputs), height, width), dtype=np.float32)
            counts = np.zeros((height, width), dtype=np.float32)

            with torch.no_grad():
                for top in ys:
                    for left in xs:
                        occluded = inputs.clone()
                        occluded[:, :, top : top + ps_h, left : left + ps_w] = self.fill
                        probs = torch.softmax(_extract_logits(model(occluded)), dim=1)
                        scores = probs.gather(1, targets.view(-1, 1)).squeeze(1)
                        drop = (base_scores - scores).clamp(min=0)
                        heatmaps[:, top : top + ps_h, left : left + ps_w] += (
                            drop.cpu().numpy()[:, None, None]
                        )
                        counts[top : top + ps_h, left : left + ps_w] += 1.0
            heatmaps /= np.maximum(counts, 1.0)[None, :, :]
        finally:
            if was_training:
                model.train()

        results: list[AttributionResult] = []
        for i, sid in enumerate(sample_ids):
            heat = heatmaps[i]
            peak = float(heat.max())
            if peak > 0:
                heat = heat / peak
            results.append(
                AttributionResult(
                    sample_id=sid,
                    method=self.name,
                    target_class=int(targets[i].item()),
                    attribution=heat.astype(np.float32),
                    metadata={
                        "patch_size": self.patch_size,
                        "stride": self.stride,
                    },
                )
            )
        return results


class ScoreCAMAttribution:
    """Score-CAM.

    Reference: Wang et al., "Score-CAM: Score-Weighted Visual Explanations for
    Convolutional Neural Networks" (2020). Each activation channel is used as a
    mask; the resulting target score is the channel's weight. No gradients.
    """

    name = "score_cam"
    cost = "expensive"

    def __init__(self, target_layer: str, max_channels: int = 32) -> None:
        if max_channels <= 0:
            raise ValueError("max_channels must be > 0")
        self.target_layer = target_layer
        self.max_channels = max_channels

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        was_training = model.training
        model.eval()
        modules = dict(model.named_modules())
        if self.target_layer not in modules:
            if was_training:
                model.train()
            raise ValueError(
                f"Target layer not found for Score-CAM: {self.target_layer}"
            )
        captured: list[torch.Tensor] = []

        def hook(_m: nn.Module, _i: Any, output: Any) -> None:
            if isinstance(output, torch.Tensor):
                captured.append(output.detach())

        handle = modules[self.target_layer].register_forward_hook(hook)
        try:
            try:
                with torch.no_grad():
                    model(inputs)
            finally:
                handle.remove()
            if not captured:
                raise RuntimeError("Score-CAM hook did not capture activations")

            acts = captured[0]  # [B, C, h, w]
            batch, channels, _, _ = acts.shape
            channels = min(channels, self.max_channels)

            # Per-channel min-max normalisation to [0, 1]. Dividing by the max alone
            # leaves negative activations untouched, and a channel whose activations
            # are mostly negative can then produce a negative weighted sum — which
            # `clamp(min=0)` below would silently collapse into an all-zero map.
            masks = acts[:, :channels]
            minima = masks.amin(dim=(2, 3), keepdim=True)
            maxima = masks.amax(dim=(2, 3), keepdim=True)
            masks = (masks - minima) / (maxima - minima + 1e-8)
            masks = torch.nn.functional.interpolate(
                masks,
                size=inputs.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            results: list[AttributionResult] = []
            for i in range(batch):
                weights = []
                for channel in range(channels):
                    masked = inputs[i : i + 1] * masks[i, channel : channel + 1]
                    with torch.no_grad():
                        probability = torch.softmax(
                            _extract_logits(model(masked)), dim=1
                        )
                    weights.append(float(probability[0, int(targets[i].item())].item()))
                weight_tensor = torch.tensor(
                    weights, device=masks.device, dtype=masks.dtype
                ).view(-1, 1, 1)
                cam = (weight_tensor * masks[i]).sum(dim=0).clamp(min=0)
                cam_np = cam.cpu().numpy()
                peak = float(cam_np.max())
                if peak > 0:
                    cam_np = cam_np / peak
                results.append(
                    AttributionResult(
                        sample_id=sample_ids[i],
                        method=self.name,
                        target_class=int(targets[i].item()),
                        attribution=cam_np.astype(np.float32),
                        metadata={"target_layer": self.target_layer},
                    )
                )
            return results
        finally:
            if was_training:
                model.train()


class GradCAMPlusPlusAttribution:
    """Grad-CAM++.

    Reference: Chattopadhyay et al., "Grad-CAM++: Improved Visual Explanations
    for Deep Convolutional Networks" (2018). Pixel-wise weights improve
    localisation of multiple instances of the same class.
    """

    name = "grad_cam_pp"
    cost = "moderate"

    def __init__(self, target_layer: str) -> None:
        self.target_layer = target_layer

    def explain(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_ids: list[str],
    ) -> list[AttributionResult]:
        was_training = model.training
        model.eval()
        modules = dict(model.named_modules())
        if self.target_layer not in modules:
            if was_training:
                model.train()
            raise ValueError(
                f"Target layer not found for Grad-CAM++: {self.target_layer}"
            )

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def forward_hook(_m: nn.Module, _i: Any, output: Any) -> None:
            if not isinstance(output, torch.Tensor):
                raise TypeError("Grad-CAM++ layer output must be a torch.Tensor")
            activations.append(output)
            if output.requires_grad:
                output.register_hook(lambda grad: gradients.append(grad))  # type: ignore[no-untyped-call]

        handle = modules[self.target_layer].register_forward_hook(forward_hook)
        non_diff = False
        try:
            with torch.enable_grad():
                grad_inputs = inputs.clone().detach().requires_grad_(True)
                outputs = _extract_logits(model(grad_inputs))
                scores = outputs.gather(1, targets.view(-1, 1)).squeeze(1)
                model.zero_grad(set_to_none=True)
                if not scores.requires_grad:
                    non_diff = True
                else:
                    scores.sum().backward()  # type: ignore[no-untyped-call]
        finally:
            handle.remove()
            if was_training:
                model.train()

        if non_diff:
            shape_hw = (
                tuple(activations[0].shape[-2:])
                if activations and activations[0].ndim >= 2
                else (inputs.shape[-2], inputs.shape[-1])
            )
            return [
                AttributionResult(
                    sample_id=sid,
                    method=self.name,
                    target_class=int(targets[i].item()),
                    attribution=np.zeros(shape_hw, dtype=np.float32),
                    metadata={
                        "target_layer": self.target_layer,
                        "warning": (
                            "model output does not depend on input (zero gradient)"
                        ),
                    },
                )
                for i, sid in enumerate(sample_ids)
            ]

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM++ hooks captured nothing")
        acts = activations[0].detach()
        grads = gradients[0].detach()

        # Chattopadhyay et al. (2018) Eq. (19):
        # alpha_ij^k = (dY/dA_ij)^2 / (2*(dY/dA_ij)^2 + sum_{a,b}(A_ab) * (dY/dA_ij)^3)
        grads2 = grads.pow(2)
        grads3 = grads.pow(3)
        denom = 2.0 * grads2 + acts.sum(dim=(2, 3), keepdim=True) * grads3
        denom = torch.where(denom.abs() < 1e-8, torch.ones_like(denom), denom)
        alpha = grads2 / denom
        weights = (alpha * torch.relu(grads)).sum(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1))
        cam_np = cam.cpu().numpy()

        results: list[AttributionResult] = []
        for i, sid in enumerate(sample_ids):
            c = cam_np[i]
            span = float(c.max() - c.min())
            c = (c - c.min()) / span if span > 0 else np.zeros_like(c)
            results.append(
                AttributionResult(
                    sample_id=sid,
                    method=self.name,
                    target_class=int(targets[i].item()),
                    attribution=c.astype(np.float32),
                    metadata={"target_layer": self.target_layer},
                )
            )
        return results
