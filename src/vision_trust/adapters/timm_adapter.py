"""Adapter for timm classification models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vision_trust.adapters.torch_classifier import TorchClassifierAdapter


class TimmClassifierAdapter(TorchClassifierAdapter):
    """Wrap a `timm` model name or instantiated `timm` nn.Module.

    Imports `timm` lazily so base and torch-only installs stay clean.
    """

    name = "timm_classifier"

    def __init__(
        self,
        model_or_name: Any,
        *,
        pretrained: bool = False,
        num_classes: int | None = None,
        transform: Callable[[Any], Any] | None = None,
        class_names: list[str] | None = None,
        device: str = "cpu",
        embedding_hook: str | None = None,
    ) -> None:
        import importlib

        try:
            timm_mod: Any = importlib.import_module("timm")
        except ImportError as exc:
            raise ImportError(
                "TimmClassifierAdapter requires the 'timm' extra. "
                "Install with: pip install 'vision-trust[timm]'"
            ) from exc

        if isinstance(model_or_name, str):
            kwargs: dict[str, Any] = {"pretrained": pretrained}
            if num_classes is not None:
                kwargs["num_classes"] = num_classes
            model: Any = timm_mod.create_model(model_or_name, **kwargs)
        else:
            model = model_or_name

        if transform is None and hasattr(timm_mod, "data"):
            try:
                cfg = timm_mod.data.resolve_model_data_config(model)
                transform = timm_mod.data.create_transform(**cfg, is_training=False)
            except Exception:
                transform = None

        pretrained_cfg = getattr(model, "pretrained_cfg", None)
        if class_names is None and isinstance(pretrained_cfg, dict):
            labels = pretrained_cfg.get("label_names")
            if isinstance(labels, (list, tuple)) and labels:
                class_names = [str(x) for x in labels]

        super().__init__(
            model=model,
            transform=transform,
            class_names=class_names,
            device=device,
            embedding_hook=embedding_hook,
        )
