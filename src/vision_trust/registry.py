"""Component registry for vision-trust."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from typing import Any

from vision_trust.core.schema_version import SCHEMA_VERSION
from vision_trust.core.types import TaskType

PLUGIN_ENTRY_POINT_GROUPS: dict[str, str] = {
    "vision_trust.adapters": "adapter",
    "vision_trust.methods.attribution": "attribution",
    "vision_trust.methods.calibration": "calibration",
    "vision_trust.methods.ood": "ood",
    "vision_trust.methods.robustness": "robustness",
    "vision_trust.metrics": "metric",
    "vision_trust.datasets": "dataset",
}


@dataclass(frozen=True)
class RegisteredComponent:
    """A registered adapter or method component."""

    name: str
    kind: str
    task: TaskType
    builder: Callable[..., Any]
    source: str = "builtin"
    schema_version: int = SCHEMA_VERSION
    cost: str = "cheap"
    reference: str = ""
    experimental: bool = False
    description: str = ""


_COMPONENTS: dict[tuple[str, str, TaskType], RegisteredComponent] = {}


def register_component(
    kind: str,
    task: TaskType,
    builder: Callable[..., Any],
    name: str | None = None,
    source: str = "builtin",
    cost: str = "cheap",
    reference: str = "",
    experimental: bool = False,
    description: str = "",
    *,
    schema_version: int = SCHEMA_VERSION,
    on_conflict: str = "replace",
) -> RegisteredComponent:
    """Register a component for a task.

    `cost` is `cheap`, `moderate`, or `expensive`; `reference` cites the method
    definition; `experimental` marks APIs that may change.
    """
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible plugin schema_version {schema_version}; "
            f"expected {SCHEMA_VERSION}"
        )
    resolved_name = name or kind
    key = (kind, resolved_name, task)
    if key in _COMPONENTS and on_conflict == "error":
        raise ValueError(
            f"Component conflict for ({kind}, {resolved_name}, {task.value}) "
            f"from source {source!r}"
        )
    comp = RegisteredComponent(
        name=resolved_name,
        kind=kind,
        task=task,
        builder=builder,
        source=source,
        schema_version=schema_version,
        cost=str(cost),
        reference=reference,
        experimental=experimental,
        description=description,
    )
    _COMPONENTS[key] = comp
    return comp


def get_component(
    kind: str, task: TaskType, name: str | None = None
) -> RegisteredComponent:
    """Resolve a registered component and validate task support."""
    if name is not None:
        component = _COMPONENTS.get((kind, name, task))
        if component is None:
            raise KeyError(f"No {kind} component '{name}' registered for task {task}")
        return component

    matches = [c for c in _COMPONENTS.values() if c.kind == kind and c.task == task]
    if not matches:
        raise KeyError(f"No {kind} component registered for task {task}")
    if len(matches) > 1:
        names = ", ".join(sorted(c.name for c in matches))
        raise ValueError(
            f"Multiple {kind} components registered for task {task}: {names}. "
            "Specify name."
        )
    return matches[0]


def list_components(kind: str | None = None) -> list[RegisteredComponent]:
    """List registered components, optionally filtered by kind."""
    components = list(_COMPONENTS.values())
    if kind is not None:
        components = [c for c in components if c.kind == kind]
    return sorted(components, key=lambda c: (c.kind, c.name, c.task.value))


def describe_component(
    name: str,
    *,
    kind: str | None = None,
    task: TaskType | None = None,
) -> list[RegisteredComponent]:
    """Return matching registered components for human/CLI inspection."""
    matches = [
        c
        for c in _COMPONENTS.values()
        if c.name == name
        and (kind is None or c.kind == kind)
        and (task is None or c.task == task)
    ]
    if not matches:
        raise KeyError(f"Unknown component: {name!r}")
    return sorted(matches, key=lambda c: (c.kind, c.task.value))


def discover_plugins(
    groups: list[str] | None = None,
    *,
    on_conflict: str = "error",
) -> list[RegisteredComponent]:
    """Discover third-party components via `importlib.metadata.entry_points`.

    Each entry point may return either:
    - a `dict` with keys `builder` (required), optional `name`, `kind`, `task`
      (or `tasks`), `cost`, `reference`, `description`, `experimental`,
      `schema_version`, or
    - a callable (wrapped as a single-component spec using the group's kind), or
    - a `list`/`tuple` of plugin specs, or a registrar callable returning `None`
      after calling `register_component(...)` directly.
    """
    selected_groups = groups or list(PLUGIN_ENTRY_POINT_GROUPS)
    eps = importlib_metadata.entry_points()
    discovered: list[RegisteredComponent] = []

    for group_name in selected_groups:
        default_kind = PLUGIN_ENTRY_POINT_GROUPS.get(group_name, "plugin")
        group_eps = (
            eps.select(group=group_name)
            if hasattr(eps, "select")
            else eps.get(group_name, [])  # type: ignore[arg-type]
        )
        for ep in group_eps:
            loaded = ep.load()
            if callable(loaded) and not isinstance(loaded, type):
                try:
                    sig = inspect.signature(loaded)
                    has_required = any(
                        p.default is inspect.Parameter.empty
                        and p.kind
                        in (
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            inspect.Parameter.KEYWORD_ONLY,
                        )
                        for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    has_required = False
                spec_obj = loaded if has_required else loaded()
            else:
                spec_obj = loaded
            if spec_obj is None:
                continue
            specs = (
                list(spec_obj) if isinstance(spec_obj, (list, tuple)) else [spec_obj]
            )
            for item in specs:
                if isinstance(item, RegisteredComponent):
                    reg = register_component(
                        item.kind,
                        item.task,
                        item.builder,
                        name=item.name,
                        source=f"plugin:{ep.name}",
                        cost=item.cost,
                        reference=item.reference,
                        experimental=item.experimental,
                        description=item.description,
                        schema_version=item.schema_version,
                        on_conflict=on_conflict,
                    )
                    discovered.append(reg)
                    continue

                if isinstance(item, dict):
                    builder = item["builder"]
                    comp_name = str(item.get("name", ep.name))
                    comp_kind = str(item.get("kind", default_kind))
                    raw_tasks = item.get("tasks") or [
                        item.get("task", TaskType.CLASSIFICATION)
                    ]
                    schema_ver = int(item.get("schema_version", SCHEMA_VERSION))
                    for raw_t in raw_tasks:
                        t_enum = (
                            raw_t
                            if isinstance(raw_t, TaskType)
                            else TaskType(str(raw_t))
                        )
                        reg = register_component(
                            comp_kind,
                            t_enum,
                            builder,
                            name=comp_name,
                            source=f"plugin:{ep.name}",
                            cost=str(item.get("cost", "cheap")),
                            reference=str(item.get("reference", "")),
                            experimental=bool(item.get("experimental", False)),
                            description=str(item.get("description", "")),
                            schema_version=schema_ver,
                            on_conflict=on_conflict,
                        )
                        discovered.append(reg)
                    continue

                if callable(item):
                    comp_name = getattr(item, "name", None) or ep.name
                    reg = register_component(
                        default_kind,
                        TaskType.CLASSIFICATION,
                        item,
                        name=str(comp_name),
                        source=f"plugin:{ep.name}",
                        description=getattr(item, "__doc__", "") or "",
                        on_conflict=on_conflict,
                    )
                    discovered.append(reg)
    return discovered


def register_builtins() -> None:
    """Register all built-in components. Idempotent."""
    from vision_trust.builtins import register_builtins as _register

    _register()
