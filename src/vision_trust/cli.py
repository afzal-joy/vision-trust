"""Command Line Interface for vision-trust."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from vision_trust import __version__
from vision_trust.adapters.base import (
    ClassifierAdapter,
    DetectorAdapter,
    SegmentationAdapter,
)
from vision_trust.config import EvaluationConfig
from vision_trust.core.errors import ConfigError
from vision_trust.core.types import TaskType
from vision_trust.registry import (
    RegisteredComponent,
    describe_component,
    discover_plugins,
    get_component,
    list_components,
    register_builtins,
)
from vision_trust.reporting.gates import evaluate_gates, load_gate_policy


def _load_config(path: str) -> EvaluationConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Config must be a YAML mapping")
    return EvaluationConfig.model_validate(data)


def _load_report_dict(run: str) -> dict[str, Any]:
    from vision_trust.storage.migration import migrate_report

    run_dir = Path(run)
    report_path = run_dir / "report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"report.json not found in {run_dir}")
    loaded: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    return migrate_report(loaded)


def _build_adapter(
    adapter_comp: RegisteredComponent,
    model: Any,
    config: EvaluationConfig,
    transform: Any,
    device: str,
) -> Any:
    if isinstance(model, (ClassifierAdapter, DetectorAdapter, SegmentationAdapter)):
        return model
    builder = adapter_comp.builder
    if config.task == TaskType.CLASSIFICATION:
        try:
            return builder(
                model,
                transform=transform,
                class_names=config.model.class_names,
                device=device,
                embedding_hook=config.model.embedding_hook,
            )
        except TypeError:
            try:
                return builder(model, class_names=config.model.class_names)
            except TypeError:
                return builder(model)
    if config.task == TaskType.DETECTION:
        try:
            return builder(model, transform=transform, device=device)
        except TypeError:
            try:
                return builder(model, device=device)
            except TypeError:
                return builder(model)
    try:
        return builder(
            model,
            transform=transform,
            device=device,
            num_classes=config.model.num_classes,
        )
    except TypeError:
        try:
            return builder(model, device=device)
        except TypeError:
            return builder(model)


def _cmd_evaluate(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    if args.output_dir:
        config.runtime.output_dir = args.output_dir

    register_builtins()
    discover_plugins(on_conflict="replace")
    try:
        adapter_comp = get_component("adapter", config.task, config.model.adapter)
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if config.task.value == "detection":
        return _evaluate_detection(config, args, adapter_comp)
    if config.task.value == "segmentation":
        return _evaluate_segmentation(config, args, adapter_comp)

    from vision_trust.runner.base import resolve_device
    from vision_trust.runner.evaluator import TrustEvaluator
    from vision_trust.runner.model_loader import load_model_from_config

    evaluator = TrustEvaluator(config)
    try:
        model = load_model_from_config(config)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    transform = _default_transform(
        resize=config.dataset.resize or args.resize,
        normalize=config.dataset.normalize,
    )
    adapter = _build_adapter(
        adapter_comp,
        model,
        config,
        transform,
        resolve_device(config.runtime.device),
    )
    report = evaluator.evaluate(
        adapter=adapter,
        transform=transform,
        class_names=config.model.class_names,
        target_layer=args.target_layer or config.model.target_layer,
    )
    print(json.dumps(report.summary(), indent=2, default=str))
    print(f"Run: {Path(config.runtime.output_dir) / report.manifest.run_id}")
    return 0


def _evaluate_detection(
    config: EvaluationConfig,
    args: argparse.Namespace,
    adapter_comp: RegisteredComponent,
) -> int:
    from vision_trust.runner.base import resolve_device
    from vision_trust.runner.detection import DetectionEvaluator
    from vision_trust.runner.model_loader import load_model_from_config

    if not args.annotations or not args.images_dir:
        print(
            "detection requires --annotations and --images-dir",
            file=sys.stderr,
        )
        return 1
    try:
        model = load_model_from_config(config)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    transform = _default_transform(
        resize=config.dataset.resize or args.resize,
        normalize=config.dataset.normalize,
    )
    adapter = _build_adapter(
        adapter_comp,
        model,
        config,
        transform,
        resolve_device(config.runtime.device),
    )
    report = DetectionEvaluator(config).evaluate(
        adapter=adapter,
        annotations_path=args.annotations,
        images_dir=args.images_dir,
    )
    print(json.dumps(report.summary(), indent=2, default=str))
    print(f"Run: {Path(config.runtime.output_dir) / report.manifest.run_id}")
    return 0


def _evaluate_segmentation(
    config: EvaluationConfig,
    args: argparse.Namespace,
    adapter_comp: RegisteredComponent,
) -> int:
    from vision_trust.runner.base import resolve_device
    from vision_trust.runner.model_loader import load_model_from_config
    from vision_trust.runner.segmentation import SegmentationEvaluator

    if not args.images_dir or not args.masks_dir:
        print(
            "segmentation requires --images-dir and --masks-dir",
            file=sys.stderr,
        )
        return 1
    try:
        model = load_model_from_config(config)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    transform = _default_transform(
        resize=config.dataset.resize or args.resize,
        normalize=config.dataset.normalize,
    )
    adapter = _build_adapter(
        adapter_comp,
        model,
        config,
        transform,
        resolve_device(config.runtime.device),
    )
    report = SegmentationEvaluator(config).evaluate(
        adapter=adapter,
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
    )
    print(json.dumps(report.summary(), indent=2, default=str))
    print(f"Run: {Path(config.runtime.output_dir) / report.manifest.run_id}")
    return 0


def _default_transform(resize: int = 32, normalize: str | None = None) -> Any:
    try:
        from torchvision import transforms  # type: ignore[import-untyped]

        steps: list[Any] = [transforms.Resize((resize, resize)), transforms.ToTensor()]
        if normalize == "imagenet":
            steps.append(
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                )
            )
        elif normalize == "cifar10":
            steps.append(
                transforms.Normalize(
                    mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)
                )
            )
        return transforms.Compose(steps)
    except Exception:
        return None


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        report = _load_report_dict(args.run)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    run_dir = Path(args.run)
    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        from vision_trust.reporting.report import TrustReport
        from vision_trust.storage.run_store import RunManifest

        manifest = RunManifest(**report["manifest"])
        tr = TrustReport(
            manifest=manifest,
            sections=report.get("sections", {}),
            summary_data=report.get("summary", {}),
        )
        tr.save_html(html_path, base_dir=run_dir)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if not args.html and not args.json:
        print(json.dumps(report, indent=2, default=str))
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    from vision_trust.storage.baseline import resolve_baseline_path

    try:
        report = _load_report_dict(args.run)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    policy = load_gate_policy(args.policy)
    baseline = None
    baseline_dir: Path | None = None
    if args.baseline:
        from vision_trust.reporting.compare import load_baseline

        try:
            baseline_dir = resolve_baseline_path(args.baseline, store_path=args.store)
            baseline = load_baseline(baseline_dir)
        except (FileNotFoundError, KeyError) as exc:
            print(str(exc), file=sys.stderr)
            return 1

    drift_data: dict[str, Any] | None = None
    if getattr(args, "drift", None):
        drift_path = Path(args.drift)
        if not drift_path.exists():
            print(f"drift file not found: {drift_path}", file=sys.stderr)
            return 1
        drift_data = json.loads(drift_path.read_text(encoding="utf-8"))

    outcome = evaluate_gates(
        report,
        policy,
        baseline=baseline,
        drift=drift_data,
        baseline_dir=baseline_dir,
        current_dir=Path(args.run),
    )
    print(json.dumps(outcome.to_dict(), indent=2, default=str))
    return 0 if outcome.passed else 2


def _cmd_compare(args: argparse.Namespace) -> int:
    from vision_trust.reporting.compare import compare_runs, save_comparison
    from vision_trust.storage.baseline import resolve_baseline_path

    try:
        base_path = resolve_baseline_path(args.baseline_run, store_path=args.store)
        comparison = compare_runs(base_path, args.current_run)
    except (FileNotFoundError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    json_out = Path(args.json) if args.json else None
    html_out = Path(args.html) if args.html else None
    md_out = Path(args.markdown) if getattr(args, "markdown", None) else None
    drift_data: dict[str, Any] | None = None
    if md_out is not None and getattr(args, "drift", None):
        dpath = Path(args.drift)
        if dpath.exists():
            drift_data = json.loads(dpath.read_text(encoding="utf-8"))
    if json_out or html_out or md_out:
        written = save_comparison(
            comparison,
            json_path=json_out,
            html_path=html_out,
            markdown_path=md_out,
            drift=drift_data,
        )
        for path in written:
            print(str(path))
    if not json_out and not html_out and not md_out:
        print(comparison.to_text())
    return 0


def _cmd_components(args: argparse.Namespace) -> int:
    from vision_trust.core.cost import within_budget

    register_builtins()
    if getattr(args, "include_plugins", False):
        discover_plugins(on_conflict="replace")

    if args.action == "describe":
        if not args.name:
            print("components describe requires a component name", file=sys.stderr)
            return 1
        try:
            matches = describe_component(args.name, kind=args.kind)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        payload = [
            {
                "name": c.name,
                "kind": c.kind,
                "task": c.task.value,
                "source": c.source,
                "schema_version": c.schema_version,
                "cost": c.cost,
                "reference": c.reference,
                "description": c.description,
                "experimental": c.experimental,
            }
            for c in matches
        ]
        print(
            json.dumps(
                payload[0] if len(payload) == 1 else payload, indent=2, default=str
            )
        )
        return 0

    components = list_components(args.kind)
    if args.budget:
        components = [c for c in components if within_budget(c.cost, args.budget)]
    payload = [
        {
            "name": c.name,
            "kind": c.kind,
            "task": c.task.value,
            "source": c.source,
            "schema_version": c.schema_version,
            "cost": c.cost,
            "reference": c.reference,
            "experimental": c.experimental,
        }
        for c in components
    ]
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = _template_config(args.template)
    path = out / "trust.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(str(path))
    return 0


def _template_config(template: str) -> dict[str, Any]:
    config = EvaluationConfig()
    payload: dict[str, Any] = config.model_dump(mode="json")

    if template == "classification":
        payload["suite"] = {
            "attribution": ["saliency", "integrated_gradients", "grad_cam"],
            "calibration": ["ece", "temperature_scaling"],
            "ood": ["msp", "energy"],
            "robustness": ["gaussian_noise", "brightness"],
            "abstention": True,
            "abstention_threshold": 0.5,
        }
    elif template == "detection":
        payload["task"] = "detection"
        payload["model"] = {
            "adapter": "torch_detector",
            "builder": None,
            "checkpoint": None,
            "class_names": None,
            "num_classes": None,
            "target_layer": None,
            "embedding_hook": None,
        }
        payload["dataset"] = {
            "kind": "coco",
            "root": "path/to/images",
            "batch_size": 4,
        }
        payload["suite"] = {
            "attribution": [],
            "calibration": [],
            "ood": [],
            "robustness": ["gaussian_noise", "brightness"],
            "abstention": False,
            "abstention_threshold": 0.5,
        }
    elif template == "segmentation":
        payload["task"] = "segmentation"
        payload["model"] = {
            "adapter": "torch_segmentation",
            "builder": None,
            "checkpoint": None,
            "class_names": None,
            "num_classes": 21,
            "target_layer": None,
            "embedding_hook": None,
        }
        payload["dataset"] = {
            "kind": "masks",
            "root": "path/to/images",
            "batch_size": 4,
        }
        payload["suite"] = {
            "attribution": [],
            "calibration": [],
            "ood": [],
            "robustness": ["gaussian_noise", "brightness"],
            "abstention": False,
            "abstention_threshold": 0.5,
        }
    return payload


def _cmd_baseline(args: argparse.Namespace) -> int:
    from vision_trust.storage.baseline import (
        get_baseline,
        list_baselines,
        set_baseline,
    )

    if args.action == "set":
        if not args.run_dir:
            print("baseline set requires a run directory", file=sys.stderr)
            return 1
        try:
            entry = set_baseline(args.run_dir, name=args.name, store_path=args.store)
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps(entry, indent=2, default=str))
        return 0

    if args.all:
        print(json.dumps(list_baselines(store_path=args.store), indent=2, default=str))
        return 0
    try:
        entry = get_baseline(args.name, store_path=args.store)
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(entry, indent=2, default=str))
    return 0


def _cmd_drift(args: argparse.Namespace) -> int:
    from vision_trust.metrics.drift import compute_run_drift
    from vision_trust.storage.baseline import resolve_baseline_path

    try:
        base_dir = resolve_baseline_path(args.baseline, store_path=args.store)
        report = compute_run_drift(
            base_dir,
            args.run,
            slice_key=args.slice_key,
            output_path=args.out,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not args.out:
        print(report.to_json())
    else:
        print(str(args.out))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from vision_trust.doctor import format_doctor_text, run_doctor

    info = run_doctor()
    if args.json:
        print(json.dumps(info, indent=2, default=str))
    else:
        print(format_doctor_text(info))
    return 0


def _cmd_protocol(args: argparse.Namespace) -> int:
    try:
        report = _load_report_dict(args.run)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    protocol = report.get("protocol")
    if protocol is None:
        print("report has no protocol block", file=sys.stderr)
        return 1
    print(json.dumps(protocol, indent=2, default=str))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vision-trust")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Run a trust evaluation")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--output-dir")
    p_eval.add_argument("--target-layer")
    p_eval.add_argument("--annotations", help="COCO annotations JSON (detection)")
    p_eval.add_argument("--images-dir", help="Image directory (detection/segmentation)")
    p_eval.add_argument("--masks-dir", help="Mask directory (segmentation)")
    p_eval.add_argument(
        "--resize", type=int, default=32, help="Square resize for default transform"
    )
    p_eval.set_defaults(func=_cmd_evaluate)

    p_report = sub.add_parser("report", help="Render a saved report")
    p_report.add_argument("--run", required=True)
    p_report.add_argument("--html")
    p_report.add_argument("--json")
    p_report.set_defaults(func=_cmd_report)

    p_gate = sub.add_parser("gate", help="Evaluate CI gates against a run")
    p_gate.add_argument("--run", required=True)
    p_gate.add_argument("--policy", required=True)
    p_gate.add_argument(
        "--baseline",
        help="Baseline run directory or registered baseline name",
    )
    p_gate.add_argument("--drift", help="Optional drift.json path for drift gates")
    p_gate.add_argument("--store", help="Optional baseline registry JSON path")
    p_gate.set_defaults(func=_cmd_gate)

    p_compare = sub.add_parser("compare", help="Compare two runs")
    p_compare.add_argument("baseline_run")
    p_compare.add_argument("current_run")
    p_compare.add_argument("--json")
    p_compare.add_argument("--html")
    p_compare.add_argument("--markdown")
    p_compare.add_argument("--drift", help="Optional drift.json to include in Markdown")
    p_compare.add_argument("--store", help="Optional baseline registry JSON path")
    p_compare.set_defaults(func=_cmd_compare)

    p_base = sub.add_parser("baseline", help="Manage local baseline pointers")
    p_base.add_argument("action", choices=["set", "show"])
    p_base.add_argument("run_dir", nargs="?", help="Run directory (for baseline set)")
    p_base.add_argument("--name", default="default", help="Baseline alias")
    p_base.add_argument("--all", action="store_true", help="Show all stored baselines")
    p_base.add_argument("--store", help="Optional baseline registry JSON path")
    p_base.set_defaults(func=_cmd_baseline)

    p_drift = sub.add_parser("drift", help="Compute distribution drift between runs")
    p_drift.add_argument("--baseline", required=True, help="Baseline path or alias")
    p_drift.add_argument("--run", required=True, help="Current run directory")
    p_drift.add_argument(
        "--slice-key", help="Optional metadata key for per-slice drift"
    )
    p_drift.add_argument("--out", help="Optional output drift.json path")
    p_drift.add_argument("--store", help="Optional baseline registry JSON path")
    p_drift.set_defaults(func=_cmd_drift)

    p_doctor = sub.add_parser(
        "doctor", help="Diagnose Python, torch, CUDA, RAM, extras, and plugins"
    )
    p_doctor.add_argument("--json", action="store_true")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_comp = sub.add_parser("components", help="List or describe registered components")
    p_comp.add_argument("action", choices=["list", "describe"])
    p_comp.add_argument("name", nargs="?", help="Component name (for describe)")
    p_comp.add_argument("--kind")
    p_comp.add_argument(
        "--include-plugins",
        action="store_true",
        help="Also discover installed entry-point plugins",
    )
    p_comp.add_argument(
        "--budget",
        choices=["cheap", "moderate", "expensive"],
        help="Only show components within this cost budget",
    )
    p_comp.set_defaults(func=_cmd_components)

    p_init = sub.add_parser("init", help="Write a starter config")
    p_init.add_argument("--out", default=".")
    p_init.add_argument(
        "--template",
        default="classification",
        choices=["classification", "detection", "segmentation"],
    )
    p_init.set_defaults(func=_cmd_init)

    p_protocol = sub.add_parser("protocol", help="Show a run's evaluation protocol")
    p_protocol.add_argument("--run", required=True)
    p_protocol.set_defaults(func=_cmd_protocol)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
