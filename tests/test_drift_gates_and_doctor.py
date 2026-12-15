"""Tests for drift engine, paired gates, doctor, baseline store, and GitHub Action."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from vision_trust.cli import main as cli_main
from vision_trust.core.types import ClassificationInput
from vision_trust.metrics.drift import (
    compute_confidence_drift,
    compute_embedding_drift,
    compute_prediction_drift,
    compute_run_drift,
    compute_slice_drift,
)
from vision_trust.reporting.compare import compare_runs, comparison_to_markdown
from vision_trust.reporting.gates import evaluate_gates
from vision_trust.storage.baseline import (
    get_baseline,
    list_baselines,
    resolve_baseline_path,
)


def _write_synthetic_run(
    run_dir: Path,
    *,
    run_id: str,
    records: list[dict[str, Any]],
    dataset_fp: str = "ds-v1",
    model_fp: str = "model-v1",
    accuracy_override: float | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = run_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)
    lines = [json.dumps(r) for r in records]
    (pred_dir / "classification_predictions.jsonl").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    n = len(records)
    correct = sum(1 for r in records if int(r["pred_label"]) == int(r["target"]))
    acc = (
        accuracy_override
        if accuracy_override is not None
        else float(correct / max(1, n))
    )

    brier_vals, nll_vals = [], []
    for r in records:
        p = np.asarray(r["probs"], dtype=float)
        oh = np.zeros_like(p)
        oh[int(r["target"])] = 1.0
        brier_vals.append(float(np.sum((p - oh) ** 2)))
        nll_vals.append(float(-np.log(max(float(p[int(r["target"])]), 1e-12))))

    brier = float(np.mean(brier_vals)) if brier_vals else 0.0
    nll = float(np.mean(nll_vals)) if nll_vals else 0.0
    avg_conf = (
        float(np.mean([float(r["confidence"]) for r in records])) if records else 0.0
    )
    ece = abs(avg_conf - acc)

    payload = {
        "manifest": {
            "schema_version": 1,
            "run_id": run_id,
            "created_at": "2026-12-13T00:00:00Z",
            "task": "classification",
            "model_name": "TinyClf",
            "adapter": "callable_classifier",
            "model_fingerprint": model_fp,
            "framework": "numpy",
            "device": "cpu",
            "dataset_name": "synthetic",
            "split": "test",
            "dataset_fingerprint": dataset_fp,
            "size": n,
            "config_hash": "cfg-1",
            "seed": 42,
        },
        "protocol": {
            "id_dataset": {"root": "data", "size": n, "fingerprint": dataset_fp}
        },
        "summary": {
            "accuracy": acc,
            "ece": ece,
            "n_samples": n,
        },
        "sections": {
            "calibration": {
                "ece": ece,
                "mce": ece,
                "brier": brier,
                "nll": nll,
                "accuracy": acc,
                "avg_confidence": avg_conf,
                "reliability_bins": {
                    "counts": [n],
                    "confidences": [avg_conf],
                    "accuracies": [acc],
                },
            }
        },
    }
    (run_dir / "report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return run_dir


def test_drift_math_parity_and_validation() -> None:
    # Identical confidence distributions -> exact ~0
    c_same = [0.2, 0.5, 0.5, 0.8, 0.9]
    res_same = compute_confidence_drift(c_same, list(reversed(c_same)))
    assert res_same["ks_statistic"] == pytest.approx(0.0, abs=1e-12)
    assert res_same["wasserstein_1"] == pytest.approx(0.0, abs=1e-12)
    assert res_same["psi"] == pytest.approx(0.0, abs=1e-9)

    # Disjoint shifted point masses -> KS = 1.0, W1 = |0.7 - 0.2| = 0.5
    res_shift = compute_confidence_drift([0.2, 0.2, 0.2], [0.7, 0.7, 0.7, 0.7])
    assert res_shift["ks_statistic"] == pytest.approx(1.0, abs=1e-12)
    assert res_shift["wasserstein_1"] == pytest.approx(0.5, abs=1e-12)
    assert res_shift["psi"] > 1.0

    # Prediction drift: identical vs disjoint vs partial shift
    p_same = compute_prediction_drift([0, 1, 1, 2], [2, 1, 0, 1])
    assert p_same["tv_distance"] == pytest.approx(0.0, abs=1e-12)
    assert p_same["js_divergence"] == pytest.approx(0.0, abs=1e-12)
    assert p_same["psi"] == pytest.approx(0.0, abs=1e-9)

    p_disjoint = compute_prediction_drift([0, 0, 0], [1, 1, 1])
    assert p_disjoint["tv_distance"] == pytest.approx(1.0, abs=1e-12)
    assert p_disjoint["js_divergence"] == pytest.approx(1.0, abs=1e-12)

    p_half = compute_prediction_drift(
        [0, 0, 1, 1], [0, 1, 1, 1]
    )  # p=[.5,.5], q=[.25,.75]
    assert p_half["tv_distance"] == pytest.approx(0.25, abs=1e-12)

    # Embedding drift: identical -> 0.0; exact analytical diagonal Gaussian Frechet
    rng = np.random.default_rng(7)
    e1 = rng.normal(loc=0.0, scale=1.0, size=(40, 4))
    e_id = compute_embedding_drift(e1, e1.copy())
    assert e_id["frechet_distance"] == pytest.approx(0.0, abs=1e-9)
    assert e_id["mmd"] == pytest.approx(0.0, abs=1e-9)

    e2 = rng.normal(loc=2.5, scale=1.5, size=(40, 4))
    e_shift = compute_embedding_drift(e1, e2)
    mu1, mu2 = e1.mean(axis=0), e2.mean(axis=0)
    c1, c2 = np.cov(e1, rowvar=False, ddof=1), np.cov(e2, rowvar=False, ddof=1)
    vals1, vecs1 = np.linalg.eigh(c1)
    root1 = (vecs1 * np.sqrt(np.maximum(vals1, 0.0))) @ vecs1.T
    valsm, vecsm = np.linalg.eigh(root1 @ c2 @ root1)
    ref_frechet = float(
        np.sum((mu1 - mu2) ** 2)
        + np.trace(c1 + c2 - 2.0 * (vecsm * np.sqrt(np.maximum(valsm, 0.0))) @ vecsm.T)
    )
    assert e_shift["frechet_distance"] == pytest.approx(ref_frechet, abs=1e-9)
    assert e_shift["mmd"] > 0.1

    # Single-sample embedding edge case
    single = compute_embedding_drift([[1.0, 2.0]], [[4.0, 6.0]])
    assert single["frechet_distance"] == pytest.approx(25.0, abs=1e-9)

    # Slice drift
    s_ref = [
        {"confidence": 0.9, "pred_label": 0, "metadata": {"site": "day"}},
        {"confidence": 0.85, "pred_label": 0, "metadata": {"site": "day"}},
        {"confidence": 0.6, "pred_label": 1, "metadata": {"site": "night"}},
    ]
    s_cur = [
        {"confidence": 0.9, "pred_label": 0, "metadata": {"site": "day"}},
        {"confidence": 0.2, "pred_label": 1, "metadata": {"site": "night"}},
    ]
    s_res = compute_slice_drift(s_ref, s_cur, slice_key="site")
    assert s_res["day"]["confidence_drift"]["ks_statistic"] == pytest.approx(0.5)
    assert s_res["night"]["confidence_drift"]["ks_statistic"] == pytest.approx(1.0)

    # Fail-loud ValueError guards
    with pytest.raises(ValueError, match="non-empty"):
        compute_confidence_drift([], [0.5])
    with pytest.raises(ValueError, match="finite"):
        compute_confidence_drift([0.5, np.nan], [0.5])
    with pytest.raises(ValueError, match="non-negative"):
        compute_prediction_drift([-1, 0], [0, 1])
    with pytest.raises(ValueError, match="dimensions"):
        compute_embedding_drift(np.ones((4, 3)), np.ones((4, 5)))
    with pytest.raises(ValueError, match="gamma"):
        compute_embedding_drift(np.ones((4, 3)), np.ones((4, 3)), gamma=-1.0)


def test_torch_free_drift_and_doctor() -> None:
    code = """
import sys
sys.modules["torch"] = None
from vision_trust.metrics.drift import (
    compute_confidence_drift,
    compute_prediction_drift,
    compute_embedding_drift,
)
from vision_trust.doctor import format_doctor_text, run_doctor
from vision_trust.runner.base import resolve_device
from vision_trust.runner.model_loader import load_model_from_config

_ = load_model_from_config
assert resolve_device("auto") == "cpu"

c = compute_confidence_drift([0.2, 0.8], [0.2, 0.8])
p = compute_prediction_drift([0, 1], [0, 1])
e = compute_embedding_drift([[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
assert c["ks_statistic"] == 0.0
assert p["tv_distance"] == 0.0
assert e["mmd"] == 0.0
doc = run_doctor()
assert doc["torch"]["installed"] is False
assert "cpu_count" in doc and doc["cpu_count"] >= 1
assert "PyTorch:" in format_doctor_text(doc)
print("TORCH_FREE_DRIFT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "TORCH_FREE_DRIFT_OK" in proc.stdout


def test_torch_free_cli_evaluate_callable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds_root = tmp_path / "imgs"
    for cls_idx, cls_name in enumerate(("cat", "dog")):
        cls_dir = ds_root / cls_name
        cls_dir.mkdir(parents=True)
        for i in range(4):
            color = (200, 30, 30) if cls_idx == 0 else (30, 30, 200)
            Image.new("RGB", (16, 16), color).save(cls_dir / f"{i}.png")

    builder_mod = tmp_path / "pure_py_builder.py"
    builder_mod.write_text(
        "def build_clf(num_classes=2):\n    return lambda _img: [2.0, 0.5]\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "torch_free_eval.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "task": "classification",
                "model": {
                    "adapter": "callable_classifier",
                    "builder": "pure_py_builder:build_clf",
                    "class_names": ["cat", "dog"],
                },
                "dataset": {
                    "kind": "image_folder",
                    "root": str(ds_root),
                    "batch_size": 2,
                },
                "suite": {
                    "calibration": ["ece"],
                    "robustness": ["gaussian_noise"],
                },
                "calibration": {"fit_split": 0.5, "n_bins": 4},
                "runtime": {
                    "seed": 7,
                    "device": "auto",
                    "output_dir": str(tmp_path / "runs"),
                    "save_artifacts": "summary",
                    "save_predictions": True,
                    "bootstrap_resamples": 10,
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "torchvision", None)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        from vision_trust.runner.base import resolve_device

        assert resolve_device("auto") == "cpu"
        assert cli_main(["evaluate", "--config", str(cfg_path)]) == 0
        out_lines = capsys.readouterr().out.strip().splitlines()
        run_line = next(line for line in out_lines if line.startswith("Run: "))
        run_dir = Path(run_line.removeprefix("Run: ").strip())
        assert (run_dir / "report.json").exists()
    finally:
        sys.modules.pop("pure_py_builder", None)


def test_baseline_store_drift_cli_and_drift_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_records = [
        {
            "sample_id": f"s{i}",
            "probs": [0.9, 0.1] if i < 15 else [0.1, 0.9],
            "pred_label": 0 if i < 15 else 1,
            "confidence": 0.9,
            "target": 0 if i < 15 else 1,
            "embedding": [1.0, 0.0, 0.0] if i < 15 else [0.0, 1.0, 0.0],
            "metadata": {"site": "north" if i % 2 == 0 else "south"},
        }
        for i in range(20)
    ]
    shifted_records = [
        {
            "sample_id": f"s{i}",
            "probs": [0.45, 0.55],
            "pred_label": 1,
            "confidence": 0.55,
            "target": 0 if i < 15 else 1,
            "embedding": [0.0, 0.0, 3.0],
            "metadata": {"site": "north" if i % 2 == 0 else "south"},
        }
        for i in range(20)
    ]

    base_run = _write_synthetic_run(
        tmp_path / "runs" / "base", run_id="base-1", records=base_records
    )
    same_run = _write_synthetic_run(
        tmp_path / "runs" / "same", run_id="same-1", records=base_records
    )
    shifted_run = _write_synthetic_run(
        tmp_path / "runs" / "shifted", run_id="shifted-1", records=shifted_records
    )
    store = tmp_path / "baselines.json"

    # CLI baseline set / show
    assert (
        cli_main(
            ["baseline", "set", str(base_run), "--name", "prod", "--store", str(store)]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert cli_main(["baseline", "show", "--name", "prod", "--store", str(store)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["run_id"] == "base-1"
    assert resolve_baseline_path("prod", store_path=store) == base_run.resolve()
    assert "prod" in list_baselines(store_path=store)
    assert get_baseline("prod", store_path=store)["run_dir"] == str(base_run.resolve())

    # CLI drift command writing drift.json
    drift_out = tmp_path / "drift.json"
    assert (
        cli_main(
            [
                "drift",
                "--baseline",
                "prod",
                "--run",
                str(shifted_run),
                "--slice-key",
                "site",
                "--out",
                str(drift_out),
                "--store",
                str(store),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    drift_data = json.loads(drift_out.read_text(encoding="utf-8"))
    assert drift_data["summary"]["confidence_drift"] == pytest.approx(1.0)
    assert drift_data["summary"]["prediction_drift"] == pytest.approx(0.75)
    assert drift_data["summary"]["embedding_drift"] > 0.5
    assert "north" in drift_data["per_slice"]

    # Identical run reports ~0 drift and passes drift gates (rc=0)
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        yaml.safe_dump(
            {
                "gates": {
                    "max_confidence_drift": 0.1,
                    "max_prediction_drift": 0.1,
                    "max_embedding_drift": 0.1,
                }
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "gate",
                "--run",
                str(same_run),
                "--baseline",
                "prod",
                "--policy",
                str(policy_path),
                "--store",
                str(store),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    # Shifted run fails drift gates with exit code 2
    assert (
        cli_main(
            [
                "gate",
                "--run",
                str(shifted_run),
                "--baseline",
                "prod",
                "--policy",
                str(policy_path),
                "--store",
                str(store),
            ]
        )
        == 2
    )
    gate_json = json.loads(capsys.readouterr().out)
    assert gate_json["passed"] is False
    assert len(gate_json["failures"]) == 3


def test_paired_significant_regression_gate_and_markdown_diff(tmp_path: Path) -> None:
    # 30 identical vs small single-sample flip (McNemar p=1.0)
    base_records = [
        {
            "sample_id": f"s{i}",
            "probs": [0.95, 0.05],
            "pred_label": 0,
            "confidence": 0.95,
            "target": 0,
        }
        for i in range(30)
    ]
    insig_records = list(base_records)
    insig_records[0] = {
        "sample_id": "s0",
        "probs": [0.4, 0.6],
        "pred_label": 1,
        "confidence": 0.6,
        "target": 0,
    }
    bad_records = [
        {
            "sample_id": f"s{i}",
            "probs": [0.2, 0.8] if i < 20 else [0.95, 0.05],
            "pred_label": 1 if i < 20 else 0,
            "confidence": 0.8 if i < 20 else 0.95,
            "target": 0,
        }
        for i in range(30)
    ]

    base_run = _write_synthetic_run(
        tmp_path / "base", run_id="b0", records=base_records
    )
    insig_run = _write_synthetic_run(
        tmp_path / "insig", run_id="c_insig", records=insig_records
    )
    bad_run = _write_synthetic_run(
        tmp_path / "bad", run_id="c_bad", records=bad_records
    )

    policy = {"gates": {"fail_on_significant_regression": True}}

    # Small non-significant difference -> McNemar p=1.0 -> passes gate
    comp_insig = compare_runs(base_run, insig_run)
    acc_delta_insig = next(d for d in comp_insig.deltas if d.metric == "accuracy")
    assert acc_delta_insig.significance_method == "mcnemar_exact"
    assert acc_delta_insig.p_value == pytest.approx(1.0)
    out_insig = evaluate_gates(
        json.loads((insig_run / "report.json").read_text()),
        policy,
        baseline=json.loads((base_run / "report.json").read_text()),
        baseline_dir=base_run,
        current_dir=insig_run,
    )
    assert out_insig.passed is True

    # Real paired regression on 20/30 samples -> McNemar & bootstrap p < 0.05 -> fail
    comp_bad = compare_runs(base_run, bad_run)
    brier_delta = next(d for d in comp_bad.deltas if d.metric == "brier")
    assert brier_delta.significance_method == "paired_bootstrap"
    assert brier_delta.p_value is not None and brier_delta.p_value < 0.05
    assert brier_delta.significant is True

    out_bad = evaluate_gates(
        json.loads((bad_run / "report.json").read_text()),
        policy,
        baseline=json.loads((base_run / "report.json").read_text()),
        baseline_dir=base_run,
        current_dir=bad_run,
    )
    assert out_bad.passed is False
    assert "significant regression" in out_bad.failures[0].message

    # Markdown PR Trust Diff rendering
    drift_rep = compute_run_drift(base_run, bad_run).to_dict()
    md = comparison_to_markdown(comp_bad, gate_outcome=out_bad, drift=drift_rep)
    assert "CI Gate Verdict:** **FAIL**" in md
    assert "`accuracy`" in md and "`brier`" in md
    assert "`confidence_drift`" in md


def test_doctor_cli_and_github_action_workflow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Doctor CLI
    assert cli_main(["doctor", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["cpu_count"] >= 1
    assert "torch" in doc and "extras" in doc

    # 2. Validate .github/actions/vision-trust-action/action.yml schema
    action_path = Path(".github/actions/vision-trust-action/action.yml")
    assert action_path.exists()
    action_yaml = yaml.safe_load(action_path.read_text(encoding="utf-8"))
    assert action_yaml["runs"]["using"] == "composite"
    for req_in in ("config", "policy", "baseline", "output-dir"):
        assert req_in in action_yaml["inputs"]
    for req_out in ("run-dir", "report-html", "gate-passed", "markdown-summary"):
        assert req_out in action_yaml["outputs"]

    # 3. End-to-end execution of the action's CLI pipeline
    ds_root = tmp_path / "imgs"
    for cls_idx, cls_name in enumerate(("zero", "one")):
        cls_dir = ds_root / cls_name
        cls_dir.mkdir(parents=True)
        for i in range(6):
            color = (220, 20, 20) if cls_idx == 0 else (20, 20, 220)
            Image.new("RGB", (16, 16), color).save(cls_dir / f"{i}.png")

    cfg_path = tmp_path / "ci_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "task": "classification",
                "model": {
                    "adapter": "torch_classifier",
                    "class_names": ["zero", "one"],
                },
                "dataset": {
                    "kind": "image_folder",
                    "root": str(ds_root),
                    "batch_size": 4,
                },
                "suite": {"calibration": ["ece"], "robustness": ["gaussian_noise"]},
                "calibration": {"fit_split": 0.5, "n_bins": 5},
                "runtime": {
                    "seed": 1,
                    "device": "cpu",
                    "output_dir": str(tmp_path / "ci_runs"),
                    "save_artifacts": "summary",
                    "save_predictions": True,
                    "bootstrap_resamples": 20,
                },
            }
        ),
        encoding="utf-8",
    )
    import torch

    torch.manual_seed(99)
    assert cli_main(["evaluate", "--config", str(cfg_path)]) == 0
    eval_line_a = capsys.readouterr().out.strip().splitlines()[-1]
    assert eval_line_a.startswith("Run: ")
    base_dir = Path(eval_line_a.removeprefix("Run: ").strip())
    assert (base_dir / "report.json").exists()

    torch.manual_seed(99)
    assert cli_main(["evaluate", "--config", str(cfg_path)]) == 0
    eval_line_b = capsys.readouterr().out.strip().splitlines()[-1]
    cand_dir = Path(eval_line_b.removeprefix("Run: ").strip())

    html_out = cand_dir / "report.html"
    assert cli_main(["report", "--run", str(cand_dir), "--html", str(html_out)]) == 0
    _ = capsys.readouterr()
    assert html_out.exists()

    drift_json = cand_dir / "drift.json"
    assert (
        cli_main(
            [
                "drift",
                "--baseline",
                str(base_dir),
                "--run",
                str(cand_dir),
                "--out",
                str(drift_json),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert drift_json.exists()

    md_out = cand_dir / "trust_diff.md"
    assert (
        cli_main(
            [
                "compare",
                str(base_dir),
                str(cand_dir),
                "--markdown",
                str(md_out),
                "--drift",
                str(drift_json),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert "vision-trust" in md_out.read_text(encoding="utf-8")

    policy_pass = tmp_path / "gate_pass.yaml"
    policy_pass.write_text(
        yaml.safe_dump(
            {
                "gates": {
                    "max_confidence_drift": 0.05,
                    "fail_on_significant_regression": True,
                }
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "gate",
                "--run",
                str(cand_dir),
                "--baseline",
                str(base_dir),
                "--drift",
                str(drift_json),
                "--policy",
                str(policy_pass),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    # Keep unused import warning out if ClassificationInput needed
    _ = ClassificationInput
