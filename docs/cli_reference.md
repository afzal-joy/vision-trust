# CLI reference

```bash
vision-trust --version
vision-trust init --out . [--template classification|detection|segmentation]
vision-trust evaluate --config trust.yaml [--output-dir runs] [--target-layer layer4] \
    [--annotations coco.json] [--images-dir imgs/] [--masks-dir masks/] [--resize 32]
vision-trust report --run runs/<run_id> [--html out.html] [--json out.json]
vision-trust baseline set runs/<run_id> [--name default] [--store baselines.json]
vision-trust baseline show [--name default] [--all] [--store baselines.json]
vision-trust drift --baseline <path-or-alias> --run runs/<run_id> \
    [--slice-key <key>] [--out drift.json] [--store baselines.json]
vision-trust compare <baseline_run_or_alias> <current_run> \
    [--json cmp.json] [--html cmp.html] [--markdown pr_diff.md] \
    [--drift drift.json] [--store baselines.json]
vision-trust gate --run runs/<run_id> --policy gate.yaml \
    [--baseline <path-or-alias>] [--drift drift.json] [--store baselines.json]
vision-trust components list [--kind attribution] [--budget cheap|moderate|expensive] [--include-plugins]
vision-trust components describe <name> [--kind ...] [--include-plugins]
vision-trust doctor [--json]
vision-trust protocol --run runs/<run_id>
```

Exit codes:

- `0` success / gate pass
- `1` runtime or file error
- `2` gate failure

## Baselines, drift & comparing runs

```bash
vision-trust baseline set runs/exp1 --name prod
vision-trust drift --baseline prod --run runs/exp2 --out runs/exp2/drift.json
vision-trust compare prod runs/exp2 \
    --json runs/cmp.json --html runs/cmp.html \
    --markdown runs/pr_diff.md --drift runs/exp2/drift.json
```

The comparison warns when the two runs did not use the same dataset or model
fingerprint, and reports `unchanged` rather than `improved` when a delta is zero.

## Gate policy

```yaml
gates:
  # Classification thresholds
  min_accuracy: 0.75
  max_ece: 0.05
  max_mce: 0.15
  max_brier: 0.20
  max_nll: 0.60
  min_ood_auroc_msp: 0.90
  min_ood_auroc_energy: 0.90
  min_ood_auroc_mahalanobis: 0.85
  min_mean_corruption_accuracy: 0.60
  max_corruption_relative_drop: 0.20
  min_abstention_coverage: 0.80
  max_abstention_risk: 0.10
  min_conformal_coverage: 0.85
  max_conformal_avg_set_size: 2.0

  # Detection & segmentation thresholds
  min_map: 0.50
  min_map50: 0.70
  min_mean_corruption_map: 0.40
  max_d_ece: 0.12
  min_detection_precision: 0.70
  min_miou: 0.65
  min_dice: 0.70
  min_pixel_accuracy: 0.85
  min_mean_corruption_miou: 0.50
  max_pixel_ece: 0.10
  min_abstention_selective_miou: 0.75

  # Regression gates (require --baseline)
  max_ece_regression: 0.01
  max_brier_regression: 0.02
  max_nll_regression: 0.05
  max_accuracy_regression: 0.02
  max_mean_corruption_accuracy_regression: 0.05
  max_ood_auroc_msp_regression: 0.03
  max_map_regression: 0.02
  max_map50_regression: 0.02
  max_miou_regression: 0.02
  max_dice_regression: 0.02
  fail_on_significant_regression: true

  # Label-free drift gates (require --drift)
  max_confidence_drift: 0.15
  max_confidence_psi: 0.20
  max_confidence_wasserstein: 0.10
  max_prediction_drift: 0.15
  max_prediction_psi: 0.20
  max_prediction_js: 0.10
  max_embedding_drift: 0.15
  max_embedding_frechet: 10.0

  # Required report sections
  required_sections: [calibration, ood, robustness]
```

Run gates against a baseline and drift report:

```bash
vision-trust gate --run runs/current --policy ci/gate.yaml --baseline prod --drift runs/current/drift.json
```

## Diagnostics & protocol inspection

```bash
vision-trust doctor           # inspect Python, PyTorch, CUDA, RAM, optional extras, and plugins
vision-trust doctor --json    # machine-readable environment summary
vision-trust protocol --run runs/<run_id>
```

`protocol` prints the exact dataset splits, fingerprint, and seed that produced
the report's numbers. Runs created before schema v2 do not have a protocol block.
