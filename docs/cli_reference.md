# CLI reference

```bash
vision-trust init --out .
vision-trust evaluate --config trust.yaml [--target-layer layer4]
vision-trust report --run runs/<run_id> [--html out.html] [--json out.json]
vision-trust gate --run runs/<run_id> --policy gate.yaml [--baseline runs/<baseline_id>]
vision-trust compare runs/<baseline_id> runs/<current_id> [--json cmp.json] [--html cmp.html]
vision-trust components list [--kind attribution]
vision-trust protocol --run runs/<run_id>
```

Exit codes:

- `0` success / gate pass
- `1` runtime or file error
- `2` gate failure

## Comparing runs

```bash
vision-trust compare runs/exp1 runs/exp2
vision-trust compare runs/exp1 runs/exp2 --json runs/cmp.json --html runs/cmp.html
```

The comparison warns when the two runs did not use the same dataset or model
fingerprint, and reports `unchanged` rather than `improved` when a delta is zero.

## Gate policy

```yaml
gates:
  # threshold gates
  min_accuracy: 0.75
  max_ece: 0.05
  min_ood_auroc_msp: 0.90
  min_mean_corruption_accuracy: 0.60

  # regression gates (require --baseline)
  max_ece_regression: 0.01
  max_accuracy_regression: 0.02

  # required report sections
  required_sections: [calibration, ood, robustness]
```

Regression gates read the same metric path from the baseline report:

```bash
vision-trust gate --run runs/current --policy ci/gate.yaml --baseline runs/baseline
```

## Protocol inspection

```bash
vision-trust protocol --run runs/<run_id>
```

Shows exactly which data, split sizes, and seed produced the report's numbers.
Runs created before schema v2 do not have a protocol block.
