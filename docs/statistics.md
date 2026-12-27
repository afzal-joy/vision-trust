# Statistical notes

This page explains what the numbers in a `vision-trust` report mean, and — more
importantly — what they do **not** mean.

## Every headline metric carries uncertainty

Classification, detection, and segmentation runs record an `estimates` block:

```json
"estimates": {
  "accuracy": {
    "value": 0.9,
    "n": 50,
    "ci_low": 0.7864,
    "ci_high": 0.9565,
    "method": "wilson",
    "level": 0.95,
    "underpowered": false
  }
}
```

| Field | Meaning |
|---|---|
| `value` | the point estimate |
| `n` | samples (or images) the estimate was computed on |
| `ci_low` / `ci_high` | interval bounds at `level` |
| `method` | `wilson` for proportions, `bootstrap-percentile` for everything else |
| `n_resamples` | how many bootstrap draws were used (reproducibility) |
| `underpowered` | `n` is below the 30-sample guidance |

### Which interval is used

- **Proportions** (accuracy, and any bounded rate) use the **Wilson score
  interval**. It stays inside `[0, 1]`, behaves correctly at 0% and 100%, and is
  trustworthy at small `n` — unlike the naive normal approximation.
- **Everything else** (ECE, mAP, mIoU) uses a **percentile bootstrap**: resample
  the samples with replacement, recompute the metric, take the 2.5th and 97.5th
  percentiles.

Both are seeded, so the same run produces the same interval.

## Comparing two runs

`vision-trust compare` reports a verdict per metric:

- `improved` / `worse` — direction of the change
- `no significant difference` — the 95% intervals overlap
- `unchanged` — the delta is exactly zero

For per-sample binary outcomes (classification accuracy), the library also ships
`paired_bootstrap_test` and `mcnemar_test`, which are stronger than interval
overlap because they use pairing: the same samples scored by two models.

```python
from vision_trust.metrics.uncertainty import mcnemar_test

result = mcnemar_test(correct_baseline, correct_current)
print(result.p_value, result.significant)
```

**Important:** failing to find a significant difference is *not* evidence that
the two models are equivalent. It means you did not have enough evidence to
claim a difference.

## How many samples do I need?

Approximate sample counts to detect a given accuracy difference, at 95%
confidence and 80% power, assuming a baseline near 50%:

| Detectable difference | Samples needed (approx.) |
|---|---:|
| 10% (0.10) | 400 |
| 5% (0.05) | 1,570 |
| 3% (0.03) | 4,360 |
| 2% (0.02) | 9,800 |
| 1% (0.01) | 39,240 |

```python
from vision_trust.metrics.uncertainty import samples_needed

samples_needed(0.03)  # -> ~4361
```

These are planning figures from a normal approximation. If you need to claim a
3% improvement, a 100-image sample cannot support that claim, regardless of
what the point estimate says.

## Sanity checks for attribution

Attribution methods can produce convincing-looking maps that have nothing to do
with the model. The library runs a **negative control**:

1. Compute attribution on the trained model.
2. Re-initialise all weights randomly.
3. Compute attribution again.
4. Correlate the two (Spearman).

A real method's output changes a lot (low correlation). A degenerate method —
one that ignores the model — produces the same map (correlation near 1.0) and
**fails**.

The result appears as `sections.attribution_sanity`, keyed by attribution method:

```json
{
  "saliency": {
    "model_randomization": {
      "method": "saliency",
      "check": "model_randomization",
      "statistic": 0.106,
      "passed": true,
      "threshold": 0.7,
      "n_samples": 1024
    }
  }
}
```

Note the check is a *falsification* test. Passing means "this method responds to
the model", not "this explanation is correct". No attribution method has been
proven correct; this test only rules out the obviously broken ones.

## What this library does not claim

- **No guarantees.** Intervals are frequentist estimates from your sample, not
  worst-case bounds.
- **No certified robustness.** Corruption results are empirical measurements of
  observed degradation, not proofs.
- **No equivalence testing.** A non-significant comparison is not proof the
  models are the same.
- **No safety claim.** Calibration, OOD, and attribution do not establish that a
  model is safe to deploy.
- **Small samples give wide intervals.** That is the honest answer, not a bug.
