# Lead-Lag Profiles: Validation

This page summarizes the evidence behind the [lead-lag API page](leadlag.md). The
synthetic numbers come from a benchmark harness that is not part of the package;
`run_validation_suite` reruns the synthetic stress generators listed below. The module
is experimental, and these results describe its behavior on the tested designs, not
guarantees.

## Synthetic validation of the defaults

Design: 100 seeds per cell; 17 development generator families at T 500/2000; 15
validation families at T 300/1000/3000; and oracle ex1-ex3/henon graphs at T 300/1000.

**Default evidence.** `auto` (the default) against prewhitened linear `pearson`
evidence on the 15 validation families (means over cells):

| Measure | `auto` (default) | `pearson` |
|---|---|---|
| committed-path accuracy | 0.993 | 0.993 |
| coverage (share of time committed) | 0.59 | 0.51 |
| steps committed on pairs without an edge | 0.003 | 0.004 |
| false lag-change rate on fixed lags (`tail_probability <= 0.05`) | 0.012 | 0.052 |
| power on moving lags | 0.69 | 0.25 |

The advantage of `auto` comes from the nonlinear and moving-lag cells; `pearson` had
higher coverage in 14 of the 33 fixed- and moving-lag cells (by up to 0.11, mostly
linear mechanisms at short T).

**Lag path.** On 1880 further units (the validation families at new seeds and the
generator of Cornanguer, Kaltenpoth and Vreeken, *Causal Discovery under Time-Varying
Delays*, NeurIPS 2026), the step-resolution path was right on 0.984 of the steps it
committed for fixed lags (coverage 0.49) and 0.948 for moving lags (coverage 0.62), and
committed on 0.004 of the steps of pairs without an edge. On that paper's generator
with moving lags it gets 0.76 of all true-edge steps right; their method, given the
edge, gets 0.96.

**`robust=True`.** On heavy-tailed and outlier families it raised coverage from 0.59 to
0.65 and cut steps committed without an edge from 0.002 to below 0.001. On
well-behaved data it costs coverage (0.81 to 0.76 on the other families, 0.46 to 0.40
on the oracle graphs).

## Window length at short T

The default window (48 steps at T 300 with `max_lag=6`) against fixed floors, on the 15
validation families (100 seeds per cell) and the Cornanguer, Kaltenpoth and Vreeken
generator with moving lags (benchmark harness, not in the repository):

| Measure | default | window 100 | window 150 |
|---|---|---|---|
| fixed-lag coverage, T 300 | 0.33 | 0.63 | 0.74 |
| fixed-lag committed accuracy, T 300 | 0.94 | 0.97 | 1.00 |
| steps committed on pairs without an edge, T 300 | 0.005 | 0.003 | 0.001 |
| steps committed while an on/off edge is off, T 300 | 0.04 | 0.34 | 0.32 |
| commit share on a common-driver pair without a direct edge, T 300 | 0.53 | 0.93 | 0.99 |
| moving lags, share of true-edge steps right, T 250 / 500 / 1000 | 0.74 / 0.78 / 0.75 | 0.71 / 0.78 / 0.75 | 0.72 / 0.76 / 0.74 |

A longer window commits more fixed-lag steps and barely changes moving-lag accuracy,
but commits through short gaps in an edge and more often on a lag set by a common
driver. The default was kept for that reason; pass a larger `window=` when the lag is
expected to be constant and the edge continuous.

## Calibration of the instability test

With 100 seeds per cell (T 500 and 2000, `tail_probability <= 0.05`, 99 bootstrap
draws, `max_lag=6`), the default `evidence="auto"` rejected 0 of 100 on every
constant-delay generator at both lengths (upper bound 0.036): the test is conservative
rather than calibrated at 5%. Power on `drift`, `drift_changing_gain`, `even_drift` and
`smooth_delay` was 0.98-1.00, and on `dispersion` (fixed mean delay, changing spread)
0.04 and 0.00: the null keeps the effect's own lags, which absorb a changing spread.
Prewhitened `pearson` rejected up to 0.09 on the constant-delay generators and 0.10 and
0.58 on `changing_persistence`.

On `changing_lag_weights` (two fixed lags whose weights alternate) `auto` rejects 0.37
and 0.87, because the best predictive lag does switch there even though the structural
delays are fixed.

## Generators

`causalts.experimental.leadlag.GENERATORS` maps each name to a `Generator` (`name`,
`func`, `h0`, `evidence`, `note`, `limitation`). `h0=True` means the structural delay is
constant, so a test should ideally not reject. "Passes" in `run_validation_suite` means
a loose gate (size at most 0.10, power at least 0.5); the limitation generators are
excluded from it.

| Generator | Truth | Stresses |
|---|---|---|
| `reference` | constant delay | persistent series, volatility blocks |
| `changing_gain` | constant delay | coupling strength 0.8 / 0.1 |
| `volatility` | constant delay | Markov volatility regimes |
| `gain_and_volatility` | constant delay | both together |
| `confounding` | constant delay | latent driver with changing strength |
| `long_memory` | constant delay | ARFIMA(0, 0.35, 0) noise |
| `missing_blocks` | constant delay | 10% of samples imputed in blocks |
| `even_fixed` | constant delay | `effect = cause**2` (use `evidence="poly"`) |
| `sign_gain` | constant delay | gain alternates +0.8 / -0.8 |
| `heavy_tails` | constant delay | Student-t(3) innovations |
| `drift` | delay varies | delay 1 to 4 |
| `drift_changing_gain` | delay varies | drift with changing coupling |
| `dispersion` | delay varies | mean delay fixed, spread changes |
| `even_drift` | delay varies | drift with `effect = cause**2` |
| `smooth_delay` | delay varies | fractional delay moving continuously from 1 to 4 |
| `changing_persistence` | limitation | structural lag 3 fixed; the effect's own AR coefficient alternates 0.1 / 0.9 |
| `changing_lag_weights` | limitation | two fixed lags (2 and 5) whose weights alternate |
