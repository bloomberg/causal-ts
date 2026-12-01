# Lead-Lag Profiles: Validation and Case Studies

This page collects the evidence behind the [lead-lag API page](leadlag.md): synthetic
validation of the defaults, the calibration of the instability test, a comparison
with model-based baselines, and two real-data case studies. All synthetic numbers are
from the current code unless a section says otherwise. The full benchmark harness behind these
tables is not part of the package; `run_validation_suite` reruns the synthetic stress
generators.

## Synthetic validation of the defaults

Design: 100 seeds per cell; 17 development generator families at T 500/2000; 15
families held out until the defaults were frozen, at T 300/1000/3000; and oracle
ex1-ex3/henon graphs at T 300/1000. The held-out families were frozen before the
defaults but have been seen several times since, so they now serve as a validation set
rather than an untouched test set.

**Default evidence.** Against prewhitened linear `pearson` evidence on the 15 held-out
families:

| Measure | `auto` (default) | `pearson` |
|---|---|---|
| committed-path accuracy | 0.993 | 0.993 |
| coverage (share of time committed) | 0.59 | 0.51 |
| steps committed on pairs without an edge | 0.003 | 0.004 |
| false lag-change rate on fixed lags (`tail_probability <= 0.05`) | 0.012 | 0.052 |
| power on moving lags | 0.69 | 0.25 |

These are means over cells. `pearson` had higher coverage in 14 of the 33 fixed- and
moving-lag cells (by up to 0.11, mostly linear mechanisms at short T) and higher
committed accuracy in 2 (one of them a weak fixed lag where both commit rarely); the
mean advantage of `auto` comes from the nonlinear and moving-lag cells. In none of the
33 cells was `auto` worse than both the linear and the polynomial pipeline by more than
0.05 in committed accuracy, coverage or whole-record lag. On the 17 development
families: accuracy 0.987 vs 0.984, coverage 0.75 vs 0.70; on the oracle graphs: 0.962
vs 0.949 and 0.46 vs 0.43.

**Lag path.** The step-resolution path against the window rule (each step's state must
win its whole window by 3, switch penalty `3 ln T`):

| Measure | step path (default) | window rule |
|---|---|---|
| 15 held-out families: committed accuracy | 0.993 | 0.973 |
| 15 held-out families: coverage | 0.59 | 0.61 |
| 15 held-out families: steps committed without an edge | 0.003 | 0.019 |
| fresh held-out units, fixed lags: accuracy / coverage | 0.984 / 0.49 | 0.950 / 0.51 |
| fresh held-out units, moving lags: accuracy / coverage | 0.948 / 0.62 | 0.893 / 0.67 |
| fresh held-out units: steps committed without an edge | 0.004 | 0.034 |

On the 15 families the window rule is from the previous version of the module (same
seeds); on the fresh units both are computed from the same surfaces of the current
code. STRETCH is the method of Cornanguer, Kaltenpoth and Vreeken, *Causal Discovery
under Time-Varying Delays* (NeurIPS 2026). The fresh units (STRETCH's generator and the
held-out families at new seeds; 1880
units) were generated before the first frozen step-path comparison but have since been
inspected and rerun, so they are validation data now, not an untouched holdout. The step path is more precise on the steps it
commits and commits far less often without an edge, at lower coverage; over all
true-edge steps it recovers slightly fewer (fixed lags 0.48 vs 0.50, moving lags 0.59
vs 0.60). On STRETCH's own generator with moving lags it gets
0.76 of all true-edge steps right; STRETCH, given the edge, gets 0.96.

**`robust=True`.** On a validation set of heavy-tailed and outlier families (50 seeds
per cell) it raised coverage from 0.59 to 0.65 and cut steps committed without an edge
from 0.002 to below 0.001. On independent Gaussian AR pairs (500 seeds per length) it
committed less often than the plain fit (0.02% vs 0.06% of steps at T=300). Elsewhere
coverage fell, from 0.81 to 0.76 on the development and earlier held-out families and
from 0.46 to 0.40 on the oracle ex1-ex3/henon graphs.

## Calibration of the instability test

With the current code (100 seeds per cell, T 500 and 2000, `tail_probability <= 0.05`
with 99 bootstrap draws, `max_lag=6`), the default `evidence="auto"` rejected 0 of 100
on every constant-delay generator at both lengths (upper bound 0.036), so the test is
conservative rather than calibrated at 5%. `changing_persistence` gave 0.01 and 0.00.
Power on `drift`, `drift_changing_gain`, `even_drift` and `smooth_delay` was 0.98-1.00,
and on `dispersion` (fixed mean delay, changing spread) 0.04 and 0.00: the null keeps
the effect's own lags, which absorb a changing spread. Linear `pearson` (prewhitened)
rejected up to 0.09 on the constant-delay generators (`changing_gain`), 0.10 and 0.58 on
`changing_persistence` and 0.09 and 0.07 on `even_drift`, with power 0.44 and 1.00 on
`dispersion`. `partial` (unfiltered) rejected at most 0.06 on the constant-delay
generators, with power 0.18 and 0.85 on `dispersion` and 0.51 and 0.21 on `even_drift`.

The default null keeps a time-varying gain at the best constant lag and flips the signs
of residual blocks. Plain residual shifts or block resampling reject 63-90% at a nominal
5% when the coupling strength changes over time. In these stress tests (an earlier
version of the module) the default null stayed near or below the nominal level in most cells and
rejected 7-8% in the hardest nulls (changing coupling with or without volatility; 300
seeds, upper bounds 0.11-0.12).

`evidence="partial"` and `"auto"` account for the effect's own past (own-lag terms, or
basis-first prewhitening by default, and own lags in the null) and so mostly do not
read a change in the target's own persistence as a lag change;
`changing_lag_weights` still rejects (`auto` 0.37 and 0.87), because there the best
predictive lag does switch. On the two limitation generators, which have a constant
structural delay, prewhitened `pearson` rejects 0.10 and 0.58 on `changing_persistence`
and 0.54 and 1.00 on `changing_lag_weights` (T 500 and 2000): the best predictive lag
moves when the target's dynamics or the lag weights change.

With 80 seeds the upper interval bound for a rate near 0.075 is about 0.16 (300 seeds:
0.11), so use many more seeds before claiming calibrated size.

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

## Model-based baselines

Measured on an earlier version of the module (before the abstaining path and the `auto`
default). Fraction of time at the structural lag on the stress generators (3000 samples,
30 seeds, standard errors at most 0.03):

| Generator | Viterbi path | Distributed-lag peak | HMM (Viterbi / thresholded) |
|---|---|---|---|
| changing coupling strength | 0.90 | 0.98 | 0.51 / 0.51 |
| changing target persistence | 0.95 | 1.00 | 0.92 / 0.87 |
| 1 to 4 drift (piecewise constant) | 0.98 | 0.94 | 1.00 / 1.00 |
| drift with changing coupling | 0.96 | 0.89 | 0.79 / 0.77 |

The distributed-lag regression did best in the two nuisance cells and the Viterbi path
under drift with changing coupling, so no method dominates. The HMM counts its
no-dependence state as wrong, which explains most of its changing-coupling score. The
piecewise-constant drift favours discrete-state methods, and the methods do not share
the same activity decision or tuning, so read the table as a stress illustration, not a
ranking.

Activity (does an effect exist, and when): on independent persistent series (20 seeds)
the distributed-lag Wald flag (`wald_p < 0.001`) and the HMM `thresholded_path` were
active 0% of the time, and the raw (non-abstaining) Viterbi path left the no-dependence
state 45% of the time. When the effect is present only in the middle half of the
sample, the HMM screen flagged 99.8% of the active time and 0.4% of the inactive time,
and the Wald flag 100% and 23%: the smoother is slow to switch an effect off.

## Case study: gauge-to-gauge lead-lag on the Colorado River

Measured on an earlier version of the module. Discharge at Lees Ferry (upstream, below
Glen Canyon Dam) and at Grand Canyon is a propagation case with a known physical
expectation: the travel time shortens at higher discharge. It is an exploratory case
study, not a validation.

With 15-minute USGS discharge (2022-2023, increments of log discharge, 30 h maximum
lag, 7-day window) analysed on each contiguous run of at least 40 days separately (15
runs between gaps in the record, so no increment, lag or window crosses a missing
timestamp; 8 runs of 42 to 148 days): the best fixed lag is 16.5-21.75 h per run, and in
7 of 8 runs the lag path correlates negatively with the 7-day mean upstream flow
(Spearman -0.77 to -0.95). In the eighth run (2023-04-28 to 2023-06-23) the path hops
between 1 and 30 h and the correlation is 0.03. The instability tail probability sits
at its minimum possible value in every run (100 bootstrap draws), so it carries no
resolution here.

Scope: the hydropeaking cycle is daily, so the lag is only identified modulo 24 h and
the reverse direction also scores high at 24 h minus the lag; the "truth" is a physical
expectation, not independently timestamped arrivals; the path uses a centred window, so
it is retrospective; and the correlation uses heavily overlapping windows, so its
p-value is not meaningful. An earlier event-level comparison (matched ramps between the
same two series) was computed on the gap-compressed series and is withdrawn until it is
rerun on contiguous runs; it was not independent timing in any case, because the
"measured" arrival is the largest downstream jump selected from the same series.

## Case study: vehicle travel time on NGSIM

Measured on earlier versions of the module. NGSIM highway
trajectories (US DOT, 0.1 s vehicle positions) give independently timestamped truth: two
virtual detectors on the road, binned vehicle counts at each as the only inputs, and
each vehicle's own crossing-time difference as the travel time to recover. Settings were
chosen on US-101 and applied unchanged to two periods on I-80.

On US-101 the lag path followed the travel time (Spearman 0.74 with counts), with a
larger absolute error than the single fixed lag (14 s against 8 s). On I-80 it did not
transfer (Spearman 0.17 and -0.38 with counts); the fixed lag stayed closest (3 s and
17 s absolute error), and no time-varying baseline (DLR, HMM, rolling
cross-correlation) held up in both periods. STRETCH selected no upstream-to-downstream
edge at any bin size tried. On US-101 counts the plain cross-correlation peak was 5 s
and the profile's fixed lag 20 s, so the whole-record lag also depends on
preprocessing.

A corrected rerun (trajectories rebuilt on all lanes before filtering, one fixed truth
for every method, vehicle-level error on a common time mask, the window and penalty
fixed in seconds) is diagnostic only, because I-80 had been inspected. It compares
inputs of decreasing information, always against the same vehicle travel times.
Vehicle-level mean absolute error, US-101 / I-80 period 1 / I-80 period 2:

| Input | Method | Error (s) |
|---|---|---|
| matched vehicles only, cumulative counts | cumulative-count matching (traffic standard) | **3.0 / 8.7 / 15.2** |
| any input | whole-record fixed lag | 8.0 / 10.3-16.7 / 26-28 |
| matched vehicles, 1 s event counts | lead-lag path | 55.8 / 90.1 / 45.7 |
| matched vehicles, 5 s counts | lead-lag path | 21.4 / 72.2 / 44.5 |
| all detector crossings, 5 s counts | lead-lag path | 26.9 / 47.2 / 49.6 |
| all detector crossings, cumulative counts | cumulative-count matching | 23.4 / - / 34.1 |

The windowed lag path is not a travel-time estimator here, even with the cleanest input.
Cumulative-count matching, the standard traffic method, recovers travel time when
upstream and downstream count the same vehicles, and degrades when ramp traffic joins
between the detectors (about 10% of I-80 downstream vehicles). A lag between flow
fluctuations is not the same quantity as vehicle travel time, and the dependence is
weak (whole-record correlation about 0.4 at 5 s bins, about 15% of the downstream count
variance).

With the abstaining defaults of an earlier version (`evidence="auto"`, only `max_lag` set, 800 ft
spacing, 5 s bins, counts and summed lengths): on I-80 the whole-record `lag_score` is
below 0 (no dependence) in all four series, and the path commits on 0%, 1%, 0% and 23%
of the time; the 23% (period 1, summed lengths) is about 75 s off. On US-101, where the
settings were chosen, it commits on about half the time and every committed point is
within 10 s of the vehicle travel time (raw, non-abstaining path: 11-26 s mean error).
