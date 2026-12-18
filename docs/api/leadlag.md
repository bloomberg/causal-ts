# Lead-Lag Profiles API (experimental)

`causalts.experimental.leadlag` describes the timing of the edges a discovery method
found. Discovery marks which lags link a cause to an effect (one lag or several, the lag
axis of `cg_tig`, called the **graph lag** here). This module asks two follow-up
questions about each linked pair: at which lag does the cause best *predict* the effect
(the **predictive lag**), and does that lag change over time?

The answers are descriptive. Whether an edge exists comes from discovery; this module
profiles the edges discovery found, and by default (`conditional=True`) it removes the
effect's other discovered parents before scoring. A predictive lag is not a physical or
causal delay. The module is experimental: names and outputs can change between minor
versions.

## Quick start

```python
from causalts import run_cedar
from causalts.ci_tests import ParCorr
from causalts.experimental.leadlag import lead_lag_profile

res = run_cedar(df, ParCorr(df.values), max_lag=8)
prof = res.lead_lag_profile()          # same as lead_lag_profile(res, df)
prof.table                             # one row per linked cause-effect pair
prof.plot_surface("A", "B")            # lag-score surface with the lag path
```

`lead_lag_profile` works on any discovery result (Cedar, CDNOTS, GRACE/REAP). At a
thousand samples and `max_lag=6` on a laptop it took about 5 ms per pair with the
default evidence (0.5 ms with `evidence="pearson"`), measured on an earlier development
version; timings depend on the hardware.

## What you get per pair

1. **Best lag over the whole record** (`best_predictive_lag`, `lag_score`): the core
   output, one lag per pair. `graph_lags` lists the lags discovery marked, for
   comparison.
2. **Lag-score surface** (`lag_surfaces`, `plot_surface`): for every time and every
   candidate lag, how well that lag predicts in a sliding window. It shows where the
   lag is identified and where it is not.
3. **Lag path** (`lag_paths`): the lag in force at each time step, and NaN where no lag
   clearly wins. `identified_share` is the fraction of time with a committed lag;
   `segment_gap` and `plausible_lags` qualify each committed stretch.
4. **Instability score** (`instability=True`, `lag_instability`): a bootstrap check that
   the surface changes over time, reported as `tail_probability`.
5. **Phase table** (`phase_lag_table`): lags set by the calendar, for example a cause in
   any month from January to June whose effect lands in June.

## How it works

**Windows.** A window is a run of consecutive time steps centred on each time point, by
default `max(8 * max_lag, n // 10)` steps (about 10% of a long record), capped at half
the record but never below the evidence model's minimum (which wins on very short
series). Inside it, for each
candidate lag `k`, the effect is regressed on the cause at `t - k` and compared with a
model of the effect without the cause. The score is the improvement minus a BIC
penalty for the model size; 0 or below means the model with the cause did not beat the
one without. All fits are closed-form least squares (cumulative sums for the default
boxcar window, kernel convolution for `kernel="gaussian"`).

**Short records.** With a few hundred steps the default window is short (48 steps at
`n = 300` with `max_lag=6`), and moderate edges often stay unidentified. If the lag is
expected to be constant, pass a larger `window=` (for example 100 to 150). In our
validation ([window length](leadlag_validation.md#window-length-at-short-t)) this
raised the committed share of fixed-lag steps at `n = 300` from 0.33 to 0.63 (window
100) or 0.74 (window 150), with no rise in commits on unrelated series. The
cost: a long window commits a lag through short gaps in an edge (an edge switching on and
off every 50 steps had 34% of its off steps committed at window 100, against 4% by
default), and more often on a predictive lag without a direct edge (a common driver).
The default was kept for that reason.

**Default evidence.** In `lead_lag_profile`, `evidence="auto"` averages a linear and a polynomial local model
with BIC weights, so linear and nonlinear edges are both seen. `prewhiten="auto"`
filters the effect and the cause terms with the cause's own autoregressive filter, so
the cause's autocorrelation does not smear the evidence over neighbouring lags; with
`prewhiten=False` the local models include the effect's own lags instead. The
lower-level functions (`lag_evidence`, `best_lag`, `lag_instability`,
`blocked_lag_selection`) and the validation harness default to `evidence="pearson"`
instead; pass `evidence="auto"` to them to match the profile.

**Lag path.** Each time step gets a local score per lag: a first-order local score
derived from the penalized score of the window centred on it, using the residuals of
the local fits with and without the lagged cause. A Viterbi pass over the candidate lags plus a "no dependence"
state turns these scores into a path, with a penalty for switching. Steps where the
lag does not beat no dependence in its window by 2 abstain; a remaining stretch of one
lag is committed where it beats every other lag and no dependence by 3 summed over the
stretch. Elsewhere the path is NaN. Because it works at single-step resolution, the
path can follow a lag that changes faster than the window.

**Lag score.** `lag_score` is the penalized evidence at the best lag (BIC penalty
`0.5 q log n` per window) summed over all windows and divided by the number of samples
times the window length, roughly `R^2 / 2` for a linear edge. That division already
removes most of its dependence on the window size. It is comparable between pairs of
one profile, not between evidence kinds, `robust` settings or kernels.

## Options

- `evidence`: `"auto"` (default), `"pearson"` (linear), `"poly"` (polynomial basis;
  also sees even mechanisms such as `effect = cause**2`), `"partial"` and
  `"partial_poly"` (conditioned on the effect's own lags).
- `robust=True` (experimental, off by default): for heavy-tailed noise and outliers.
  It is a shortcut for two options that can also be set on their own:
  `normal_scores=True` replaces the cause by its normal scores, so an extreme value of
  the cause has no extreme leverage, and `huber=True` refits each window with Huber
  weights from the model without the cause, so a spike in the effect loses influence
  without favouring any lag.
- `cross_fit=True`: adds `cf_lag_score`, the score at a lag chosen on the other
  contiguous blocks and measured on the held-out block, and `cf_agree`, the share of
  blocks that chose the most common lag.
- `kernel="gaussian"`: distance-weighted windows instead of the default boxcar.
- `positions={"A": (x, y), ...}` with `step`: adds each pair's distance and an apparent
  speed, `dist / (best_predictive_lag * step)`, in one planar distance unit.

## Reading the results

```{admonition} What the numbers mean
:class: note

- The profile **describes** the supplied graph; it does not test it. The same data
  chose the edges and the lags, so p-values ignore that selection (use sample
  splitting if you need a selection-aware test).
- `best_predictive_lag` is the best *predictive* lag. Changing target dynamics,
  distributed lags or confounding also move it.
- Read the lag path together with the lag-score surface: a dark ridge means the lag
  is identified, a faded or split band means it is not.
- `tail_probability` is a bootstrap score conditional on the fitted null, not a
  calibrated p-value. A small value means the surface changes over time, not that
  a physical delay changed. Correct for multiplicity before thresholding it across
  many edges.
- `predictive_asymmetry` compares forward and reverse predictability; it is not a
  causal-direction test.
```

## Per-pair lag profile

```{eval-rst}
.. autofunction:: causalts.experimental.leadlag.lead_lag_profile

.. autoclass:: causalts.experimental.leadlag.LagProfile
   :members: to_frame, plot_surface
```

## Is the predictive lag stable?

`lag_instability` compares a switching-lag path against the best constant lag. Its null
keeps a time-varying coupling strength at the best constant lag and flips the signs of
residual blocks, so a coupling that only strengthens and weakens is rarely read as a
lag change. Read `instability_per_n` next to `tail_probability`; it scales with the window,
so compare it only between runs with the same `window`.

```{eval-rst}
.. autofunction:: causalts.experimental.leadlag.lag_instability

.. autoclass:: causalts.experimental.leadlag.LagInstabilityResult

.. autofunction:: causalts.experimental.leadlag.best_lag

.. autofunction:: causalts.experimental.leadlag.lag_evidence

.. autofunction:: causalts.experimental.leadlag.prewhiten_same

.. autofunction:: causalts.experimental.leadlag.switching_gain

.. autofunction:: causalts.experimental.leadlag.viterbi_path
```

## Cross-fitted lag selection

`cross_fit=True` removes the advantage of picking the best of several lags on the same
data; the prewhitening filter is fitted on the training blocks only, and training
samples next to the held-out block are purged (`purge`, default
`max_lag + window // 2`). `blocked_lag_selection` exposes the per-block lags and scores.

```{eval-rst}
.. autofunction:: causalts.experimental.leadlag.blocked_lag_selection
```

## Model-based baselines

Two likelihood-based alternatives, for comparison: a time-varying distributed-lag
regression and a sticky HMM over lags. `tv_distributed_lag(tune="horizon")` picks the
state noise by the score of multi-step-ahead predictions. Its `peak_prob` is the
frequency with which each lag has the largest coefficient in draws from the smoothed
coefficient distribution, and `wald_p` the pointwise check that any lag coefficient is
nonzero. The HMM `thresholded_path` applies a `3 ln T` screen to the Viterbi segments.
Memory of the distributed-lag fit grows as `T * (max_lag + n_ar + c)^2`, with `c` the
number of `controls` columns, so it suits series of a few thousand samples.

```{eval-rst}
.. autofunction:: causalts.experimental.leadlag.tv_distributed_lag

.. autofunction:: causalts.experimental.leadlag.sticky_hmm_lags
```

## Lags that depend on the season

When the lag is set by the calendar, it changes every step and repeats every cycle.
`phase_lag_table` estimates one association per (source phase, lag) across cycles;
draw it with `phase_links_from_table` and `plot_phase_links`. `phase_links_from_table`
reads column `k` of the table as lag `k`, so it needs a table run with the default
`min_lag=0`; for `min_lag > 0`, put `min_lag` columns of NaN in front first
(`np.hstack([np.full((tab.period, min_lag), np.nan), tab.corr])`, and the same for the
p-values). Remove the seasonal cycle
and any trend first. P-values come from shifting the whole effect series by whole
cycles (the same shift for every cell), so each series keeps its year-to-year
persistence; `pvalue_fwer` adjusts for all cells at once (single-step max of the
Fisher `z` statistic across cells). With `C` cycles the smallest attainable p-value is about `1 / C`.

On El Niño and all-India rainfall (1871-2016), every January-June -> June and
July-September -> September link survives the max-statistic adjustment (adjusted p
0.007-0.042). The data and the source-month to target-month figure follow the case
study of Cornanguer, Kaltenpoth and Vreeken, *Causal Discovery under Time-Varying
Delays* (STRETCH, NeurIPS 2026). See the [example notebook](../examples/lead_lag_profile).

## Plots

```{eval-rst}
.. autofunction:: causalts.plotting.plot_lag_path

.. autofunction:: causalts.plotting.plot_lag_probability

.. autofunction:: causalts.plotting.plot_phase_links

.. autofunction:: causalts.plotting.phase_links_from_lags

.. autofunction:: causalts.plotting.phase_links_from_table
```

`plot_phase_links` draws source phases (for example months) on top and the target
phases they feed below, each link an arrow whose width shows the source's share
(`arrows=False` draws plain lines). Build the matrix
from a lag path (`phase_links_from_lags`) or from a phase-lag table
(`phase_links_from_table`). `layout="ring"` places the phases around two rings
(sources outside, targets inside) and draws each link as an arrow that turns
clockwise by its lag modulo the period (a 12-month lag on monthly data looks like lag
0), so the cycle wraps around: a fan of arrows converging on one
phase is a calendar-gated lag. `scale="global"` sizes the links by their weight
(for example `|corr|`) instead of each source's share, and `cmap=` colors them by
it. `inner_radius=` sets how close the rings are, and the source and target
names go in the middle or, when they are too long, along the rings (`ring_labels=`). On data without a cycle, every phase gets the same arrows: an evenly rotated
pattern means the lag does not depend on the phase.

## Validation harness

Stress generators with known truth and a table of rejection rates with exact binomial
intervals (`rate_low`, `rate_high`). Pass `include_limitations=True` to also run the
generators where the predictive lag moves although the structural lag is fixed.

```python
from causalts.experimental.leadlag import run_validation_suite

run_validation_suite(n=2000, n_seeds=100, n_jobs=8)
```

Its defaults are not those of `lead_lag_profile`: each generator uses its own evidence
(`"pearson"`, or `"poly"` for the even-mechanism generators), 39 bootstrap draws and
`max_lag=8`. The instability calibration on the [validation](leadlag_validation.md)
page used `evidence="auto"`, 99 draws and `max_lag=6`; extra keyword arguments go to
`calibrate`, so `run_validation_suite(n=2000, n_seeds=100, evidence="auto", n_boot=99,
max_lag=6)` is the matching call (run it for `n=500` as well).

```{eval-rst}
.. autofunction:: causalts.experimental.leadlag.run_validation_suite

.. autofunction:: causalts.experimental.leadlag.calibrate
```

Results and the generator list: [validation](leadlag_validation.md).

## Limitations

- **Predictive, not physical.** The predictive lag moves when the target's own dynamics
  or the weights of several fixed lags change, and a lag between fluctuations of two
  series need not equal a physical travel time.
- **The whole-record lag was the most stable output in our checks.** The lag path, the instability
  score and the model-based baselines are exploratory; read committed stretches with
  the surface, not as an estimated delay trajectory.
- **Lag path.** It favors precision over coverage: in the validation it was right on
  95-98% of the steps it committed and rarely committed without an edge, but committed
  on only about half of the time. Its margins (3 and 2) are conservative
  defaults, not calibrated thresholds. On lags that switch every few dozen steps, an EM model with
  a per-step likelihood (STRETCH) was more accurate in our comparison (0.96 against 0.76
  of true-edge steps; see [validation](leadlag_validation.md)).
- **Instability score.** Conservative with the default `evidence="auto"`: on fixed
  lags it rejected far less often than its nominal level (prewhitened `"pearson"`, the
  default of the lower-level `lag_instability`, rejected up to 0.09 at 5%; see
  [validation](leadlag_validation.md)), and it misses a lag spread that changes around
  a fixed mean. Power to detect small departures grows with the record length, so read the size of
  the change too. The robust weights are held fixed in its bootstrap.
- **`robust=True`.** Huber weights also down-weight samples a real edge explains,
  which costs coverage on data without outliers. Normal scores change what
  `"pearson"` measures (a rank association) and are computed on the whole record,
  also for `cross_fit`.
- **Polynomial evidence** has more degrees of freedom and can chase outliers or local
  mean shifts; `lead_lag_profile` penalizes it by `0.5 q log n` per window, `q` the
  number of basis columns the window can identify (`degree` for a continuous cause,
  fewer for a binary or tied one; direct `lag_evidence` calls are unpenalized unless
  `penalized=True`).
- **Cross-fitting** does not correct for conditioning on other parents fitted on all
  the data, for the local association being fitted on the held-out outcomes (the score
  keeps a positive baseline on unrelated series, larger for `evidence="poly"`), for
  serial dependence between blocks, or for the choice of edge. It is not a predictive
  score or a test.
- **Baselines** are conditional on their fitted hyperparameters and are not tests; the
  HMM screen is not calibrated and does not update the `posterior`.
- **Phase-table p-values** assume the series are stationary under whole-cycle shifts
  (remove trends and breaks first), are not exact randomization p-values because
  shifts near the observed alignment are excluded, and are bounded below by about
  `1 / C` with `C` cycles. An incomplete final cycle is dropped.
