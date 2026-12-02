# Discovery API

## Inspection & recommendation

Measure a dataset's health and turn those facts into a discovery
configuration — the shared core behind `causal-ts inspect`. `discover_df` is
the in-memory twin of `causal-ts discover`, and the two `*_from_graph` helpers
turn a result array into the named edge list and diagnostics that
`discover --json` emits.

```{eval-rst}
.. autofunction:: causalts.inspection.inspect_df

.. autofunction:: causalts.inspection.recommend_config

.. autofunction:: causalts.inspection.discover_df

.. autofunction:: causalts.inspection.edges_from_graph

.. autofunction:: causalts.inspection.diagnostics_from_graph

.. autofunction:: causalts.utils.heteroskedasticity.check_variance_dependence
```

## Feature selection

Single-target discovery: recover the causal predictors of one variable. The
parent-only `cedar` and `fastpc` backends need O(d) tests instead of the O(d²)
of a full graph; the `cdnots` backend and Markov-blanket mode cost O(d²).

```{eval-rst}
.. autofunction:: causalts.feature_selection.select_features

.. autoclass:: causalts.feature_selection.FeatureSelectionResult
   :members:

.. autoclass:: causalts.feature_selection.Feature
   :members:
```

## Evaluation & stability

```{eval-rst}
.. autofunction:: causalts.utils.helpers.evaluate_graph

.. autofunction:: causalts.bootstrap.temporal_bootstrap
```

## Results

Every discovery result subclasses `CausalResult`: `.cg_tig` is a
`(d, d, max_lag + 1)` array (`(d + k, d + k, …)` with `k` C-node columns
appended last) where `cg_tig[cause, effect, lag]` marks
`cause(t - lag) → effect(t)`, and the DoWhy bridge methods (`estimate_effect`,
`fit_scm`, `counterfactual`, …) are available on every result.

```{eval-rst}
.. autoclass:: causalts.result.CausalResult
   :members:
   :show-inheritance:
```

## CDNOTS

```{eval-rst}
.. autofunction:: causalts.cdnots.phase3_utils.run_cdnots
```

## CDNOTS+

```{eval-rst}
.. autofunction:: causalts.cdnots.phase3_utils.run_cdnots_plus
```

## C basis & background knowledge

```{eval-rst}
.. autofunction:: causalts.cdnots.phase3_utils.make_c_array

.. autoclass:: causalts.cdnots.ancestral.AncestralKnowledge
   :members:

.. autofunction:: causalts.cdnots.phase3_utils.make_background_knowledge

.. autofunction:: causalts.cdnots.phase3_utils.build_pvalue_matrix
```

## CdnotsResult

```{eval-rst}
.. autoclass:: causalts.cdnots.result.CdnotsResult
   :members:
   :undoc-members:
   :show-inheritance:
```

## CEDAR

```{eval-rst}
.. autofunction:: causalts.cedar.discovery.run_cedar
```

```{eval-rst}
.. autoclass:: causalts.cedar.discovery.Cedar
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: causalts.cedar.result.CedarResult
   :members:
   :undoc-members:
   :show-inheritance:
```

## GRACE · REAP

```{eval-rst}
.. autofunction:: causalts.grace.runners.run_grace

.. autofunction:: causalts.grace.runners.run_reap

.. autoclass:: causalts.grace.result.GraceResult
   :members:
   :show-inheritance:

.. autofunction:: causalts.grace.gated_discovery.run_cdnots_gated

.. autofunction:: causalts.grace.gated_discovery.run_stability_selection

.. autofunction:: causalts.grace.gated_discovery.prepare_data

.. autofunction:: causalts.grace.shrink.shrink_parents

.. autofunction:: causalts.grace.grow.grow_candidates
```

## Score-based

LGES, TGES and GES search for the best-scoring (BIC) equivalence class on the lag-embedded
variables, with edges into the past forbidden. Lasso-VAR, VARLiNGAM and Granger causality
read edges off a fitted vector autoregression. All six are also reachable as
`causal-ts discover --algorithm lges` (and so on) and through `discover_df(algorithm=...)`.

```{eval-rst}
.. autofunction:: causalts.baselines.run_baseline

.. autoclass:: causalts.baselines.BaselineResult
   :members:
   :show-inheritance:

.. autofunction:: causalts.lges.lges_discovery

.. autofunction:: causalts.lges.tges_discovery

.. autofunction:: causalts.baselines.ges_discovery

.. autofunction:: causalts.baselines.lasso_var_discovery

.. autofunction:: causalts.baselines.varlingam_discovery

.. autofunction:: causalts.baselines.granger_discovery
```

## Regime discovery

Detect regimes (change points, hidden states, distribution shifts) and discover
a causal graph per regime. See the
[regime discovery notebook](../examples/regime_discovery.ipynb).

```{eval-rst}
.. autofunction:: causalts.regime.run_regime_discovery

.. autoclass:: causalts.regime.RegimeResult
   :members:

.. autoclass:: causalts.regime.RegimeConfig

.. autoclass:: causalts.regime.RegimeParams
```

Detectors (all subclass `causalts.regime.RegimeDetector`):
`PeltRegimeDetector`, `ChangePointRegimeDetector`, `CusumRegimeDetector`,
`HMMRegimeDetector`, `KSRegimeDetector`, `LeveneRegimeDetector`,
`QuantileRegimeDetector`, `SeasonalRegimeDetector`, `ColumnRegimeDetector`,
`EnsembleRegimeDetector`.

### Calendar regimes

`SeasonalRegimeDetector` assigns each row a regime from its date, so the frame
needs a `DatetimeIndex` (otherwise it raises `ValueError`). The labels depend on
`grouping`:

| `grouping` | Labels | Meaning |
| --- | --- | --- |
| `"season"` (default) | 0–3 | Dec–Feb, Mar–May, Jun–Aug, Sep–Nov |
| `"quarter"` | 0–3 | Q1–Q4 |
| `"month"` | 0–11 | January–December |

Set `RegimeConfig(n_regimes=...)` to the number of labels: `RegimeConfig`
defaults to `n_regimes=3`, which leaves out label 3 (Sep–Nov) for
`grouping="season"` and warns. Use `n_regimes=12` for `grouping="month"`.

```python
import numpy as np
import pandas as pd

from causalts import run_cedar
from causalts.ci_tests import ParCorrGPU
from causalts.regime import RegimeConfig, SeasonalRegimeDetector, run_regime_discovery

idx = pd.date_range("2020-01-01", periods=4 * 365, freq="D")
df = pd.DataFrame(
    np.random.default_rng(0).normal(size=(len(idx), 3)), columns=list("abc"), index=idx
)


def discovery_fn(seg, max_lag, alpha, **kw):
    # Forward the regime's alpha; a callback that ignores it uses Cedar's defaults.
    return run_cedar(
        seg,
        ParCorrGPU(np.zeros((2, 2)), device="cpu"),
        max_lag=max_lag,
        alpha_cond1=alpha,
        alpha_cond2=alpha,
    )


res = run_regime_discovery(
    df,
    discovery_fn,
    detector=SeasonalRegimeDetector(grouping="season"),
    config=RegimeConfig(n_regimes=4, regime_names=["DJF", "MAM", "JJA", "SON"]),
)
print(sorted(res.regime_graphs))  # [0, 1, 2, 3]
```

## Tigramite wrappers

Run PCMCI, PCMCI+ and LPCMCI with causal-ts CI tests and get the same result
objects. Requires `pip install causalts[tigramite]`.

```{eval-rst}
.. autofunction:: causalts.tigramite_discovery.run_pcmci

.. autofunction:: causalts.tigramite_discovery.run_pcmciplus

.. autofunction:: causalts.tigramite_discovery.run_lpcmci

.. autofunction:: causalts.tigramite_discovery.run_tigramite
```

`run_pcmci`, `run_pcmciplus` and `run_lpcmci` return a `(G_hat, info)` tuple
by default. With `return_result=True` they return a `TigramiteResult`
instead: a {class}`~causalts.result.CausalResult` with `.cg_tig`,
`.p_matrix`, `.val_matrix`, `.plot()` and `.to_marks()` (tigramite's own
marks, `o-o`, `x-x`, `o->` and `<->` included). It also has the DoWhy bridge
(`estimate_effect`, `fit_scm`, ...). Because `cg_tig` drops lag-0
`o-o`/`x-x` and `<->` links and renders `o->` as directed, `bridge_policy` defaults to `"refuse"`:
the bridge raises while unresolved marks remain. Set
`res.bridge_policy = "drop_unresolved"` to bridge without them.
`tetrad_filter()`, `pds_filter()` and `deconfound()` work on `cg_tig`; they
leave a lag-0 `o-o` (PCMCI+'s unorientable pair) untested and in the marks,
with a warning. PAG-specific marks (`o->`, `<-o`, `<->`, `x-x`, endpoint
conflicts such as `x->`) make them raise.

`run_tigramite_algorithm` runs them by name (`"pcmci"`, `"pcmciplus"`,
`"lpcmci"`) and returns a `TigramiteResult`. It is what
`discover_df(df, algorithm="pcmciplus")`, `run_algorithm` and
`causal-ts discover --algorithm` call (see the [CLI reference](../cli)). The
data must be complete, or pass `impute="var_em"` to fill it first (the result
then holds the filled data).

```{eval-rst}
.. autoclass:: causalts.tigramite_result.TigramiteResult
   :members: graph_raw
   :show-inheritance:

.. autofunction:: causalts.tigramite_result.run_tigramite_algorithm
```

## Missing values

`run_cdnots`, `run_cdnots_plus`, `run_cedar`, `run_pcmci` and `run_pcmciplus` (and `run_tigramite`
with `method="pcmci"` or `"pcmciplus"`) take the same `impute=` /
`impute_kwargs=` pair:

| `impute` | What it does | CDNOTS, CDNOTS+ | Cedar | PCMCI, PCMCI+ |
|---|---|---|---|---|
| `None` (default) | CDNOTS, CDNOTS+, Cedar: same as `"pairwise_complete"`. PCMCI: NaN raises `ValueError` listing the options | yes | yes | raises on NaN |
| `"pairwise_complete"` | each CI test drops the rows with a gap in its own variables and lags | yes | yes | yes (tigramite `missing_flag`, any CI test) |
| `"mi"` | `m` imputed copies (`mi_impute`, BVAR), every CI test pooled over them (`MIPooledCIT`): Rubin's rules for `ParCorrGPU` (`GCM` / `PCM` experimental); experimental pooled p-values (`"pooling": "auto"` picks D2 and warns, or `"licht_rubin"`) for KCI, SplitKCI, RCoT, CMIknn, RAFT, DFCIT, WGCM | yes | experimental (CI stages only) | yes (also tigramite `"parcorr"`, run as `ParCorrGPU`) |
| `"var_em"` | one VAR-EM fill before discovery | yes | yes | yes |
| `"causal_iterative"` | one fill from the discovered Markov blankets | yes | no | no |

Use per-test complete case for scattered gaps (about 10% or less), where it matches MI at a fraction of the cost. Use BVAR multiple imputation (`impute="mi"`) at heavy missingness (30% or more), with long gap blocks or deep lags, when a stationary VAR is a credible imputation model: in the release benchmark (40-60% missing, CDNOTS and PCMCI+, 50 seeds per setting) it beat complete case in 79 of 80 settings, by .02-.12 F1 for CDNOTS where complete case rarely ran out of rows (much of the larger PCMCI+ gain comes from complete case leaving queries untestable). Between 10% and 30% either is reasonable. For nonlinear tests pooled-p-value MI is experimental, and weak-overlap nonlinear MAR and MNAR remain unsupported; complete case is the safer choice there. The
missingness percentage alone is not the criterion: what matters is how many
rows each lagged CI query keeps, whether deletion is valid for it, and whether
the imputation model fits. `"mi"` assumes the gaps are missing at random (MAR)
and degrades when whether a value is missing depends on the value itself
(MNAR). Measured cost: about 14 times complete-case discovery at `m=10` on our
linear grid. In our nonlinear simulations it was 3-26 times with RaFT
and 12-65 times with RCoT, and 20-70 times for a single nonlinear query (imputation, cloning and `m` times the CI tests). For
every algorithm it works only with the CI tests it can pool: `ParCorrGPU` by
Rubin's rules, experimentally `GCM` and `PCM` (moment pooling; a nuisance fit
that fails on one copy makes the query untestable), and experimentally the
nonlinear tests below by their p-values. Other tests raise
`NotImplementedError`, even on complete data. CDNOTS+ pools every phase,
the MCI re-test, collider votes and add-back / veto included, each on copies
embedded at that phase's lags. Cedar uses the copies in its CI stages only: lag selection runs
on the observed data, so its uncertainty is not propagated, and Cedar + MI is
experimental.

**Untestable queries.** With gaps (`None`, `"pairwise_complete"`, `"mi"`), a CI
query that fails the shared sample-adequacy rule (fewer than the test's
`min_samples`, or fewer than `|Z| + 4`, complete rows; for `"mi"`, embedded
rows) or hits a numerical failure raises `CIUntestableError` instead of
answering `p = 1`. The engines abstain: CDNOTS, CDNOTS+ and PCMCI / PCMCI+ keep the
adjacency (an untested query never yields a separating set; CDNOTS+'s
add-back and veto leave the link as it is), Cedar skips that decision.

**CDNOTS+ reduced conditioning sets.** Each CI test deletes the rows
missing in its own columns (test-wise complete-case deletion). CDNOTS+
conditions on many lagged parents, so in every phase (skeleton, MCI, collider
votes, lag verification, add-back / veto) a query with too few complete rows
is retested on a smaller set. Nodes at the effect's lag and C columns are
never dropped, nor, in lag verification, the other lags under test. The rest
are dropped one at a time until the test answers, in tiers: first the cause's
shifted parents, then nodes neither endpoint ranks as a parent, then the
effect's parents. Within a tier the weakest goes first, by phase-1 strength (a
node's strongest link to either endpoint). During phase 1 only the current
target's strengths exist (the strength phase 1 currently ranks the effect's
parents by), so for a query between two variables the cause's shifted parents
are unranked and fall in the middle tier. This order is a heuristic that keeps the effect's parents, the main
deconfounding set, longest. In our simulations it beat dropping the fewest
nodes with the least strength. Only an
independence on the smaller set is used: it removes the link, and the set
tested becomes its p-value record. The separating set holds only its explicit
part, the variables inside the search's conditioning set. Under the causal
Markov and adjacency-faithfulness assumptions that rules out a direct edge
when the data are missing completely at random. When missingness depends on
observed values (MAR), deleting rows per test can hide separating sets and
leave extra edges. A dependence on the smaller set answers a different query,
since a dropped node can leave a confounding path open. It is treated like an
untestable query: the link stays, it updates no numeric strength (a parent
with no usable full answer yet is ranked last) and gives no p-value, and it
contributes an unknown collider vote. A collider is oriented only if every outcome of such
votes gives the same class. A query untestable even on the smallest set
abstains. Reduced answers are in `result.reduced_queries`, every query not
answered in full is in `result.ci_audit`, and
`result.impute_info["ci_outcomes"]` counts full, reduced-independent,
reduced-dependent, untestable and numerical-failure answers per phase (five
kinds read from the three-way `CIOutcome.status`, full / reduced / untestable,
and the level). In our
CDNOTS+ simulations at 40-60% missing, complete-case F1 was significantly higher
than with the previous behaviour (an untestable query read as
independence) in 23 of 24 cells. On linear data at `d=5` with 60% MCAR or
block gaps it over-connects (SHD block +3.6, MCAR +5.0), and MI did better there.
Because unknown collider votes leave a triple undecided, fewer lag-0 edges get
an arrowhead when many votes are unknown. On graphs with lag-0 edges at 40-60%
missing, complete case oriented almost none (orientation recall 0-0.12) and MI
oriented far more (0.12-0.87).

The untestable queries are in `result.untested_queries` (`info[...]` for PCMCI)
and counted in `result.impute_info`, which for `"mi"` also holds the resolved
settings (`m`, `seed`, `n_lags`, `n_sweeps`, `ridge`), the resolved pooling
rule and the stationarity-draw counts. On complete data nothing changes.

Nonlinear CI tests (experimental). `KCIGPU`, `SplitKCIGPU`, `RCOTGPU`,
`CMIKNN`, `RAFTCI`, `DFCITGPU` and `WGCM` expose no estimate with a known
variance, so their `m` p-values are pooled instead: by D2 (Li, Meng,
Raghunathan & Rubin 1991), which `"pooling": "auto"` selects, or, by name,
`"licht_rubin"` (z-transform the p-values, then Rubin's rules; Licht 2010).
Neither rule has a validity theorem for these statistics, so their
calibration is empirical only, and a pooled p-value is only as good as the
imputation model. `"auto"` keeps D2 for these tests but is not silent: every
wrapper emits an `ExperimentalMIPoolingWarning` (shown on every call) and the
resolved rule is recorded in `impute_info["mi"]["pooling"]` and the CLI's
`summary.json`. The evidence for D2 is RaFT / RCoT discovery simulations only
(PCMCI+ and CDNOTS, where D2 was never worse than Licht-Rubin and gave fewer
spurious lag-0 edges); the other five tests have single-test checks only.
Compare D2 with `"licht_rubin"` as a sensitivity analysis rather than relying
on one rule.

```python
run_cdnots(df, RCOTGPU(...), impute="mi", impute_kwargs={"m": 20})  # BVAR, D2 (warns)
```

When it helps. In the developmental simulations MI beat complete case for
nonlinear discovery mainly where deletion discards many rows (high MCAR rates,
heavy MAR / block gaps), tied at low rates, and lost slightly for purely
nonlinear links under some block / MAR settings. Those runs used a
complete-case comparator that read untestable queries as independence. A
rerun through the shipped path (40-60% gaps, 50 paired seeds per cell) kept
the result at high rates: MI raised F1 by .10-.57 for PCMCI+ with RaFT / RCoT
and by .02-.18 for CDNOTS with RaFT (a tie in one of 16 cells). Part of that
gap is complete case abstaining on many queries and keeping those links.
For RCoT and CMIknn `"m": 20` gave more power than 10.

Limits.

- *Nonlinear MAR with weak overlap depends on extrapolation.* When the
  dependence is nonlinear and the gaps concentrate where the conditioning
  variable is rarely observed, every imputer extrapolates, and in finite samples
  the result depends on how the relation behaves beyond the observed data,
  which the data barely constrain. (Under MAR the full-data law is still
  identified while every observation probability is positive; it is not
  identified where that probability is zero.) In single-test checks (X ⫫ Y | Z with gaps in Z, T = 500, 40%
  missing, 300-500 null draws per cell, gaps driven by an observed variable),
  the VAR imputer with D2 rejected a true independence 17-64% of the time at
  5% (42-88% at T = 1000). Spline, forest,
  donor and ensemble imputers each held size only for the tail shape they
  build in (linear, saturating or expanding), and overlap diagnostics did not
  flag the failures. Complete case stayed calibrated wherever deletion is
  structurally valid for the query; where it is not (for example, gaps driven
  by the product of the two tested variables) it failed too.
- Some kernel tests over-reject even on complete AR(1) data (size about
  .09-.11 for KCI, .10-.12 for RCoT, .11-.14 for DFCIT, .12 for WGCM), so a
  pooled size near .05 can be two errors cancelling.
- Supported regime: continuous, roughly stationary series, MCAR or MAR gaps,
  smooth additive relations and modest `d` (under about 20). Nothing is
  guaranteed for long gaps, interactions, heteroscedasticity,
  near-deterministic links, MNAR or discrete data.

Spline imputer (experimental, standalone only). `mi_impute(df,
model="spline")` imputes with Bayesian natural splines (the lag-0 order of its
equations is `order=`); it warns with `ExperimentalImputationWarning` and is
not a discovery option (`impute_kwargs` takes no `model` / `order`). Its
equations include contemporaneous (lag-0) spline terms, and these inject
spurious contemporaneous dependence: in the discovery simulations it gave
.3-.6 more false lag-0 edges per graph than the VAR imputer and never a
clearly better F1 with PCMCI+. For single tests it held size better than the
VAR imputer under nonlinear MAR with moderate overlap, but not with weak
overlap and a saturating or expanding tail. It costs about 10x the VAR imputer,
grows with `d^2 T`, and has no stationarity restriction. Related work: Liu &
Raftery (2025), "Multiple imputation of hierarchical nonlinear time series data
with an application to school enrollment data", *Annals of Applied Statistics*
19(3):2457-2489, uses smoothing splines for nonlinear time-series MI.

How `"mi"` works. `mi_impute` fits a Bayesian VAR(`n_lags`) by block-Gibbs
data augmentation: each copy is an independent chain that alternates a joint
draw of all missing cells given the VAR parameters (a simulation smoother)
with a draw of the parameters from their posterior given the completed series.
Each missing cell gets one value per copy, and the parameter draws carry the
model uncertainty into the copies. The innovation covariance has a proper
inverse-Wishart prior (worth about one equation, centred on a regularized
pairwise residual covariance estimated from the observed cells), so a
correlation that the gap pattern carries no information about stays near its
prior instead of drifting to +-1; the lag and `exog` coefficients have a ridge
prior, and the intercept a weak proper normal prior. The parameter draws are restricted to stationary VARs: unit-root or
explosive series are outside the model and should be differenced, or given a
trend basis as `exog`. Rows after the last observed one are simulated forward
from the VAR. The chain runs a fixed `n_sweeps` Gibbs sweeps (50) from a
dispersed start. In several selected AR and long-gap checks, summary
distributions stabilized quickly. Convergence is not diagnosed at runtime;
disconnected or weakly identified gap patterns can mix much more slowly.
With `include_C=True` (CDNOTS, Cedar) the C basis enters every VAR equation,
so tests that condition on C see draws that respect it. `n_lags` defaults to
the algorithm's maximum tested lag exactly (`max_lag=0` gives a VAR(0); pass
`n_lags` to use serial information). The model has *direct* lag terms only up
to `n_lags`, so a direct effect at a deeper lag is imputed as absent (the VAR
still carries indirect dependence at every lag); a lower `n_lags` therefore
raises unless `allow_short_imputation_lag=True`. `ridge` (1.0) is the prior
precision of the standardised lag and `exog` coefficients. `ParCorrGPU` is pooled on Fisher z with Barnard-Rubin
degrees of freedom; `GCM` and `PCM` on their mean residual product and its
standard error. Every copy must give a valid answer; a query untestable on
any copy is untestable as a whole (no survivor pooling). On complete data
`"mi"` warns and gives the same result as `None`. CDNOTS and CDNOTS+ raise for columns it detects as discrete (pass
`discrete_cols=[]` to impute them as continuous); Cedar and PCMCI do not
detect discrete columns, so integer-coded data are imputed as continuous
there.

The
single fills treat imputed values as observed, which can inflate false
positives: on a conditional-independence null with gaps in the conditioning
variable, single fills (VAR-EM, mean, forward fill) rejected in 19% to 100% of
draws at a nominal 5%, while complete case stayed near 5% (deletion is
structurally valid in that null; it is not in general). The
[missing values notebook](../examples/missing_values) compares the options.

## Algorithm registry

Register your own algorithm so `run_algorithm` (and, through the
`causalts.algorithms` entry point, `causal-ts discover --algorithm`) can run it.
See the [custom algorithm notebook](../examples/custom_algorithm.ipynb).

```{eval-rst}
.. autofunction:: causalts.algorithms.register_algorithm

.. autofunction:: causalts.algorithms.list_algorithms

.. autofunction:: causalts.algorithms.run_algorithm
```

## Legacy

`cdnots_discovery` is kept for backward compatibility; prefer
:func:`~causalts.cdnots.phase3_utils.run_cdnots`, which returns a `CdnotsResult`.

```{eval-rst}
.. autofunction:: causalts.cdnots.phase3_utils.cdnots_discovery
```
