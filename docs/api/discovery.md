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

### HTML report

`result.report(path, df=None, title=None, settings=None, interactive=False,
preview=False)` writes a one-file HTML report: run settings, a data summary
when `df` is given (the index span and `describe()` per numeric column,
aggregates only; `preview=True` adds the first and last 5 rows, which puts raw
values in the file), the {func}`~causalts.inspection.inspect_df` data-health
facts,
the graph from `result.plot()`, an edge table read from `result.to_marks()`
(one row per adjacency) and a p-value histogram when the result holds p-values
(REAP's `edge_pvalue`, compared with `shrink_alpha`; CEDAR's Cond1 p-values,
compared with `alpha_cond1`). The algorithm is read from `result.algorithm`
(the CLI's `--algorithm` name), the CI test from a tigramite result's
`info["ci_test"]` and the C preset from a CDNOTS result's `c_node_names`.
Results do not all record their CI test, C preset or runtime; pass them as
`settings={"ci_test": "parcorr", ...}` or they show as "not recorded". The
CLI equivalent is `causal-ts discover --report`, which fills those settings
from its options.

The page is static by default (no JavaScript). `interactive=` also embeds the
{func}`~causalts.plotting.interactive.plot_interactive` viewer of the result
below the static figure: `"offline"` (or `True`) inlines Cytoscape.js, so the
report stays one file that opens without a network (the pinned build is
downloaded once and cached; a `RuntimeError` says how to pass a local copy
when that fails, and nothing is written); `"cdn"` loads it from the pinned CDN
build when the page is opened; a path to a local `cytoscape.min.js` inlines
that file.

```python
result = run_cdnots(df=df, indep_test=ci, num_lags=2, return_pvals=True)
result.report("run.html", df=df, settings={"ci_test": "parcorr"})
result.report("run_interactive.html", df=df, interactive="offline")
```

```{eval-rst}
.. automodule:: causalts.report
   :members: write_report, report_edges
```

### Explaining an edge

`result.explain_edge(source, target, lag=None)` says why an edge is in or out of
the graph and why it points the way it does. `source` and `target` are names or
indices (C nodes by their labels, e.g. `"C_lin"`); `lag=None` explains every lag
of the pair. It reads what discovery recorded and runs no test.

```python
res = run_cdnots(df, ci_test, num_lags=2, return_pvals=True)
print(res.explain_edge("X", "W", 0))
# X -/- W  [CDNOTS]
#   absent: removed by a CI test in the skeleton phase: X and W independent given {Z}
#     test: independent given {Z}, p=... > alpha=0.05 (ParCorr, skeleton)
print(res.explain_edge("Z", "W", 0))
# Z --> W  [CDNOTS]
#   present: dependent in all ... recorded CI test(s)
#   oriented [Meek R1]: Meek R1: X -> Z - W with X, W non-adjacent, so Z -> W ...
```

The returned `EdgeExplanation` (a list of them for `lag=None`) also holds the raw
fields: `present`, `mark`, `removal` (the stage and, when recorded, the removing
test: conditioning set, p-value, alpha, CI test, phase), `evidence` (the weakest
and strongest dependence among the tested sets, or why the edge was kept without
a test) and `orientation` (the step that set the direction: time order, C node,
knowledge, a collider with its third variable, separating set and majority
vote, a Meek rule with its witness, the C-node rule with its score, LiNGAM, or
why the edge stayed unoriented: an ambiguous triple, a Meek conflict, the C-node
step abstaining, or plain Markov equivalence).

- **CDNOTS / CDNOTS+**: fully supported. Each stage records which pairs it
  changed (a cheap comparison of the graph, no extra tests). Test p-values are
  kept only with `return_pvals=True`; without them a removed edge is explained by
  its recorded separating set. `skeleton_early_stop=True` leaves the records
  incomplete. Results built with an older version get a partial explanation.
- **Cedar**: an absent edge is explained by lag selection, the Cond1 / Cond2
  test that rejected that lag, MCI pruning, or "never tested at this lag" (not a
  lag-selection candidate, or an earlier lag was accepted first); an edge kept
  only by `require_edge(..., quantifier="any")` is reported as kept by
  knowledge. Cedar now stores these per-lag outcomes (`lag_tests`,
  `mci_removed`). Cedar has no orientation step: lagged edges follow time and a
  lag-0 edge points to the target whose search accepted it.
- Other results raise `NotImplementedError`.

The CLI prints the same text: `causal-ts discover data.csv --explain "X->Y@1"`.

## CDNOTS

```{eval-rst}
.. autofunction:: causalts.cdnots.phase3_utils.run_cdnots
```

## CDNOTS+

```{eval-rst}
.. autofunction:: causalts.cdnots.phase3_utils.run_cdnots_plus
```

## Background knowledge

Pass a `CausalKnowledge` as `knowledge=`. It is the one documented way to give
constraints, and each algorithm that accepts it either enforces every edge constraint
or raises (ancestor constraints: see below). It holds three kinds of constraint:

- **A direct link at given lags**: `forbid_edge(cause, effect, lags=...)` and
  `require_edge(cause, effect, lags=...)`. `forbid_edge("a", "b", lags=1)` rules out
  `a(t-1) → b(t)`; `lags=None` means every searched lag.
- **A link at some lag in a range**: `require_edge(cause, effect, lags=range(1, 4))`.
  With `quantifier="any"` (the default) the algorithm keeps one lag of the range,
  chosen by its tests or score; with `quantifier="all"` it keeps every lag, which is
  the same as requiring each lag.
- **An ancestor** (a directed path of any length): `require_ancestor(a, d)` and
  `forbid_ancestor(a, d)`.

`exogenous`, `sink` and `tiers` are shorthands that compile to `forbid_edge` calls
(see below). `add_forbidden_edge` / `add_required_edge` are deprecated and will be removed in
0.31. The [background knowledge notebook](../examples/background_knowledge) shows
every kind, the audit and the GRACE / REAP support.

A forbidden lag-0 direction is ruled out in the returned graph, not left as an
unoriented pair that still allows it: CDNOTS / CDNOTS+ orient the pair the allowed
way, or remove the adjacency when that direction would close a directed cycle or
complete a forbidden-ancestor path. Removed adjacencies are listed in
`result.knowledge_dropped`, with a warning.

The snippets in this section share this toy data, in which rain drives the river
two steps later and the river drives the flow one step later:

```python
import numpy as np
import pandas as pd

from causalts import CausalKnowledge, run_cdnots_plus, run_cedar
from causalts.ci_tests import ParCorr

rng = np.random.default_rng(0)
T = 500
rain, river, flow = rng.normal(size=T), np.zeros(T), np.zeros(T)
for t in range(2, T):
    river[t] = 0.6 * rain[t - 2] + 0.3 * river[t - 1] + rng.normal()
    flow[t] = 0.7 * river[t - 1] + rng.normal()
df = pd.DataFrame({"rain": rain, "river": river, "flow": flow})
ci_test = ParCorr(np.zeros((2, 2)), device="cpu")
```

```python
kn = (
    CausalKnowledge()
    .require_edge("rain", "river", lags=range(1, 4))  # at some lag in 1-3
    .forbid_edge("river", "rain")                      # at no lag
)
result = run_cdnots_plus(df, ci_test, num_lags=4, knowledge=kn)
result.knowledge_unsupported  # required lags kept without support in the data
result.knowledge_dropped      # lag-0 adjacencies the knowledge removed
result.knowledge_plan         # the compiled constraints the run enforced
```

| Constraint | Cedar | CDNOTS / CDNOTS+ | PCMCI / PCMCI+ | LGES / TGES / GES | GRACE / REAP | LPCMCI / J-PCMCI+ / RPCMCI | LASSO-VAR / Granger / VARLiNGAM |
|---|---|---|---|---|---|---|---|
| `forbid_edge`, `require_edge` at fixed lags | yes | yes | yes | yes | yes | no | no |
| `require_edge(..., quantifier="any")` over a range | yes | yes | yes | yes | no | no | no |
| `add_forbidden_edge`, `add_required_edge` (deprecated) | yes | yes | yes | yes | yes | no | no |
| `require_ancestor`, `forbid_ancestor` | no | yes | no | no | no | no | no |

Each algorithm checks the constraint kinds against this table before running and
raises `NotImplementedError` for any it does not enforce (the table is generated from
`causalts.knowledge_support.SUPPORTS`). A `quantifier="all"` range counts as fixed
lags, and `exogenous` / `sink` / `tiers` as `forbid_edge`. LGES enforces edge
knowledge in its fast engine.
GRACE and REAP enforce fixed-lag edge knowledge at every stage: forbidden edges are
never candidates (their gates stay closed and the grow rounds skip them), and required
edges join the candidates and are never pruned (their gates are pinned open, and no
cutoff, backward elimination or effect floor removes them). A required lag-0 edge needs
a run that models lag 0 (`include_instantaneous=True` for GRACE,
`contemporaneous=True` for REAP). GRACE-SS (`run_stability_selection`) does not take
`knowledge=`.
Edge constraints are always enforced; CDNOTS enforces ancestor constraints where it
can and lists any it cannot meet in `result.ancestral_violations`, with a warning.
Some combinations a supported kind cannot express raise `ValueError` before the run:
a required edge outside the searched lags or backwards in time, a fixed required lag
outside a `quantifier="any"` range of the same pair, required lag-0 edges that form a
directed cycle, duplicate column names, a one-direction lag-0 forbid in
PCMCI (which leaves lag-0 links unoriented; `forbid_edge(..., lags=None)` includes lag
0, so pass `lags=range(1, tau_max + 1)` or use PCMCI+), and in Cedar with `target_var`
a `quantifier="any"` range whose effect is not the target.

Each run compiles the knowledge once, for its variables and searched lags, with
`CausalKnowledge.compile`: the resulting `ConstraintPlan` (frozen) holds the forbidden
and required `(cause, effect, lag)` cells, the `quantifier="any"` groups, the ancestor
pairs and, for each cell, the calls that produced it. It is stored as
`result.knowledge_plan` (`info["knowledge_plan"]` for the tuple-returning PCMCI(+) and
LGES / TGES / GES) as a record of the constraints the run was given. Lags passed to
`compile`, `forbid_edge` and `require_edge` must be integers >= 0 (NumPy integers
included); a bool, a float (even `1.0`), a string, a negative lag or an empty lag
domain raises. To check knowledge before a run, call `kn.compile(var_names, lags)`:
`CausalKnowledge.validate()` checks only the legacy `add_*_edge` and ancestor
constraints.

`exogenous`, `sink` and `tiers` are shorthand for `forbid_edge` calls (constraint kind
`lag_edge`), expanded once the variable names are known (an unknown name raises
then), so they are accepted exactly where `forbid_edge` is. Self-lags
(autoregression) always stay allowed. Their lag-0 part forbids one direction only, and
plain PCMCI does not orient lag-0 links, so with `tau_min=0` PCMCI raises for them, as
for a one-way lag-0 `forbid_edge`. Use PCMCI+ to enforce them, or run PCMCI with
`tau_min=1`, which keeps only their lagged part (so
`tiers(..., contemporaneous_only=True)` then constrains nothing).

- `exogenous("x", ...)`: no edge into each variable from any other one, at any lag.
- `sink("y", ...)`: no edge out of each variable into any other one.
- `tiers([["a"], ["b", "c"], ["d"]])`: no edge from a later tier into an earlier one,
  at any lag (`contemporaneous_only=True`: lag 0 only). Edges within a tier are free;
  a variable in two tiers raises. Repeated `tiers()` calls build one order, chained
  across calls (`[[a], [b]]` then `[[b], [c]]` also forbids `c → a`); a call that
  contradicts it (a reversed pair, or a cycle) raises.
- `allowed_lags([1, 5, 10])`: lagged edges between different variables exist only
  at these lags; every other lag ≥ 1 is forbidden for every ordered pair `X != Y`.
  Self-lags and lag 0 are not touched. A lag above the run's `max_lag` raises, a
  required edge at an excluded lag is a conflict and raises, and a second call keeps
  only the lags both allow. CDNOTS / CDNOTS+ also take it as `allowed_lags=` (with
  `num_lags` defaulting to its largest lag); the CLI as `--allowed-lags`.

`allowed_lags` replaces the removed `lag_list` (pass it by keyword: a list in
`lag_list`'s old positional slot raises). The search window is always the
contiguous `0..max_lag`: every intermediate time slice stays in the window and in
the conditioning sets, so `allowed_lags` states that the excluded direct edges do
not exist; it is not a speed option (excluded pairs are dropped before the
adjacency tests, but the window and the conditioning sets are the full ones, so it
costs about what the full window costs). To only *show* some lags, search them
all and filter the output. `cg_tig`, `to_marks()` and the p-value matrix are always
`(d, d, max_lag + 1)`, indexed by real lag; `result.search_domain_mask` (same shape)
is False where `allowed_lags`, other knowledge, time order or the algorithm's own
settings (`searched_mask`) excluded a cell, and the p-values there are NaN (CDNOTS /
CDNOTS+ `pvalue_matrix`, Cedar `pvalue_matrix`, PCMCI / PCMCI+ `p_matrix`, and the
CLI's `pvalues.npy`). At lag 0 that is per adjacency for CDNOTS, CDNOTS+ and
PCMCI+, which test a lag-0 pair once: a one-way forbid (`exogenous`, `sink`,
`tiers`, a lag-0 `forbid_edge`) only orients the tested pair, so its p-value stays
in both directions and only a pair forbidden both ways is NaN; Cedar tests each
direction on its own and NaNs the forbidden one. `result.allowed_lags` records
the lags. The single-lag effect
methods (`estimate_effect`, `refute_effect`, ...) and `causal-ts dowhy effect` warn
at a `treatment_lag` whose direct edge was excluded: the estimate is still returned,
computed under the constrained graph, where the total effect can only flow
through indirect paths (e.g. with `allowed_lags=[1]`, `X(t-2) -> X(t-1) -> Y(t)`).
It is valid only if the exclusion prior is right and the usual identification
assumptions hold. And
`evaluate_graph(..., search_domain_mask=...)` scores only
the searched cells (report it next to the full-axis score, where a true edge at an
excluded lag is a miss).

In the `ConstraintPlan`, a cell from a shorthand names its call (e.g.
`tiers([['a'], ['b']])`); a cell implied by chained `tiers()` calls names every call
on the chain.

```python
kn = CausalKnowledge().exogenous("weather").tiers([["supply"], ["price", "demand"]])
```

Lower-level arguments remain for raw backend formats: `background_knowledge=`
(a `BackgroundKnowledge` over CDNOTS window nodes, causal-learn's or the copy in `causalts._graph`) and
`link_assumptions=` (tigramite's format, for PCMCI / PCMCI+). Passing
`background_knowledge=` with edge constraints in `knowledge=` raises (ancestor-only
knowledge can be combined with it); `link_assumptions=` cannot be combined with
`knowledge=`. Deprecated, to be removed in 0.31: Cedar's `forbidden=` / `required=` lists and
`add_forbidden_edge` / `add_required_edge` (use `forbid_edge` / `require_edge` with
`lags=cause_lag - effect_lag`; the deprecation warning names the exact call). `AncestralKnowledge` is the earlier name of
`CausalKnowledge`.

### Checking a result against knowledge

`result.check_knowledge(kn)` audits any finished result (CDNOTS(+), Cedar, PCMCI
family, LGES, GRACE, LUCID, ...) against every constraint kind, whether or not the
algorithm enforced it. It changes nothing. Each constraint lands in one of four
lists: `satisfied` (the graph agrees with it), `violated` (the graph contradicts
it), `unresolved` (the graph cannot decide it, e.g. the link is an unoriented `o-o`
or the CI test could not be run there) or `not_evaluated` (none of its cells was
searched). `check.ok` means every constraint is satisfied; `check.no_violations`
only that none is violated. The rules in detail follow.

`check_knowledge(kn)` compiles the
knowledge you pass fresh, once, with `CausalKnowledge.compile`, against the result's
observed names and its reconstructed search window. It does not read
`result.knowledge_plan`, which stays the exact record of what the run received, so
the audit reproduces the run's constraints only when you pass the same knowledge.
Being compiled the way the algorithms compile it, it raises where they do
(unknown or duplicate names, a lag both required and forbidden, a required lag-0
cycle, ...), and each call is reported under its plan label. It is compiled over the
result's lags plus every lag you name, so these errors are raised even outside the
result's window, while a `lags=None` call still means every lag of the result's
window (`compile(..., default_lags=...)`); cells outside the window are then
`not_evaluated`. Nodes the algorithm generated itself (Cedar's time-index C nodes,
`C_lin` etc., listed in `result.internal_var_names`) are left out of the names the
knowledge is compiled over, as the run left them out: no constraint expands onto
them, and one that names them raises (Cedar rejects it too, and refuses an observed
column named like one of its C nodes). Their edges still count as paths for ancestor constraints; their unsearched cells do not (nothing causes a C node, and its lag-0 row stands for every lag). Each
constraint lands in
`satisfied`, `violated`, `unresolved` or
`not_evaluated`, with the offending lags. The graph is read from `to_marks()`: `-->`
is an edge, an empty cell or an arrowhead at the cause is none, and an unoriented or
conflicting link (`o-o`, `x-x`, `o->`) leaves a constraint that turns on it
unresolved, whether it requires or forbids the edge.

An empty cell counts as absent only if the algorithm searched it. Results record
their search domain per cell in `result.searched_mask` (Cedar: `target_var`,
`include_lag0`, C rows at lag 0; PCMCI(+): `tau_min` and your own
`link_assumptions`). Without a mask, an empty cell counts as searched only when
the result class sets `searches_full_window = True` (CDNOTS(+)); otherwise it is
not searched. Knowledge never narrows the domain: a cell that `knowledge=` (or
CDNOTS's raw `background_knowledge`, which is what `knowledge=` compiles to)
forbids counts as searched. Only the engine's own search settings, such as
tigramite's `link_assumptions`, narrow it. A cell whose CI query could not be run (too few complete rows, a
numerical failure; `result.untestable_mask`, from Cedar's and CDNOTS's
`untested_queries` and PCMCI(+)'s `untested_links`; for GRACE / REAP, a forbidden cell
whose test would have been undefined, e.g. a constant cause, and the contemporaneous
step's untestable lag-0 pairs) is `unresolved`, "untestable",
never satisfied or violated, whatever its mark: an edge kept there stands only
because the test abstained, so a forbidden one is unresolved, not violated. Gate on
`check.ok`, not `check.no_violations`, to catch it. A constraint is
`not_evaluated` when none of its cells was searched, and `unresolved` when only some
were; reasons say "searched and absent" or "not searched". Constraints are expanded
as written, so `forbid_edge(a, b)` on a Cedar run without `include_lag0` is
unresolved at lag 0. A `require_edge(..., quantifier="any")` range also forbids the
pair at the lags outside it, as the algorithms enforce. Ancestors are directed paths
in the summary graph (any lags, self-loops ignored); a path through unsearched cells
leaves them unresolved, so on a run that did not search lag 0 only a definite path
decides them. Legacy `add_*_edge` constraints use the
relative lag `cause_lag - effect_lag`.

Here the knowledge wrongly forbids `rain → river`, which the data shows at lag 2,
so the check reports it as violated and `check.ok` is `False`:

```python
kn = CausalKnowledge().forbid_edge("rain", "river").require_ancestor("rain", "flow")
check = run_cedar(df, ci_test, 4, include_lag0=True).check_knowledge(kn)
check.ok          # False: one constraint is violated (True only if all are satisfied)
check.violated    # [ConstraintCheck(constraint="forbid_edge('rain', 'river', lags=None)", lags=(2,), detail='edge present')]
print(check.summary())
# KnowledgeCheck(ok=False, satisfied=1, violated=1, unresolved=0, not_evaluated=0)
#   violated: forbid_edge('rain', 'river', lags=None) at lags [2]: edge present
#   satisfied: require_ancestor('rain', 'flow'): directed path
```

## C basis & knowledge API

```{eval-rst}
.. autofunction:: causalts.cdnots.phase3_utils.make_c_array

.. autoclass:: causalts.cdnots.ancestral.CausalKnowledge
   :members:

.. autoclass:: causalts.knowledge_check.KnowledgeCheck
   :members:

.. autoclass:: causalts.knowledge_check.ConstraintCheck

.. autofunction:: causalts.knowledge_check.edge_status

.. autoclass:: causalts.cdnots.ancestral.ConstraintPlan
   :members:

.. autoclass:: causalts.cdnots.ancestral.ConstraintSource
   :members: label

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

## Score-based and VAR baselines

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
[regime discovery notebook](../examples/regime_discovery).

```{eval-rst}
.. autofunction:: causalts.regime.run_regime_discovery

.. autoclass:: causalts.regime.RegimeResult
   :members:

.. autoclass:: causalts.regime.RegimeConfig

.. autoclass:: causalts.regime.RegimeParams
```

Detectors follow the `causalts.regime.RegimeDetector` protocol: an `assign(df)`
method returning one integer label per row. They do not subclass it, so any
object with that method works. In
`QuantileRegimeDetector` and `ColumnRegimeDetector`, a row whose indicator is
missing gets `causalts.regime.REGIME_UNASSIGNED` (-1). `ChangePointRegimeDetector`
never returns -1: it back-fills missing indicator values, including interior
gaps, and gives rows after the last defined value the top regime.

```{eval-rst}
.. autoclass:: causalts.regime.RegimeDetector
   :members: assign

.. autoclass:: causalts.regime.QuantileRegimeDetector

.. autoclass:: causalts.regime.ColumnRegimeDetector

.. autoclass:: causalts.regime.SeasonalRegimeDetector

.. autoclass:: causalts.regime.ChangePointRegimeDetector

.. autoclass:: causalts.regime.PeltRegimeDetector

.. autoclass:: causalts.regime.CusumRegimeDetector

.. autoclass:: causalts.regime.KSRegimeDetector

.. autoclass:: causalts.regime.LeveneRegimeDetector

.. autoclass:: causalts.regime.HMMRegimeDetector

.. autoclass:: causalts.regime.EnsembleRegimeDetector
```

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
from causalts.ci_tests import ParCorr
from causalts.regime import RegimeConfig, SeasonalRegimeDetector, run_regime_discovery

idx = pd.date_range("2020-01-01", periods=4 * 365, freq="D")
df = pd.DataFrame(
    np.random.default_rng(0).normal(size=(len(idx), 3)), columns=list("abc"), index=idx
)


def discovery_fn(seg, max_lag, alpha, **kw):
    # Forward the regime's alpha; a callback that ignores it uses Cedar's defaults.
    return run_cedar(
        seg,
        ParCorr(np.zeros((2, 2)), device="cpu"),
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
objects. Requires `pip install "causalts[tigramite]"`.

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
`tetrad_filter()`, `pds_filter()` and `deconfound()` treat a lag-0 `o-o`
(PCMCI+'s unorientable pair) as for a CDNOTS CPDAG: they warn that it is
neither tested nor removed, and keep it. PAG-specific marks (`o->`, `<-o`,
`<->`, `x-x`, endpoint conflicts such as `x->`) make them raise. The bridge
and the filters fit models on the result's data, so they need it complete:
after `impute="pairwise_complete"` or `"mi"` (which keep the gaps) they raise;
`run_tigramite_algorithm` / `discover_df` with `impute="var_em"` store the
filled data.

`run_tigramite_algorithm` runs them by name (`"pcmci"`, `"pcmciplus"`,
`"lpcmci"`) and returns a `TigramiteResult`. It is what
`discover_df(df, algorithm="pcmciplus")`, `run_algorithm` and
`causal-ts discover --algorithm` call (see the [CLI reference](../cli)).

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
| `"mi"` | `m` imputed copies (`mi_impute`, BVAR), every CI test pooled over them (`MIPooledCIT`): Rubin's rules for `ParCorr` (`GCM` / `PCM` experimental); experimental pooled p-values (`"pooling": "auto"` picks D2 and warns, or `"licht_rubin"`) for KCI, SplitKCI, RCoT, CMIknn, RAFT, DFCIT, WGCM | yes | experimental (CI stages only) | yes (also tigramite's ParCorr, `"tigramite:parcorr"`, run as `ParCorr`) |
| `"var_em"` | one VAR-EM fill before discovery | yes | yes | yes |
| `"causal_iterative"` | one fill from the discovered Markov blankets | yes | no | no |

Use per-test complete case for scattered gaps (about 10% or less), where it matches MI at a fraction of the cost. Use BVAR multiple imputation (`impute="mi"`) at heavy missingness (30% or more), with long gap blocks or deep lags, when a stationary VAR is a credible imputation model: in the release benchmark (40-60% missing, CDNOTS and PCMCI+, 50 seeds per setting) it beat complete case in 79 of 80 settings, by .02-.12 F1 for CDNOTS where complete case rarely ran out of rows (much of the larger PCMCI+ gain comes from complete case leaving queries untestable). Between 10% and 30% either is reasonable. For nonlinear tests pooled-p-value MI is experimental, and weak-overlap nonlinear MAR and MNAR remain unsupported; complete case is the safer choice there. The
missingness percentage alone is not the criterion: what matters is how many
rows each lagged CI query keeps, whether deletion is valid for it, and whether
the imputation model fits. `"mi"` assumes the gaps are missing at random (MAR)
and degrades when whether a value is missing depends on the value itself
(MNAR). Measured cost: about 14 times complete-case discovery at `m=10` on our
linear grid. In the release-gate nonlinear runs it was 3-26 times with RaFT
and 12-65 times with RCoT, and 20-70 times for a single nonlinear query (imputation, cloning and `m` times the CI tests). For
every algorithm it works only with the CI tests it can pool: `ParCorr` by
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
deconfounding set, longest. In the release gate it beat dropping the fewest
nodes with the least strength. Only an
independence on the smaller set is used: it removes the link, and the set
tested becomes its p-value record. The separating set holds only its explicit
part, the variables inside the search's conditioning set: C columns that
`c_condition` adds implicitly are in the p-value record and `result.ci_audit`,
not in the separating set. Under the causal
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
and the level). In the
CDNOTS+ release gate at 40-60% missing, complete-case F1 was significantly higher
than the last release in 23 of 24 cells. On linear data at `d=5` with 60% MCAR or
block gaps it over-connects (SHD block +3.6, MCAR +5.0), and MI did better there.
Because unknown collider votes leave a triple undecided, fewer lag-0 edges get
an arrowhead when many votes are unknown. On graphs with lag-0 edges at 40-60%
missing, complete case oriented almost none (orientation recall 0-0.12) and MI
oriented far more (0.12-0.87).

The untestable queries are in `result.untested_queries` (`info[...]` for PCMCI)
and counted in `result.impute_info`, which for `"mi"` also holds the resolved
settings (`m`, `seed`, `n_lags`, `n_sweeps`, `ridge`), the resolved pooling
rule and the stationarity-draw counts. On complete data nothing changes.

Nonlinear CI tests (experimental). `KCI`, `SplitKCI`, `RCoT`,
`CMIknn`, `RAFTCI`, `DFCIT` and `WGCM` expose no estimate with a known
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
run_cdnots(df, RCoT(...), impute="mi", impute_kwargs={"m": 20})  # BVAR, D2 (warns)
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
precision of the standardised lag and `exog` coefficients. `ParCorr` is pooled on Fisher z with Barnard-Rubin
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
See the [custom algorithm notebook](../examples/custom_algorithm) for a walkthrough
and [Add your own CI test or algorithm](../extending.md) for the complete guide.

```{eval-rst}
.. autofunction:: causalts.algorithms.register_algorithm

.. autofunction:: causalts.algorithms.list_algorithms

.. autofunction:: causalts.algorithms.run_algorithm
```

## Legacy

`cdnots_discovery` is kept for backward compatibility; prefer
{func}`~causalts.cdnots.phase3_utils.run_cdnots`, which returns a `CdnotsResult`.

```{eval-rst}
.. autofunction:: causalts.cdnots.phase3_utils.cdnots_discovery
```
