# CLI Reference

The `causal-ts` command provides a full pipeline from the terminal: inspect and generate data, run discovery, evaluate results, and plot graphs.

```bash
causal-ts [OPTIONS] COMMAND [ARGS]...
```

**Global options** (pass before the subcommand):

| Flag | Default | Description |
|------|---------|-------------|
| `-o, --output-dir PATH` | `./causal_ts_output` | Base directory; each command writes a new timestamped folder in it (`generate_<timestamp>/`, `discover_<algorithm>_<timestamp>/`, …) |
| `-s, --seed INT` | random (`generate`: 42) | Global random seed, 0 to `2**32 - 1` |
| `-d, --device TEXT` | auto | Compute device (`cpu`, `cuda`, `cuda:0`, `mps`) |
| `-v, --verbose` | off | Verbose logging; repeating it (`-vv`) adds nothing more |
| `-q, --quiet` | off | Suppress non-error output |
| `--version` | | Show the version and exit |

## `inspect`

Pre-flight a dataset: measure its health and get a recommended discovery
configuration. Emits a single JSON object to stdout, so it pipes straight into
`jq` or an agent.

```bash
causal-ts inspect DATA.csv [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--var-names TEXT` | from file | Comma-separated variable names |
| `--index-col NAME_OR_POSITION` | — | Column to read as the index (e.g. a date column) instead of a variable: a name or a 0-based position |
| `--max-lag INT` | inferred | Override the suggested max lag |

The report has six blocks:

| Key | Contents |
|-----|----------|
| `schema_version` | Integer, bumped on breaking changes to this contract |
| `data` | `n_rows`, `n_vars`, `var_names`, `missing_by_col`, `constant_cols`, `discrete_cols` |
| `facts` | `linearity` (`is_nonlinear`: one lagged pair significant after correcting for all lagged pairs, by a polynomial test given the full past; when that test cannot run, the RESET share above 0.2 instead, and `global_pvalue` is null: `max_lag` is 0, too few complete rows for the full-past design (wide or short data, or heavy missingness), or every lagged pair's polynomial p-value is NaN (all causes binary or constant); `global_pvalue`, `strongest` pair, `fraction_nonlinear` of RESET tests, `max_lag` tested, `control_lag` used: past lags controlled for, fewer on short or wide data, and lags above it are not tested), per-column ADF+KPSS (non)stationarity and its `form`, PACF-suggested max lag, `latent_factor` (`detected`, `spectral_ratio`, `tau`), `variance_dependence` (`detected`, `n_pairs`, `pairs`: lagged variables that change another's noise scale only; `reason` when `detected` is null: `not_applicable`, `too_large` or `unavailable`) |
| `recommendation` | `algorithm`, `ci_test`, `refine`, `refine_params`, `include_C`, `c_preset`, `max_lag`, `params`, `rationale` |
| `cost_class` | `cheap`, `moderate`, or `expensive` — how heavy the recommended run is |
| `warnings` | Data-health flags (heavy missingness, constant columns, too few rows, more variables than time steps), and a note when the linearity, variance-dependence or latent-factor check ran with a few missing values interpolated |

The recommendation is always `algorithm: cdnots`, with a CI test chosen from the
facts (`cmiknn-mixed` for discrete/mixed columns, `rcot` when variance-only
parents are detected, `raft` for nonlinear data, otherwise `parcorr`).
`refine` names an optional second step that refines that graph's lagged edges:
`reap` (with `refine_params` `{"contemporaneous": true}`, i.e. `--contemporaneous`,
which re-adds lag-0 edges), or `grace` when variance-only parents are detected
(keep the CDNOTS graph's lag-0 edges).

```bash
# Inspect, then run what it recommends
causal-ts inspect data.csv | jq '.recommendation'
causal-ts discover data.csv --algorithm cdnots --ci-test raft --max-lag 3
# optional refinement: builds the same CDNOTS graph and refines its lagged edges
causal-ts discover data.csv --algorithm reap --ci-test raft --max-lag 3 --contemporaneous
```

The same report is available in Python as
{func}`causalts.inspection.inspect_df`, and the pure facts → config step as
{func}`causalts.inspection.recommend_config`.

## `discover`

Run causal discovery on a `.csv` (including compressed `.csv.gz`, `.csv.bz2`, `.csv.zip`, `.csv.xz`, `.csv.zst`), `.tsv`, `.parquet`/`.pq`, or `.feather` file.
Parquet and feather need `pip install "causalts[parquet]"`.
Every column is a variable and must be numeric (Booleans are read as 0/1);
any other column, such as a date, is a usage error that names it before
anything runs. Pass a date or time column as `--index-col`, and drop the rest.

```bash
causal-ts discover DATA.csv [OPTIONS]
```

### Algorithm options

| Flag | Default | Description |
|------|---------|-------------|
| `-a, --algorithm` | `cdnots` | `cdnots`, `cdnots+`, `cedar`, `grace`, `grace-ss`, `reap`, the score-based `lges`, `tges`, `ges`, `lasso-var`, `granger`, `varlingam`, and tigramite's `pcmci`, `pcmciplus`, `lpcmci` |
| `--ci-test` | `parcorr` | CI test — see `ci-test-info`. For `grace`, `grace-ss` and `reap` it builds the candidate graph. The former names `parcorr-gpu`, `cmiknn-gpu` and `cmiknn-mixed-gpu` are accepted as aliases (`summary.json` then records `ci_test_requested`) |
| `--ci-backend` | `auto` | Array library of the CI test: `auto` (NumPy on the CPU, torch on a GPU), `numpy` or `torch` (needs `pip install "causalts[torch]"`). Recorded in `summary.json` as `ci_backend`, with the test's resolved device and backend under `ci_execution` |
| `--max-lag INT` | `3` | Maximum time lag: the search window is every lag `0..--max-lag`, and graphs are `(d, d, max_lag + 1)` indexed by real lag. With `allowed_lags` from `--allowed-lags` or a `--knowledge` file (both: their intersection) it defaults to the largest allowed lag |
| `--alpha FLOAT` | `0.01` for `cdnots+`, else `0.05` | Significance level for `cdnots`, `cdnots+`, `grace`, `grace-ss`, `reap`; Cedar uses `--alpha-cond1`/`--alpha-cond2`; for `pcmci`, `pcmciplus`, `lpcmci` see [Tigramite methods](#tigramite-methods) |
| `--allowed-lags TEXT` | — | Comma-separated lags, e.g. `1,5,10`: lagged edges between *different* variables may exist only at these lags; every other lag ≥ 1 is forbidden for them before the adjacency tests. Self-lags and lag 0 are not affected, and the window still holds every lag up to `--max-lag`. A hard prior compiled to knowledge (`CausalKnowledge.allowed_lags`), merged with `--knowledge` and passed to every algorithm that takes it; the others refuse it. `summary.json` records `max_lag` and `allowed_lags`. `--lag-list` was removed and is an error pointing here; graphs from older gapped `--lag-list` runs are refused when their `summary.json` is beside them (a contiguous `1..L` list is accepted: its slots were real lags) |
| `--var-names TEXT` | from CSV | Comma-separated variable names |
| `--index-col NAME_OR_POSITION` | — | Column to read as the index (e.g. a date column) instead of a variable: a name or a 0-based position |

### CDNOTS-specific

| Flag | Default | Description |
|------|---------|-------------|
| `--include-c / --no-c` | on | Include nonstationarity node C (also applies to CEDAR) |
| `--c-preset` | `linear` | C node basis: `linear`, `step`, `step+linear`, `linear+sin`, `linear+exp`, `linear+quad` (also applies to CEDAR) |
| `--stable` | off | Order-independent (PC-stable) skeleton, slower and more robust. `run_cdnots` in Python defaults to `stable=True`; ignored for `cdnots+` |
| `--max-degree INT` | — | Maximum node degree constraint |

### CEDAR-specific

The CLI defaults below differ from `run_cedar` in Python, where `alpha_cond1` /
`alpha_cond2` are 0.01, `filter_children` and the C node are off, and AR(1) is
assumed (`assume_ar1=True`).

| Flag | Default | Description |
|------|---------|-------------|
| `--lag-method` | `partial_dcor` | Lag importance metric: `partial_dcor`, `dcor`, `dcor_biased`, `pearson`, `lasso`. `dcor_biased` and `lasso` have no t-test null, so they need `--lag-pvalue-method circular_shift`. `--lag-sel-algo` also accepted for legacy. |
| `--lag-pvalue-method` | `t_test` | Lag significance: `t_test` (~200× faster) or `circular_shift` (permutation) |
| `--lag-alpha FLOAT` | `0.05` | P-value threshold for lag significance |
| `--alpha-cond1 FLOAT` | `0.05` | Significance threshold for dependence test (Condition 1). `--p-cond1` also accepted. |
| `--alpha-cond2 FLOAT` | `0.05` | Significance threshold for independence test (Condition 2). `--p-cond2` also accepted. |
| `--normalize` | `minmax` | `minmax`, `zscore`, or `none`. `--normalization` also accepted. |
| `--filter-children / --no-filter-children` | on | Skip candidates whose dcor asymmetry suggests they are effects |
| `--multi-lag / --no-multi-lag` | on | Test all significant lags per pair (vs only the top lag) |
| `--multi-lag-keep` | `first` | `first` (stop at first accepted lag) or `all` (max recall) |
| `--target-var TEXT` | — | Discover causes of one variable only — O(d) tests instead of O(d²) |
| `--include-lag0` | off | Include contemporaneous (lag-0) effects |
| `--no-prune` | off | Skip MCI pruning pass after discovery |
| `--include-autoreg / --no-autoreg` | on | Add autoregressive self-loops `Xi(t-k)→Xi(t)` for the detected AR order of each variable |
| `--assume-ar1` | off | Skip AR order estimation (BIC per variable); use standard AR(1) Cond2 for all variables (as in the original SyPI) |
| `--include-c / --no-c` | on | Append a nonstationarity time-index variable C — forces `include_lag0=True` so C(t) → X(t) edges are detectable |
| `--c-preset` | `linear` | C node basis preset: `linear`, `step`, `step+linear`, `linear+sin`, `linear+exp`, `linear+quad` |

### GRACE- and REAP-specific

`--algorithm reap` is REAP, the regression-based refinement; it is the same as `--algorithm grace --refine shrink`. The neural gates (`grace`, `grace-ss`) need `pip install "causalts[torch]"`; REAP needs no extra. Algorithms registered by third-party packages through the `causalts.algorithms` entry point also appear as `--algorithm` choices.

| Flag | Default | Description |
|------|---------|-------------|
| `--gate-threshold [auto\|li\|FLOAT]` | `auto` | Cutoff on the gates of cross edges, before the effect floor (self-loops under the AR head are F-tested, not gated); `auto`/`li` choose it from the gate values |
| `--grow-rounds INT` | `1` (GRACE), `3` (REAP) | Grow rounds (`grace` and `reap`): re-test lagged pairs the candidate graph missed, refine again on the enlarged set (retrain the gates, or re-run REAP's pruning) |
| `--effect-floor FLOAT` | library default (≈0.0198) | Minimum edge effect (`grace` gates only): adjusted partial R² an edge must explain on grow admission and in the final graph; `0` turns it off. With `--algorithm reap` it is an error: REAP's floor is `--shrink-effect-floor` |
| `--ar-path / --no-ar-path` | on (`--max-lag` ≥ 1) | `grace` gates only: ungated autoregressive head; self-loops are decided by an F-test |
| `--lambda-rule [xcorr\|density\|dT]` | `xcorr` | `grace` gates only: closed-form rule for the L0 strength |
| `--refine [gates\|shrink]` | `gates` | `grace` only. `shrink` is REAP (same as `--algorithm reap`; `--algorithm reap --refine gates` is an error): regression-based backward elimination instead of the neural gates (no training, so `--gate-threshold`, `--max-epochs`, `--batch-size`, `--patience`, `--effect-floor`, `--ar-path` and `--lambda-rule` are ignored with a warning); writes `edge_strength.npy` and `edge_pvalue.npy` instead of `gate_values.npy` |
| `--shrink-effect-floor` | off | REAP only (an error otherwise). After the shrink, prune lagged cross edges with a small unique effect: `adaptive` (per target, below max(0.01, 0.2 × its strongest edge's adjusted partial R²); for long series) or a fixed floor in [0, 1). Writes `effect_pruned.npy` and `shrink_effect_floor` / `n_effect_pruned` in `summary.json` |
| `--contemporaneous` | off | REAP only (an error otherwise). Also finds lag-0 edges with CDNOTS+, lagged edges pinned to the shrink's selection. Unoriented lag-0 edges stay `o-o` in `edge_marks.npy` (`estimated_graph.npy` drops them). `edge_pvalue.npy` / `edge_strength.npy` stay 1.0 / 0.0 at lag 0 (the shrink does not test lag-0 edges) |
| `--stability-threshold FLOAT` | `0.6` | Minimum selection frequency (GRACE-SS) |
| `--max-epochs INT` | `150` | Training epochs |
| `--batch-size INT` | auto | Mini-batch size |
| `--patience INT` | `20` | Early-stopping patience |
| `--include-c / --no-c` | on | Include the C node in the CDNOTS/CI skeleton GRACE refines |
| `--c-preset` | `linear` | C node basis for that skeleton |

GRACE and REAP run in two stages, and `--include-c` / `--c-preset` configure the
first: the CDNOTS candidate graph. The second stage has a separate, opt-in C of
its own, reached from Python with `include_C_in_model=True`:
{func}`causalts.grace.runners.run_grace` then also feeds C to the gated model
(this needs a candidate graph built with C, since it masks the model's gates),
and {func}`causalts.grace.runners.run_reap` conditions its regressions on C for
a supplied candidate graph too.

### Score-based methods

`lges`, `tges` and `ges` (BIC score search over the lag-embedded series),
`lasso-var` and `granger` (LASSO vector autoregression) and `varlingam` run
{func}`causalts.baselines.run_baseline`. They take no CI test, C node,
significance level or p-values: passing `--ci-test`, `--include-c`,
`--c-preset`, `--alpha` or `--pvalues` with them is an error.
They need complete data: missing values are an error unless you pass
`--impute var_em` (the other `--impute` strategies are an error). The options
below are recorded under `method_params` in `summary.json`.
`lges`, `tges`, `ges` and `varlingam` return lag-0 edges; an unoriented lag-0
CPDAG edge appears in both directions in `estimated_graph.npy` and the edge
list, and as `o-o` in `edge_marks.npy` and in each of the two edges' `mark`. `lasso-var` and `granger` are lagged
only, and `varlingam` fits a VAR, so all three need `--max-lag` ≥ 1; `lges`,
`tges` and `ges` also run at `--max-lag 0` (plain score search on the
variables). `lasso-var`, `granger` and `varlingam` also
write `coefficients.npy`.

| Flag | Default | Description |
|------|---------|-------------|
| `--lambda-value FLOAT` | see description | BIC penalty; larger gives sparser graphs. `lges`, `tges`: the absolute penalty per parameter (default `0.5·log(n)`). `ges`: a multiplier on `log(n)` (default `0.5`), as in causal-learn |
| `--lges-mode` | `lges` | `lges`, `tges`: `lges` (safe + conservative inserts), `lges-safe` (safe inserts only) or `ges` (plain GES) |
| `--cv-folds INT` | `5` | `lasso-var`: cross-validation folds for the LASSO penalty |
| `--coef-threshold FLOAT` | `0.05` (`varlingam`), any non-zero (`granger`) | `varlingam`, `granger`: minimum absolute coefficient for an edge |

These four flags are an error with any other algorithm.

### Tigramite methods

`pcmci`, `pcmciplus` and `lpcmci` run tigramite's PCMCI, PCMCI+ and LPCMCI
through {func}`causalts.tigramite_result.run_tigramite_algorithm`. They need
the optional extra: `pip install "causal-ts[tigramite]"` (without it the run
stops with an error saying so). They take no C node
(`--include-c` and `--c-preset` are an error). For missing
values, `pcmci` and `pcmciplus` take `--impute pairwise_complete`, `mi` or
`var_em` (the wrappers' own `impute=`, see [Missing data](#missing-data));
`lpcmci` takes `--impute var_em` only.

- **`--alpha`** sets PCMCI's `alpha_level` (default `0.05`; its PC stage keeps
  `pc_alpha=0.2`) and the `pc_alpha` of PCMCI+ (default `0.01`) and LPCMCI
  (default `0.05`). Unset, each method keeps its default; `summary.json`
  records the value as `alpha` and the parameter it set as `alpha_parameter`.
- **`--ci-test`**: a causal-ts name (`parcorr`, the default, `cmiknn`, `kci`,
  ...) runs the causal-ts test through an adapter, as with every other algorithm.
  `tigramite:<name>` runs tigramite's own test of that name
  (`tigramite:parcorr`, `tigramite:cmiknn`, `tigramite:gsquared`, `tigramite:gpdc`,
  ...; hyphens or underscores), seeded by `-s`; `gpdc`, `gpdc_torch`,
  `robust_parcorr` and `parcorr_mult`, which only tigramite has, also work
  without the prefix. These are valid only with the three PCMCI methods.
  `--device` does not apply to tigramite's tests. `summary.json` records the
  name as `ci_test` and who implements it as `ci_test_provider` (`causal-ts`
  or `tigramite`). Tests that track discrete columns (`cmiknn-mixed`) are an
  error here; use them with `cdnots`, `cdnots+`, `grace` or `reap`.
- **`dfcit`** sizes its block-shuffle null from its own significance level, so
  it is built at the smallest level the method tests at (`--alpha` if given,
  else the method's defaults: `0.01` for PCMCI+, `0.05` for PCMCI and LPCMCI).
- **Edge marks.** `estimated_graph.npy` is binary: it keeps `-->` and
  LPCMCI's `o->` (a *possible* cause) as directed edges, keeps lagged `o-o`
  and `x-x` links, and drops lag-0 `o-o` and `x-x`, `<->` and endpoint
  conflicts (e.g. `x->`). `edge_marks.npy` holds tigramite's marks. In
  `summary.json` each entry of `edges` has its `mark` (e.g. `-->`, `o->`, or a
  lagged `o-o`), and `unresolved_links` lists the links the binary graph
  leaves out (lag-0 pairs once). `diagnostics` counts the binary graph, plus
  `n_unresolved`; `empty` is true only when both are zero. With
  `--impute pairwise_complete` or `mi`, `impute_info` counts the untested CI
  queries, `untested_links` lists the links kept only because their queries
  had too few complete rows, those entries of `edges` and `unresolved_links`
  carry `"untested": true`, and `diagnostics` counts them as `n_untested`.
  `--pvalues` writes
  tigramite's p-value matrix. For a lag-0 link the `pvalue` is that of the
  adjacency test, not evidence for its orientation.
- **`--validate`** builds a fresh CI test per window and computes persistence on
  the binary graph: `o->` counts as directed, and lag-0 `o-o` / `x-x`, `<->`
  and conflict links are not covered.

### Background knowledge

| Flag | Default | Description |
|------|---------|-------------|
| `--knowledge PATH` | — | JSON file of background knowledge, read with `CausalKnowledge.from_dict`. For `cdnots`, `cdnots+`, `cedar`, `grace`, `reap`, `lges`, `tges`, `ges`, `pcmci` and `pcmciplus` |

The file holds any of these keys; unknown keys, at the top or in an entry, are
an error:

```json
{
  "forbid": [{"cause": "river", "effect": "rain", "lags": [0, 1]}],
  "require": [{"cause": "rain", "effect": "river", "lags": {"min": 1, "max": 3}, "quantifier": "any"}],
  "exogenous": ["temp"],
  "sink": ["river"],
  "tiers": [["temp"], ["rain", "river"]],
  "tiers_contemporaneous_only": false,
  "allowed_lags": [1, 5, 10],
  "require_ancestor": [{"ancestor": "temp", "descendant": "river"}],
  "forbid_ancestor": []
}
```

Each `forbid` / `require` entry is one `forbid_edge` / `require_edge` call:
`lags` is omitted or `null` for every searched lag, an integer, a list, or
`{"min": a, "max": b}` (inclusive); `quantifier` (`"any"` or `"all"`) defaults
to `"any"`. `exogenous`, `sink`, `tiers` and `allowed_lags` are one call
each; `--allowed-lags` is merged into the file's knowledge (the lags both
allow).

With `--ground-truth`, `metrics.json` scores the full real-lag axis, so a true
edge at a lag the knowledge excluded counts as a miss. With knowledge (or
`--allowed-lags`), or when the algorithm's settings leave cells out (e.g.
CEDAR without `--include-lag0`), `metrics_search_domain.json` also scores only
the cells discovery could fill.

`search_domain_mask.npy` (listed in `summary.json`) holds the run's
`result.search_domain_mask`: the cells knowledge, `--allowed-lags` and the
algorithm's settings left open. `dowhy effect` warns when the queried direct
edge is outside it.

- `granger`, `lasso-var`, `varlingam`, `grace-ss`, `lpcmci` and third-party
  algorithms
  take no knowledge: `--knowledge` with them exits 2.
- A constraint kind the algorithm does not enforce (for example
  `require_ancestor` with `cedar`) exits 2 with the message from
  `causalts.knowledge_support.check_supported`.
- A variable the data does not have exits 2 before the output directory is
  made.
- The knowledge also applies to every `--validate` window.
- `summary.json` gets `knowledge` (the file in canonical form: `lags` as a
  sorted list or `null`) and `knowledge_check`: the counts of satisfied,
  violated, unresolved and not-evaluated constraints from
  `result.check_knowledge`, and the violated constraints as text.

### Missing data

| Flag | Default | Description |
|------|---------|-------------|
| `--impute` | — | `pairwise_complete`, `mi`, `var_em`, or `causal_iterative` |
| `--impute-kwargs JSON` | — | Extra imputer kwargs, e.g. `'{"p": 2, "max_iter": 5}'` for `var_em`; `causal_iterative` takes e.g. `'{"n_iter": 3}'`; `mi` takes `m` (10), `seed` (the global `--seed`, else 0), `n_lags` (`--max-lag`), `n_sweeps` (50), `ridge` (1.0), `allow_short_imputation_lag` (false) and `pooling` (`"auto"`: Rubin's rules, or experimental D2 for the nonlinear tests, with a warning; `"licht_rubin"` by name) |

`mi` is multiple imputation: `m` stochastic completions of the data (Bayesian
VAR), with every CI test run on each and the answers pooled, so the p-value
carries the imputation uncertainty. `parcorr` is pooled by Rubin's rules
(`gcm` and `pcm` experimental); `kci`, `splitkci`, `rcot`, `cmiknn`, `raft`,
`dfcit` and `wgcm` by their p-values, experimentally (D2 by default, with a
warning, or `'{"pooling": "licht_rubin"}'`). With nonlinear dependence and gaps
that depend on observed values, no imputer is reliably calibrated (see the
[discovery API notes](api/discovery.md#missing-values)). It assumes the gaps
are missing at random (MAR; it degrades when whether a value is missing depends
on the value itself) and cost about 14 times complete case at `m=10` in our
linear grid (3-26 times with RaFT and 12-65 times with RCoT in nonlinear runs). With `--algorithm cedar` it
is experimental (only the CI stages use the copies). The resolved settings and
diagnostics (pooling rule, stationarity draws, untestable-query counts) are
written to `summary.json` as `impute_info`. The single fills `var_em` and
`causal_iterative` treat imputed values as observed and inflate false
positives, mostly at lag 0. Use per-test complete case for scattered gaps (about 10% or less), where it matches MI at a fraction of the cost. Use BVAR multiple imputation (`mi`) at heavy missingness (30% or more), with long gap blocks or deep lags, when a stationary VAR is a credible imputation model: in the release benchmark (40-60% missing, CDNOTS and PCMCI+, 50 seeds per setting) it beat complete case in 79 of 80 settings, by .02-.12 F1 for CDNOTS where complete case rarely ran out of rows (much of the larger PCMCI+ gain comes from complete case leaving queries untestable). Between 10% and 30% either is reasonable. For nonlinear tests pooled-p-value MI is experimental, and weak-overlap nonlinear MAR and MNAR remain unsupported; complete case is the safer choice there.
With gaps, a CI query with too few complete rows is skipped (the adjacency is
kept), not read as independence. `run_pcmci` / `run_pcmciplus` take the same `impute=`
options from Python (see the Discovery API page).

Not every strategy works with every algorithm:

| Algorithm | none / `pairwise_complete` | `mi` | `var_em` | `causal_iterative` |
|---|---|---|---|---|
| `cdnots` | yes | yes | yes | yes |
| `cdnots+` | yes | yes | yes | yes |
| `cedar` | yes | yes | yes | not supported |
| `grace`, `reap` | not supported when values are missing | error | yes | replaced by `var_em` (with a warning) |
| `lges`, `tges`, `ges`, `lasso-var`, `granger`, `varlingam` | error if values are missing; `pairwise_complete` is an error | error | yes (imputed once; `--validate` windows reuse the filled data) | error |
| `pcmci`, `pcmciplus` | none: error if values are missing; `pairwise_complete`: yes (tigramite's missing-value flag) | yes | yes | error |
| `lpcmci` | error if values are missing; `pairwise_complete` is an error | error | yes | error |

### Output & evaluation

| Flag | Default | Description |
|------|---------|-------------|
| `--ground-truth PATH` | — | `.npy` ground truth for instant evaluation |
| `--save-plot / --no-plot` | on | Save graph plot images |
| `--plot-format` | `png` | `png`, `pdf`, or `svg` |
| `--json` | off | Echo the run summary — including a named edge list and a `diagnostics` block — as JSON to stdout. Stdout then carries only the JSON (progress and warnings go to stderr), so it can be piped straight to `jq` or `json.loads`. Every edge has a `mark` (`-->`, `o-o`, ...) from `edge_marks.npy`, which every `discover` run writes: an unoriented lag-0 edge is listed in both directions, each with `"mark": "o-o"`, so it can be told apart from a two-cycle. `n_edges` and `diagnostics.contemporaneous` count graph cells, so such a pair counts as 2. Marks the binary graph does not hold (an `x-x` orientation conflict, or an `o-o` the graph dropped) are listed in `unresolved_links` (and `diagnostics.empty` is then false). For Cedar, GRACE and GRACE-SS the marks come from the binary graph (`CausalResult.to_marks()`), so a symmetric lag-0 pair shows as `o-o` even where those algorithms mean a conflict |
| `--report PATH` | — | Also write a one-file HTML report to `PATH` (see below) |
| `--report-interactive MODE` | — | Also embed the interactive graph viewer in the `--report` page: `offline`, `cdn` or a path to `cytoscape.min.js` (see below) |
| `--report-preview` | off | Also show the data's first and last 5 rows in the `--report` page (raw values; see below) |
| `--pvalues / --no-pvalues` | off | Include per-edge p-values (CDNOTS family and CEDAR). Off by default as a memory safeguard on very high-dimensional data; safe to enable at low/moderate `d`. Not available for GRACE, GRACE-SS or REAP (GRACE emits gate values; REAP always writes `edge_pvalue.npy`). |
| `--explain EDGE` | — | Print why an edge is present or absent and how it was oriented, e.g. `--explain "X->Y@1"` (`"X->Y"` for every lag); repeatable. CDNOTS, CDNOTS+ and CEDAR only; records the CI-test p-values for the CDNOTS family (`pvalues.npy` is still only written with `--pvalues`). Unknown variable names are refused before discovery; the C node is named by its `--c-preset` label (e.g. `C_lin`). Also written to `explanations.txt` and, with `--json`, to `explanations` in the summary. See `result.explain_edge` in the discovery API. |

With `--json`, the `edges` list gives `{source, target, lag, pvalue, mark}` per edge
(`pvalue` is `null` unless `--pvalues` was passed), and `diagnostics` carries
`n_edges`, `density`, `self_loops`, `contemporaneous`/`lagged`,
`max_in_degree` + `hub`, and the `empty` / `saturated` flags.

When the exported graph holds C (nonstationarity) nodes (CDNOTS, CDNOTS+ and
CEDAR with the C node on), each edge to or from a C node is named after the
result's `c_node_names` (e.g. `C_lin`; `C`, or `C1`, `C2`, ... when unnamed),
with a `_1`, `_2`, ... suffix if that name is already a data column, and carries
`"c_node": true`; `c_node_labels` in the summary lists the names the edges use
(`c_node_names` stays the result's own). Those edges stay in `edges` and in the top-level `n_edges`,
but every count in `diagnostics` covers the edges between data variables only;
`diagnostics.nonstationary_vars` lists the variables linked to a C node. GRACE,
GRACE-SS and REAP export the observed variables only, so their output has no
C-node entries.

### HTML report

`--report out.html` writes a single self-contained HTML file to share with
someone who does not run Python: images are embedded as PNG and, by default,
there is no external CSS or JavaScript. It lists the run settings (algorithm,
CI test, alpha, max lag, C preset, causalts version, runtime), a data summary
(the index span and `describe()` per numeric column: aggregates only, no raw
rows), the data-health facts and recommendation of [`inspect`](#inspect), the
graph figure, an edge
table with one row per adjacency (source, target, lag, mark, p-value) and, when
the run saved p-values (`--pvalues`, or REAP's `edge_pvalue.npy`, which it
always writes), a histogram of the recorded p-values (a lag-0 pair counts
once). Its threshold line is at the level they were compared with:
`--alpha-cond1` for CEDAR, REAP's `shrink_alpha` (0.001), else `--alpha`. The
report is built from the files the run saved, so it works with every
algorithm; `summary.json` records its path under `output_files.report`. If it
cannot be written, a warning is printed and the other outputs are kept.

`--report-interactive MODE` also embeds the interactive viewer of
{func}`~causalts.plotting.interactive.plot_interactive` below the static
figure, which stays for printing. `offline` inlines Cytoscape.js, so the report
is still one file that opens without a network: the pinned build is downloaded
once and cached, and the command stops before the run, with a message saying
how to pass a local copy, when that download fails. `cdn` loads the library
from the pinned CDN build when the page is opened. A path to a local
`cytoscape.min.js` inlines that file.

`--report-preview` adds the data's first and last 5 rows as pandas prints them
(columns past 12 are elided). It is off by default because it puts raw values
in a file meant for sharing.

```bash
causal-ts discover data.csv --pvalues --report run.html
causal-ts discover data.csv --pvalues --report run.html --report-interactive offline
```

From Python, `result.report("run.html", df=df, interactive="offline")` writes a
report for any discovery result (see the
[Discovery API](api/discovery.md#html-report)). It has the same sections, but
it only knows what the result object records: settings the CLI knows from its
own options, such as the CI test, the runtime or a CEDAR C preset, may show as
"not recorded" unless passed as `settings=`.

### Stability check

| Flag | Default | Description |
|------|---------|-------------|
| `--validate` | off | Re-run discovery on contiguous bootstrap windows and annotate every edge with its `persistence` (fraction of windows it recurs). Not supported for GRACE, GRACE-SS, REAP or plugin algorithms; check the CDNOTS graph they refine instead. With missing values (no `--impute`, `pairwise_complete` or `mi`), a window too short to test an edge keeps it, and persistence counts it as found. |
| `--n-bootstrap INT` | `20` | Number of bootstrap windows |
| `--window-frac FLOAT` | `0.6` | Window size as a fraction of `T` |

Windows are re-run with the same algorithm, CI test, C-node, and imputation
settings as the main run. Persistence measures robustness to **sampling**, not
correctness — a systematic artifact (a lag-`k` echo of a true lag-`k−1` edge,
say) recurs in every window and still scores high. Treat `>= 0.6` as "not a
sampling fluke," not as proof of a causal link.

```bash
causal-ts -o out discover data.csv --json --validate --n-bootstrap 30
```

**Example — full pipeline in one command:**
```bash
causal-ts -s 42 discover data.csv \
  --algorithm cdnots \
  --ci-test raft \
  --max-lag 3 \
  --alpha 0.05 \
  --ground-truth ground_truth.npy \
  --plot-format pdf
```

## `generate`

Generate synthetic time series with a known causal structure.

```bash
causal-ts generate [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | — | Built-in dataset: `ex1` (5-Node Nonlinear System), `ex2` (6-Node Linear VAR), `ex3` (Cascade Network 11-Node), `henon` (Hénon Chain), `lorenz96` (Lorenz-96), `ex1_nonstationary` (5-Node Nonstationary System), `confounded_trends` (Confounded Trends 7-Node), `tutorial` (Tutorial System 6-Node), `mixed_a` / `mixed_b` / `mixed_c` (mixed discrete-continuous), `ercot_weather` (ERCOT Wind & Cloud), and topology presets `scale_free` / `scale_free_dense` / `erdos_renyi` / `erdos_renyi_dense` / `small_world` / `small_world_dense` |
| `-n, --n-vars INT` | `5` | Number of variables (random generation) |
| `--n-links INT` | auto | Number of cross-variable links |
| `--max-lag INT` | `3` | Maximum lag |
| `-T, --samples INT` | `500` | Time series length |
| `--density` | `sparse` | `sparse` or `dense` |
| `--dep-funcs TEXT` | `lin,lin,nl1,nl2` | Comma-separated dependency functions, drawn at random per link: `lin`, `nl1`, `nl2`, `nl_sq`, `nl_abs`, `nl_sin` |
| `--bounded-start` | off | `henon` only: start from U(-0.1, 0.1) so the series stays finite (the default standard-normal start diverges to -inf for about 20% of seeds); recorded in `meta.json` |

**Outputs:** `data.csv`, `ground_truth.npy`, `meta.json`

```bash
# Load a built-in dataset
causal-ts generate --dataset ex1 -T 1000

# Generate a random 10-variable sparse network
causal-ts generate -n 10 --max-lag 2 -T 500 --density sparse
```

## `evaluate`

Compare a discovered graph against ground truth and compute metrics.

```bash
causal-ts evaluate GRAPH_TRUE.npy GRAPH_DISCOVERED.npy [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--var-names TEXT` | — | Comma-separated variable names |
| `--exclude-self-loops` | off | Exclude auto-dependencies from metrics |
| `--save-plot / --no-plot` | on | Save TP/FP/FN comparison plot |
| `--plot-format` | `png` | `png`, `pdf`, or `svg` |

**Metrics reported:** TPR, FPR, Precision, Recall, F1, SHD — both edge-level and pair-level.

```bash
causal-ts evaluate ground_truth.npy discovered.npy --var-names X0,X1,X2,X3
```

## `deconfound`

Apply LUCID latent-confounder corrections to an already-discovered graph.

```bash
causal-ts deconfound GRAPH --data DATA [OPTIONS]
```

`GRAPH` is the `estimated_graph.npy` written by `discover`:

```bash
causal-ts deconfound estimated_graph.npy --data data.csv --json
```

| Option | Default | Description |
|--------|---------|-------------|
| `--data PATH` | *required* | Data file the graph was discovered from |
| `--strategy` | `adaptive` | `adaptive` (LUCID: infers regime, applies matching correction), or the fixed comparators `tetrad` / `pds` |
| `--threshold FLOAT` | `0.25` | Tetrad factor-consistency threshold (`--strategy tetrad` only) |
| `--alpha FLOAT` | `1e-10` | Significance level for the PDS filter (`--strategy pds` only) |
| `--var-names` | — | Comma-separated variable names |
| `--index-col NAME_OR_POSITION` | — | Column to read as the index, as in `discover`; pass the one you discovered with |
| `--json` | off | Echo the run summary as JSON to stdout (stdout carries only the JSON; progress goes to stderr) |

## `ci-test-info`

Print a selection guide for CI tests with indicative performance notes.

```bash
causal-ts ci-test-info [--test TEST_NAME|all]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--test` | `all` | A causal-ts CI test name (the `--ci-test` choices of `discover` other than tigramite's own tests and `tigramite:` names, including the former names) for that test's summary, or `all` for the full guide |

Run without arguments (or with `--test all`) for the full selection guide;
pass `--test raft` for the summary of a single test.

```bash
causal-ts ci-test-info --test raft
```

## `plot`

Visualise a saved causal graph (`.npy` file produced by `discover`).

```bash
causal-ts plot GRAPH [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--type` | `network` | Plot type: `network` or `time-series` |
| `--val-matrix` | — | Path to `val_matrix.npy` for edge-width/color encoding |
| `--var-names` | — | Comma-separated variable names |
| `--figsize` | — | Figure size as `W,H` (e.g. `10,8`) |
| `--plot-format` | `png` | Output format: `png`, `pdf`, or `svg` |
| `--save-name` | — | Custom output filename (without extension) |
| `--node-size` | fit the names / `0.1` | Node diameter in layout units (positions span about -1 to 1); by default sized to fit the longest variable name for `network`, `0.1` for `time-series` |
| `--positions` | — | JSON file mapping each node (name, or index) to `[x, y]`, in any units (rescaled to -1..1, keeping the aspect), e.g. `{"X": [0, 0], "Y": [1, 0.5]}`; `network` only |
| `--self-loops` / `--no-self-loops` | off | Draw lagged self-links as loops on the nodes; `network` only |

```bash
causal-ts plot estimated_graph.npy --plot-format pdf --save-name graph
causal-ts plot estimated_graph.npy --type time-series --var-names X0,X1,X2,X3,X4
```

## `install-skill`

Install the packaged `causal-ts-discovery` agent skill so a coding agent can
drive causal-ts for you: it inspects the data, picks an algorithm and CI test,
checkpoints with you before an expensive run, and reads the resulting graph back
in plain English.

```bash
causal-ts install-skill [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--copy` | off | Copy the skill instead of symlinking (for environments that reject symlinks) |
| `--force` | off | Replace an existing non-symlink target |
| `--dry-run` | off | Print what would happen without changing anything |

```bash
# See where the skill would go, then install it
causal-ts install-skill --dry-run
causal-ts install-skill
```

The skill is installed into `~/.claude/skills/` (Claude Code) and
`~/.agents/skills/` (Codex and other Agent-Skills harnesses). The default
symlink stays current across `pip install -U causalts`; `--copy` pins a static
snapshot. The repository also ships a `.claude-plugin/` manifest, so the same
skill can be added as a Claude Code plugin from a checkout.

## `dowhy` — Effect Estimation

Requires `pip install "causalts[dowhy]"`. Every subcommand takes a saved graph (the `estimated_graph.npy` written by `discover`); most also take a data file via `--data`, except `drift`, which compares two periods with `--data-old` / `--data-new`. All subcommands except `effect` accept `--mechanism [auto|linear|gp]` (default `auto`).

The data is read as `discover` reads it: CSV (also compressed), TSV, parquet or feather, and every column must be numeric. Pass the `--index-col` you discovered with, so that a date column is the index rather than a variable; a non-numeric column left in the data is a usage error naming it. In `drift`, one `--index-col` applies to both files.

These options are shared by the subcommands below that list them:

| Option | Default | Description |
|---|---|---|
| `--data PATH` | *required* | Data file the graph was discovered from (all but `drift`) |
| `--mechanism [auto\|linear\|gp]` | `auto` | Causal mechanism type (all but `effect`) |
| `--index-col NAME_OR_POSITION` | — | Column to read as the index, as in `discover` (all) |

### `dowhy effect`

Estimate the average treatment effect (ATE) via the backdoor criterion.

```bash
causal-ts dowhy effect estimated_graph.npy --data data.csv --index-col date \
  --treatment X0 --outcome X2 --lag 1 \
  --method backdoor.linear_regression
```

| Option | Default | Description |
|---|---|---|
| `--data`, `--index-col` | | As above |
| `--treatment NAME`, `--outcome NAME` | *required* | Treatment and outcome variables |
| `--lag INT` | `1` | Treatment lag |
| `--method` | `backdoor.linear_regression` | DoWhy estimation method |
| `--bootstraps INT` | `100` | Bootstrap replications for the confidence interval |
| `--no-ci` | off | Skip the confidence interval |

### `dowhy fit-scm`

Fit a Structural Causal Model and save it to `--outdir` (default `.`).
Counterfactual queries are run from Python (`res.counterfactual(...)` or
`causalts.effects.counterfactual`).

```bash
causal-ts dowhy fit-scm estimated_graph.npy --data data.csv --mechanism linear --outdir scm/
```

| Option | Default | Description |
|---|---|---|
| `--data`, `--mechanism`, `--index-col` | | As above |
| `--outdir PATH` | `.` | Directory to save the fitted SCM in |

### `dowhy root-cause`

Attribute an observed anomaly to root-cause variables using Shapley-based intrinsic causal contribution.

```bash
causal-ts dowhy root-cause estimated_graph.npy --data data.csv --target X2
```

| Option | Default | Description |
|---|---|---|
| `--data`, `--mechanism`, `--index-col` | | As above; `--data` holds the normal (training) data |
| `--target NAME` | *required* | Variable whose anomaly to explain |
| `--anomaly-index INT` | `-1` (last row) | Row of `--data` to use as the anomaly |
| `--anomaly-row JSON` | — | The anomalous observation as a JSON dict instead, e.g. `'{"X0": 2.1, "X1": -0.5}'` |
| `--n-samples INT` | `2000` | Monte Carlo samples for the attribution |

### `dowhy validate`

Validate the graph structure against data — no ground truth needed.

```bash
causal-ts dowhy validate estimated_graph.npy --data data.csv
```

| Option | Default | Description |
|---|---|---|
| `--data`, `--mechanism`, `--index-col` | | As above |
| `--test [transition\|history\|refute\|evaluate\|all\|falsify]` | `all` | Which validation to run, see below |

`--test` selects what runs. The default `all` covers:

| value | question |
|---|---|
| `transition` | Do the asserted parent sets hold at each current-time node? |
| `history` | Is `max_lag` deep enough, or does older history still inform? |
| `refute` | Edge dependencies plus local Markov conditions, via DoWhy's GCM. |
| `evaluate` | Mechanism fit, invertibility and KL divergence. |

`falsify` is available but **deprecated** and excluded from `all`: it treats the
lag embedding as a joint DAG, where every lagged node is a root by construction,
so DoWhy's unconditional root tests reject any autoregressive series regardless
of whether the graph is right.

### `dowhy strength`

Compute arrow strength and parent relevance for one target's incoming arrows.

```bash
causal-ts dowhy strength estimated_graph.npy --data data.csv --target Mek
```

| Option | Default | Description |
|---|---|---|
| `--data`, `--mechanism`, `--index-col` | | As above |
| `--target NAME` | *required* | Variable whose incoming arrows to measure |

### `dowhy drift`

Attribute a distribution shift in one target between two periods.

```bash
causal-ts dowhy drift estimated_graph.npy --data-old before.csv --data-new after.csv --target Mek
```

| Option | Default | Description |
|---|---|---|
| `--data-old PATH`, `--data-new PATH` | *required* | Data files of the reference and the new period |
| `--target NAME` | *required* | Variable whose shift to explain |
| `--robust` | off | Use the multiply-robust estimator |
| `--mechanism`, `--index-col` | | As above; one `--index-col` applies to both files |

## Typical Full Workflow

```bash
# 1. Generate data -> run1/generate_<timestamp>/{data.csv, ground_truth.npy}
causal-ts -s 42 -o run1 generate --dataset ex1 -T 500

# 2. Inspect it and get a recommended configuration
causal-ts inspect run1/generate_*/data.csv | jq '.recommendation'

# 3. Run discovery -> run1/discover_cdnots_<timestamp>/estimated_graph.npy
causal-ts -s 42 -o run1 discover run1/generate_*/data.csv \
  --ci-test raft --max-lag 3 \
  --ground-truth run1/generate_*/ground_truth.npy

# 4. Evaluate separately (optional)
causal-ts -o run1 evaluate run1/generate_*/ground_truth.npy \
  run1/discover_cdnots_*/estimated_graph.npy --var-names X0,X1,X2,X3,X4
```
