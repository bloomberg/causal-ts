# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- textlint-disable -->

## [Unreleased]

### Upgrading from 0.29

* **Fewer core dependencies.** causal-learn, statsmodels, dcor and PyTorch
  Lightning are no longer installed by `pip install causalts`; results are
  unchanged. CDNOTS, CDNOTS+, GRACE and REAP run on a copy of causal-learn's graph
  classes (MIT, see NOTICE); the `fisherz`, `chisq` and `gsquared` CI tests,
  the ADF / KPSS checks, the PACF lag suggestion, LUCID's HAC-OLS and Ljung-Box
  filters, VAR-EM imputation, tetrad prewhitening and distance correlation use
  causalts' own NumPy code, with the same p-values and scores. joblib, used but
  not declared before, is now listed.
* **New extras.** `causalts[recommended]` installs causal-learn, tigramite,
  pyarrow, pydot and, on Python 3.13 or older, DoWhy (PyTorch is left out: install
  the build for your hardware, then `causalts[torch]`). `causalts[causal-learn]`
  is needed by the causal-learn bridge, `to_causallearn`, `varlingam_discovery`,
  `granger_discovery` and `ges_discovery(engine="causal-learn")`, which say so
  when it is missing. `causalts[graphviz]` (pydot) is needed by the Graphviz plot
  layouts (`layout="neato"`, `"dot"`, and the neato candidate of `"auto"`), which
  used to get pydot through causal-learn and otherwise fall back to the
  non-Graphviz layouts. `causalts[grace]` is now the same as `causalts[torch]`.
* `background_knowledge=` still takes causal-learn's `BackgroundKnowledge`, but
  knowledge that names a node outside the CDNOTS window now raises (CDNOTS numbers
  nodes from `X0`, causal-learn's own graphs from `X1`). `CdnotsResult.graph` and
  `make_background_knowledge()` now hold the copied classes: their endpoints
  compare equal to causal-learn's when ours is on the left, and graph methods
  accept causal-learn nodes by name; for anything else (`isinstance`, `is`,
  causal-learn's `pc` / `fci`) convert with `graph.G.to_causallearn()`.
  `subgraph(nodes)` keeps every edge whatever the order of `nodes`
  (causal-learn's swapped edges when they were not in the graph's order) and
  raises `KeyError` for a node not in the graph. Results
  pickled with 0.29 or earlier need causal-learn installed to load; knowledge
  pickled by 0.29 keeps its rules. The causal-learn integrations need
  causal-learn 0.1.4.8 or newer and say so when an older one is installed.
* GRACE trains with a plain PyTorch loop instead of PyTorch Lightning, with
  bit-identical gates, losses and graphs. `GatedCausalDiscovery` is now a
  `torch.nn.Module`: the Lightning interfaces it inherited
  (`load_from_checkpoint`, `save_hyperparameters`, `.log`, training with a
  Lightning `Trainer`) are gone, `causalts.grace.gated_discovery` no longer
  re-exports `Trainer`, `EarlyStopping` and `LightningModule`, and its
  `state_dict()` also holds the skeleton, pinned-edge and own-lag masks
  (`runtime_state()` / `load_runtime_state()`); a state dict saved before
  loads into a model built with the same constructor arguments (loading one
  warns). To move an old model (a pickle needs the old causalts and Lightning
  to load), in the old environment save `model.state_dict()`,
  `dict(model.hparams)`, `mlpp`, the `max_lags_per_pair` the old `hparams` left
  out (`model._max_lags_scalar`, or `model._max_lags_tensor.cpu().numpy()`
  when that is None), and the masks
  `{"skeleton_mask": model._skeleton_mask, "pinned_mask": model._pinned_mask,
  "ar_keep": model._ar_keep}`; here, rebuild with
  `GatedCausalDiscovery(**hparams, max_lags_per_pair=mlpp)`,
  `load_state_dict`, then `load_runtime_state(masks)`. Without `mlpp` a scalar
  silently falls back to 1, which changes the lag-group penalty of further
  training; without the masks, masked gates can reopen, pinned edges are no
  longer forced and forbidden own lags feed the AR head. GRACE checks `device`
  and `model_seed` (0 to `2**32 - 1`) before the skeleton step.
* `CausalForecaster`'s univariate fallback fits its ETS candidates with an
  in-house additive Holt-Winters; forecasts can differ slightly from the
  statsmodels fits used before.
* The deprecated `SYPI` class (`causalts.cedar.legacy`) is removed. Use
  `run_cedar()` / `Cedar`, or pin `causalts<=0.29.0` to reproduce old SYPI runs.

### Changed

* `chisq` and `gsquared` are 2.5-3x faster per test (one count table gives both
  the statistic and the p-value).
* Distance correlation comes from an O(T log T) numba kernel, faster than `dcor`
  and more accurate on series far from zero or dominated by a few extreme points.
* Cedar, `inspect_df`, `causalts.plotting` and `causalts.confounders` no longer
  import causal-learn, scikit-learn, statsmodels or tqdm, so they import faster.
  CDNOTS runs without tqdm installed (no progress bar).

### Fixed

* Cedar's `circular_shift` / `permutation` lag p-values: a shuffle that leaves
  a lag fewer than 10 complete rows (or, for `lag_method="lasso"`, a failed
  fit) now counts against the observed score instead of scoring 0. On sparse
  missing data such shuffles had made p as small as 1/(n_permutations+1).

## [0.29.0]

### Upgrading from 0.28

* **PyTorch is optional.** `pip install causalts` no longer installs torch or
  Lightning: CDNOTS, CDNOTS+, Cedar, REAP, the PCMCI wrappers and every CI test run
  on a new NumPy backend. `causalts[torch]` adds the torch (GPU) backend of the CI
  tests; `causalts[grace]` adds what GRACE's neural gates need (`run_grace`,
  `grace-ss` raise an `ImportError` naming the extra without it).
* **CI tests are renamed** without their `GPU` suffix (`ParCorrGPU` → `ParCorr`,
  `KCIGPU` → `KCI`, `RCOTGPU` → `RCoT`, `LinSigCIGPU` → `LinSig`, ...; modules
  `parcorr_gpu` → `parcorr`, ...), with one registry name per test (`"parcorr"`,
  `"cmiknn"`, `"cmiknn-mixed"`). Old class names, module paths and the `-gpu`
  registry aliases still work with a `FutureWarning`; pickles still load.
* `backend="auto"` runs NumPy on the CPU even when torch is installed. The
  randomised tests (`rcot`, `splitkci`, `dfcit`) draw NumPy's random streams, so
  seeded p-values (and possibly edges) differ from 0.28; `backend="torch"` gives the
  old values.
* `lag_list` is removed with no deprecation period (#272): it returned a
  slot-indexed graph that consumers read as real lags. Passing one raises an error
  pointing to `allowed_lags` (below). CDNOTS / CDNOTS+ results are always
  `(d, d, max_lag + 1)`, indexed by real lag. Saved results from a gapped
  `lag_list` run must be rediscovered: such a pickled `CdnotsResult` raises
  `ValueError` when loaded, and the CLI and the `dowhy` subcommands refuse a graph
  from a gapped `--lag-list` run. `allowed_lags` cannot be combined with raw
  `background_knowledge=`; move those constraints to `knowledge=`.
* With the PCMCI algorithms, a causal-ts CI-test name (and the default) now runs the
  causal-ts test through an adapter; use `"tigramite:<name>"` for tigramite's own.
  `run_pcmci` / `run_pcmciplus` take tigramite's `link_assumptions`;
  `selected_links` raises.
* Removed: `PartialCorr`, `CMIKNN`, `CondIndTest` and
  `causalts.ci_tests.independence_tests_base` (tigramite copies; use `ParCorr` /
  `CMIknn` or `"tigramite:<name>"`), and the deprecated `sigkci` / `SigKCIGPU` (use
  `linsig` / `LinSig`).
* `register_ci_test` refuses a built-in name or alias unless `override=True`, and
  `pcmci`, `pcmciplus` and `lpcmci` are built-in algorithm names: an entry-point
  plugin registered under one of them is ignored (with a warning) and should be
  renamed.
* `evaluate_graph` and `plot_metrics_summary` raise for a graph that is not 0/1 (such
  as bootstrap persistence scores); threshold scores first.
* CI-test caches written by earlier releases are not reused (new cache keys).
* The `dowhy` extra needs `dowhy>=0.13`, and the `tigramite` extra needs
  `tigramite>=5.2,<6`: tigramite 6.0 changed `CausalEffects` (its predictions
  include an intercept), which made the `TigramiteEffects` direct, total and
  pathwise effects wrong. 0.28.1 does not cap it, so pin `tigramite<6` yourself if
  you stay on it.

### Added

* `CausalKnowledge` (new name of `AncestralKnowledge`), passed as `knowledge=`, is
  the one way to give background knowledge to CDNOTS / CDNOTS+, Cedar, GRACE, REAP,
  `run_pcmci` / `run_pcmciplus` and LGES / TGES / GES: `forbid_edge` / `require_edge` with lags
  or lag ranges, `exogenous`, `sink`, `tiers`. Unsupported constraint kinds raise;
  `result.knowledge_plan` records what was enforced and `result.check_knowledge(kn)`
  audits any result. CLI `discover --knowledge PATH` reads it from JSON (#262).
* `allowed_lags=[...]` (CLI `--allowed-lags`): lagged edges between different
  variables only at those lags, with `result.search_domain_mask` marking the cells
  that were searched (also used by `evaluate_graph` and `discover --ground-truth`).
* Multiple imputation for missing values: `impute="mi"` in `run_cdnots`,
  `run_cdnots_plus`, `run_cedar` (experimental), `run_pcmci`, `run_pcmciplus` and the
  CLI, pooling each CI test over Bayesian-VAR completions (`causalts.imputation`;
  Rubin's rules for `ParCorr`, experimental pooling for the nonlinear tests). It
  assumes data missing at random. An untestable CI query is reported (`CIUntestableError`, `result.untested_queries`)
  instead of being read as independence.
* One-file HTML report: `result.report(path)` and `discover --report`.
* `result.explain_edge(source, target, lag)` on CDNOTS, CDNOTS+ and Cedar results:
  why an edge is present or absent and how it was oriented.
* Graph converters: `result.to(fmt)` and `causalts.convert` export to networkx,
  tigramite, causal-learn, DOT, GraphML, edge tables and JSON, and import from
  networkx, tigramite, causal-learn, edge tables and JSON.
* Interactive graph viewer: `plot_interactive` / `result.plot_interactive()`
  (Cytoscape.js; Jupyter, Colab and standalone HTML).
* PCMCI, PCMCI+ and LPCMCI in `causal-ts discover`, `discover_df` and
  `run_algorithm` (`tigramite` extra), returning a `TigramiteResult` with
  `return_result=True`; `run_jpcmciplus` wraps J-PCMCI+.
* `parcorr-hac` (`ParCorrHAC`) for autocorrelated or heteroskedastic residuals;
  `device="auto"` picks the faster device per test; `resolve_ci_test`,
  `ci_test_class` and `list_ci_tests(aliases=True)`.
* `generate_scp`: a one-call benchmark generator for structural causal processes
  (mechanism, topology, noise, latent confounding, interventions), plus
  `load_dataset("tutorial")` and stochastic-process datasets
  (`causalts.synthetic_data.process_datasets`).
* `causalts.experimental.leadlag` (experimental): lead-lag profiles of discovered
  edges, with `plot_lag_path`, `plot_lag_probability` and `plot_phase_links`.
* CDNOTS / CDNOTS+: `block_id=` for pooled multi-dataset input,
  `run_cdnots(skeleton_early_stop=True)` (opt-in faster skeleton) and
  `run_cdnots_plus(c_condition="always")`.
* Plotting: `set_theme("dark")` / `plot_theme(...)`, `node_layout="auto"` (no
  Graphviz needed), self-loops, latent nodes and highlighting in `plot_graph` /
  `compare_graphs`, `plot_lag_metrics(style=...)`, and `undirected=` / `conflict=`
  for `o-o` / `x-x` marks in the evaluation plots.
* `evaluate_pag`, `temporal_bootstrap(retain_graphs=False)`,
  `PeltRegimeDetector(dense_labels=True)`, `result.algorithm`.
* CLI: `--index-col`, compressed CSV and TSV input, `causal-ts plot --node-size
  --positions --self-loops`.
* Python 3.15 support.
* Docs: a rebuilt `tutorial.ipynb`, an *Extending causal-ts* guide with plugin
  examples, a *Converting graphs* page, a Visualization gallery section, new
  notebooks (`ci_backends`, `plotting_interactive`, `lead_lag_profile`) and
  "Open in Colab" badges.

### Changed

* CDNOTS / CDNOTS+ `pvalue_matrix` holds each link's largest p-value over the
  conditioning sets tested (the one that decides the link); it held the smallest.
* `inspect_df` / `causal-ts inspect` call data nonlinear when one lagged pair is
  significant after correcting for all pairs (Simes over polynomial F and HC3 Wald
  tests), not when RESET rejects in more than 20% of pairs: far fewer false flags on
  linear data and many more nonlinear systems caught. Its variance-dependence and
  latent-factor checks now run on data with a few gaps (linearly interpolated),
  which can change the recommendation.
* Faster on the CPU: numba kernels for `cmiknn` / `cmiknn-mixed`, a partial
  eigensolve for `kci`, faster `linsig`, `splitkci`, `gcm`, `wgcm`, `raft`, `rift`,
  O(n²) memory for `dfcit` and SplitKCI's wild bootstrap, set-lookup background
  knowledge (`allowed_lags` at d = 50 went from 342 s to 4.3 s), CLI startup from
  2.8 s to 0.6 s, and `pathwise_effects` about 20× faster. p-values are unchanged.
* `CMIknn` runs its shuffle test as tigramite's does, so both backends agree for a
  seed; seeded conditional p-values change. On the torch backend, `gcmi` p-values on
  tied data change (its jitter now comes from NumPy), and inside PCMCI the `gcm`,
  `pcm` and `wgcm` p-values change slightly (each query's lag depth sets the
  cross-fitting embargo).
* `chisq` / `gsquared` return the conditional mutual information as their
  statistic (was 0.0). Their p-values are unchanged, but strength-based ordering,
  and graphs from searches that cap the conditioning sets tried, may change.
* `apply_confounding` closes every latent path in `ground_truth_ancestral`, not
  only single hidden nodes; each latent keeps two observed children and
  `confound_fraction` is now a share of what can be hidden, so the same arguments
  can give a different benchmark dataset.
* `compute_association_matrix` / `corrplot` with `metric="dcor"` or a callable use
  pairwise-complete rows; a callable now gets each pair's complete rows as
  compacted arrays, so a lag- or order-dependent callable must handle gaps itself.
* CI-test constructors warn about keyword arguments they ignore.
* Plotting defaults: `plot_graph` sizes nodes to fit their labels, lag labels sit on
  a halo, `corrplot` sizes numbers by magnitude, C nodes get their own colour, and
  without Graphviz the Graphviz layouts fall back to `"auto"` instead of a circle.
  The previous looks stay available through parameters.
* `LucidResult.factor_loadings` rows have a fixed sign;
  `FeatureSelectionResult.to_design_matrix` drops only the leading rows it needs.
* Cedar's `forbidden=` / `required=` lists and
  `CausalKnowledge.add_forbidden_edge` / `add_required_edge` are deprecated (removal
  planned for 0.31); use `knowledge=`.
* The test suite runs in parallel by default (`pytest -n auto`).

### Fixed

* KCI's bootstrap null: stable across eigensolver changes, and no longer leaves the
  largest eigenvalues out at large T (which returned p = 0 on true nulls).
* CDNOTS phase 3, KCI, SplitKCI and LinSig no longer crash on Linux (MKL) with
  2895+ rows or on CUDA when a float32 eigensolve fails.
* `CMIknn` no longer under-estimates its statistic on CUDA or above 4096 rows;
  `ParCorr`'s least-squares paths run in float64; `gcmi` handles redundant
  conditioning columns; `fisherz` fits an intercept; constant columns give p = 1 in
  `kci`, `cmiknn` and `fisherz`.
* CI caches: GPU and CPU results are keyed apart, the default `data_hash` hashes
  the array contents (large arrays used to collide), GRACE's skeleton cache keys on
  the data, and cached p-values read back exactly.
* Cedar lag selection no longer loses every lag to one NaN p-value; CDNOTS with
  `stable=False` removes every pair forbidden in both directions.
* `discover --json` and `summary.json`: every edge has a `mark` (`o-o` for
  unoriented lag-0 edges), C-node edges are named and flagged, and
  `edge_marks.npy` is written for every algorithm (#276).
* `iterative_causal_impute` regresses on the Markov blanket at the right offsets;
  `var_em_impute` handles constant, all-NaN, duplicate and non-numeric columns.
* Data input: pandas nullable numeric columns, single-series inputs to the
  stationarity helpers, non-numeric columns (a clear usage error), and the `dowhy`
  subcommands read data the way `discover` does (a date column gave an effect of
  exactly 0, #260).
* Clear errors instead of silent misbehaviour for: negative `max_lag`, significance
  levels outside (0, 1), unknown Cedar options, unknown KCI / RCoT / LinSig `approx`,
  invalid SplitKCI / DFCIT options, graph shape mismatches in `shd_*` and
  `precision_recall_3d`, unknown dependency functions and `var_names` of the wrong
  length.
* Regimes: no regime is invented for a row with a missing indicator, failed
  segments are reported (and `aggregation="weighted"` counts only the samples of
  successful segments), `aggregate_majority` keeps edges at exactly the threshold,
  and `extract_segments` applies `min_length` to the run itself.
* `CausalForecaster`: subset forecasts no longer turn NaN, lagged-only graphs
  forecast with the default settings, and the forecast index continues the input's.
* `detect_confounded_clusters` tests all three tetrads; `load_dataset` registers
  every generator; `plot_interactive` renders in Colab; `plot_theme` keeps
  interactive mode; concurrent CLI runs no longer share an output directory.
* Many smaller fixes across CDNOTS, Cedar, GRACE / REAP, LUCID, the CI tests, the
  CLI and plotting.

## [0.28.1]

### Added

* Score-based methods in `causal-ts discover` and `discover_df`: `lges`, `tges`, `ges`,
  `lasso-var`, `granger`, `varlingam` (returns a `BaselineResult`). `run_grace` and
  `run_reap` accept a result as `candidate_graph`.
* `plot_lag_dependence` / `compute_lag_dependence`: per-lag dependence of every pair from
  raw data, optionally parent-adjusted (`adjust="parents"`) and marked against a
  `true_graph`.

### Changed

* `compare_graphs` places its legend at `"best"`; lag-function grids get clearer axis labels
  and `wrap_labels=`.
* CI also runs the core tests on macOS and Windows and reports coverage.

### Fixed

* With statsmodels 0.15, `CausalForecaster`'s fallback model fits its AR candidates again; a removed
  `AutoReg` argument made them fail silently, so only exponential smoothing was chosen.
  `CausalForecaster.fit` now emits a `RuntimeWarning` when every AR candidate fails to fit.
* `CausalForecaster.predict` keeps each prediction on its own row after a missing value
  (later predictions were shifted one row).
* `HMMRegimeDetector` stays within its switch budget; `LeveneRegimeDetector` raises on an
  unknown `method`.
* Plotting: `plot_time_series_graph(order="auto")` handles lag-0-only and 4-D graphs,
  `node_layout="random"` works, and `setup_matrix(lag_array=...)` works with the default
  `x_base`.
* Cedar with `include_C=True` keeps lagged edges whose strongest lag is 0, and MCI pruning
  no longer conditions on the edge's own target (lag-0 pairs can now be `o-o`).
* CPU `parcorr` gives p = 1 for a constant column instead of NaN (#111).
* The CPU `cmiknn` cache key includes every setting that changes the p-value.
* Clear CI-test caches (`cache_dir`) written before this release: they may hold the NaN
  `parcorr` results or `cmiknn` results under the wrong settings.
* `discover --json` / `deconfound --json` print only the JSON to stdout.
* `extract_subgraph` reads lag-0 `<--` / `<-o` marks as reversed edges;
  `tigramite_graph_to_binary` reads `bytes` mark graphs.
* `compare_graphs`, `plot_lag_metrics` and `plot_pvalue_distribution` no longer count `<->`
  as an edge and reject a ground truth with any mark other than `-->` / `<--`.
* No statsmodels `adfuller` `FutureWarning` from `inspect`; no blank lines in CI-test caches
  on Windows; `__version__` is `0+unknown` (not `0.14.0-dev`) in an uninstalled checkout.

## [0.28.0]

### Added

* `run_grace` and `run_reap` refine any directed candidate graph (`candidate_graph=`) or a
  CDNOTS graph: GRACE with L0 Hard Concrete gates, REAP with a spline partial-F
  grow-shrink (`contemporaneous=True`, `effect_floor="adaptive"`); CLI
  `discover --algorithm reap`. New GRACE options: grow rounds (`grow_rounds`,
  `grow_variance`, ...), an F-tested autoregressive head (`ar_path`),
  `gate_threshold="auto" | "li"`, `lambda_rule`, `effect_floor`, `data_transform`,
  `noise_model`, with matching `GraceResult` fields.
* CI tests `gcm`, `wgcm`, `pcm` (residual score) and `raft`, `rift` (random-feature
  F-tests); `order_independent=True` on `KCIGPU`, `LinSigCIGPU`, `GCMIGPU`, `CMIknnGPU`
  and `CMIknnMixedGPU`.
* CDNOTS+ options, off by default: `lag0_orient="lingam"` orients undirected lag-0 edges
  (bootstrap-checked DirectLiNGAM, linear mechanisms); `addback_alpha` / `veto_alpha` /
  `alpha_mci` grow and prune lagged links (`result.lag_refinements`);
  `return_prefix=True` with `finish_cdnots_plus()` reuses one skeleton.
* CDNOTS / CDNOTS+: `majority_gamma` (ambiguity band for the majority collider rule) and
  `run_cdnots(collider_search="full" | "sepset")`.
* Rendering of undirected lag-0 edges is chosen after discovery: `to_binary(undirected=,
  conflict=)`, lossless `to_marks()`, `plot(undirected=)`, and the same on the tigramite
  converters (`cg_tig` unchanged). `evaluate_graph()` adds `*_lag0`, `*_lag0_adj` and
  `*_lagpos` metrics.
* `run_lucid(pervasive_lagged="factor_adjusted")`: opt-in factor-adjusted lagged edges on
  the pervasive route.
* `check_variance_dependence` (variance-only lagged parents), feeding new `inspect` facts
  and `recommendation["refine"]`; `merge_lag0`.
* `corr_table()` and `pairs_panel()`.
* Opt-in generator fixes: `henon_chain(bounded_start=True)`,
  `topology_scp(coef_pools="fixed")`, `RegimeConfig(threshold_rounding="ceil")`.
* Example notebooks `ci_test_selection` and `dowhy_latent_confounders`.

### Changed

Results can change for:

* CDNOTS / CDNOTS+ lag-0 orientation: Meek R1 runs to closure, collider votes condition on
  correctly shifted parents, ambiguous triples and NaN scores stay undirected, collider
  cycles keep their true edges. Also CDNOTS+ with `include_C=True` and `lag_verify=True`.
* `run_cdnots_plus` wraps discrete-unaware CI tests in `StratifiedCIT`, like `run_cdnots`;
  neither wraps `chisq` / `gsquared` (`discrete_cols=[]` restores the old behaviour).
* A one-sided lag-0 forbid keeps the adjacency; forbid both directions to remove it.
* GRACE defaults to its paper configuration (rank transform, Student-t likelihood,
  `lambda_rule="xcorr"`, one grow round, autoregressive head, `gate_threshold="auto"`,
  `effect_floor=1-exp(-0.02)`). A supplied `skeleton=` is a starting point;
  `grow_rounds=0, ar_path=False` keeps the result inside it.
* `recommend_config`: always CDNOTS; the CI test follows the data (`cmiknn-mixed-gpu`,
  `rcot`, `raft`, `parcorr-gpu`), with a GRACE or REAP refinement.
* LUCID and `inspect` place the Marchenko-Pastur edge from residual degrees of freedom, so
  routing and `n_factors` change on wide panels.
* `DFCITGPU`: the bandwidth scales with |Z| and uses leave-one-out smoothing; the automatic
  block length is sqrt(n) of the tested rows; the CLI and `discover_df` pass it their alpha.
* `sigkci` / `SigKCIGPU` are renamed `linsig` / `LinSigCIGPU` (old names deprecated) with a
  kernel-scaled `ridge`; `RCOTGPU` defaults to `num_f2=min(25, floor(sqrt(T)))`,
  `n_avg=1`, `seed=42`; `ParCorrGPU.__call__` reads the cached covariance (5.8x faster for
  scalar callers).
* `causal-ts -s` seeds the CI test, and disk-cache keys include every result-shaping
  setting, so old caches miss. `discover -a cdnots+` defaults `--alpha` to 0.01.
* `run_regime_discovery` counts lag-0 edges in the segment vote; `to_design_matrix` drops
  lagged children (with a warning); `inspect` skips non-numeric columns.
* Cedar `pvalue_matrix` is NaN (JSON `null`) for untested self-loops and required edges.

API:

* Keyword-only: `orient_margin`, `legacy_mci_conds`, `routed_deconfound` options after
  `arch_alpha`, and `run_cdnots_gated` arguments after `lambda_cv`.
* `discover_df(ci_test=)` reaches GRACE, GRACE-SS and REAP; `create_ci_test` ignores
  `device` for CPU-only tests; `causalts.__all__` drops import helpers; Cedar's
  `max_prune_path` is deprecated.

### Fixed

* CDNOTS / CDNOTS+ background knowledge: required lag-0 edges are oriented and never
  tested away (time-shifted copies included); edges forbidden both ways are removed; the
  forbidden-ancestor cleanup keeps required edges; `ancestral_violations` reports
  unsatisfied constraints.
* CDNOTS+: `pvalue_matrix` dropped lagged tests and transposed lag-0 ones; `max_conds_*`
  kept the lowest-indexed parents instead of the strongest; a gapped `lag_list` read the
  wrong lags; a C column was taken as a collider middle; lagged `o-o` / `x-x` and C edges
  rendered wrongly.
* Discrete data: `StratifiedCIT` / `CMIknnMixedGPU` lag structure, missing values, cache
  keys and permutation null; misaligned discrete columns with `include_C=True`; a crash
  with `--ci-test cmiknn-mixed-gpu` (now rejected for CEDAR and GRACE-SS); boolean columns.
* CI tests: infinite input raises `ValueError`; `ParCorrGPU` stale cache after replaced
  data and ill-conditioned batch tests (#74); `GCMIGPU` with multivariate X or Y;
  randomised nulls honour `seed`; `RCOTGPU` order dependence; `LinSigCIGPU` reuse across
  lag layouts; `DFCITGPU` over-rejection with |Z| >= 2 and the CLI's fixed block length.
* GRACE `run_ci_skeleton(include_C=False)` treated the last variable as C; a core-only
  install failed to import (undeclared `six`).
* `causal-ts evaluate` / `--ground-truth` trimmed extra lags; `shd_2d` / `shd_3d`
  counting; graph comparison plots with lag-0 mirror marks or one variable;
  `run_tigramite(method="pc_stable")` returned an empty graph; `select_features` C-label
  collisions.
* `sensitivity_analysis()` and `routed_deconfound(keep_undirected=True,
  pervasive_base="tetrad")` no longer raise; `ChangePointRegimeDetector.assign` on
  pandas 3; `generate -s 0`; `check_linearity` on long lags; read-only input warnings;
  docstring and CLI help errors.

## [0.27.0]

### Added

* **LUCID** (`causalts.confounders`) — regime-adaptive deconfounding for causal discovery
  under latent confounders. `run_lucid(df, max_lag)` diagnoses whether latent confounding
  is sparse or pervasive from the residual spectrum (against a Marchenko–Pastur no-factor
  null) and applies the matching correction, returning a `LucidResult`. Every
  `CausalResult` now also exposes `.deconfound()`, `.tetrad_filter()`, and `.pds_filter()`
  so LUCID (or a fixed-strategy comparator) can be applied to a graph already discovered
  with any algorithm, without re-running the skeleton search. See the new
  [Unobserved Confounders (LUCID)](examples/latent_confounder_detection) tutorial and the
  `causalts.confounders` API page.
* **DoWhy effects bridge.** `validate_transition_graph()` and `history_sufficiency()`
  validate a lag-embedded graph (replacing the deprecated `falsify_graph()`);
  `refute_effect()` and `sensitivity_analysis()` stress-test an estimate;
  `build_identification_artifacts()` / `build_transition_artifacts()` hand back a graph
  and the frame it belongs with, for driving DoWhy directly. All are on the result
  objects, and `causal-ts dowhy validate --test` exposes the validators from the CLI.
* `corrplot(..., diag="glyph")` — renders the diagonal as an ordinary cell,
  using the same `method` and colormap as the rest of the matrix. Intended for
  *directed* matrices (a cause→effect adjacency or an edge-stability matrix),
  where the diagonal is real data such as a self-loop rather than the trivial
  1.0 of a correlation matrix. Significance markers and confidence-interval
  overlays are still skipped on the diagonal.

### Fixed

* **Breaking.** `estimate_effect()` reported an unadjusted regression as an identified
  causal effect — a lagged treatment had no parents, so no backdoor path was found. The
  graph is now unrolled and the adjustment set verified against the fitted estimator.
  ATEs change.
* **The GES, LGES and TGES baselines were substantially understated.** `ges_discovery`
  read causal-learn's adjacency matrix with the endpoints transposed, and the vendored
  GES search behind `lges_discovery` / `tges_discovery` had a broken CPDAG construction
  that stopped LGES far short of convergence. Both are fixed and now apply temporal
  background knowledge; F1 on `baseline_comparison` moves from 0.125–0.522 to 0.636–0.949.
  Any prior comparison against these baselines understates them.
* `refute_effect()` no longer reports an uncomputable refutation as a failure, and
  `refute_structure()` returns `p_value` and `adjusted_p_value` separately. DoWhy's
  renamed identification APIs are bound by capability, not version.
* `causal-ts ci-test-info --test <name>` now shows only the selected test's
  summary instead of the full guide. Registered tests without a guide section
  report a clear error; the default and `--test all` output are unchanged.
* The CI test selection guide now covers all registered tests. `parcorr`,
  `cmiknn`, `cmiknn-mixed-gpu`, `fisherz`, `chisq` and `gsquared` had no entry,
  so `ci-test-info --test <name>` failed for them. The `cmiknn-gpu` entry also
  now notes that its permutation null stops early.
* `priority=3` and `priority=4` (collider strength ordering) now raise `ValueError`
  at the entry point, instead of failing with an `AttributeError` from inside
  causal-learn after the skeleton search. They score each conflict over the full
  powerset of the endpoints' neighbours — exponential in node degree — and were
  never wired to a CI test. Use `priority=1` (abstain) or `2` (keep first).
* `detect_subsampling` raises `ValueError` on a 1-D or single-variable input, instead of
  failing inside NumPy with `LinAlgError: 0-dimensional array given`.
* The generator in the *Unobserved Confounders (LUCID)* tutorial injected its true lag-1
  edges after the recursion instead of inside it, so the simulated data did not match the
  ground truth the notebook scored against.
* `corrplot` dropped the right and bottom edges of its grid border. All axes
  spines are hidden, and the border was drawn with `axhline`/`axvline` at
  exactly the axis limits, so half of each boundary line fell outside the clip
  box. The border is now an unclipped rectangle and all four edges render.
* `corrplot(..., colorbar=False)` was ignored for the colour-only glyph methods
  (`"color"`, `"shade"`), which silently overrode an explicit argument and
  forced callers to use `cl_pos="n"` instead. `colorbar=False` now suppresses
  the colorbar for every method.
* Documentation: the "New in v0.26" banner linked to the example notebook with a
  path relative to the site root, but the banner renders on every page — from
  anything below the root (`examples/`, `api/`, `getting_started/`) it resolved to
  a nonexistent nested path and 404'd. The link is now resolved per page.

### Changed

* **`run_cdnots_plus` defaults changed — this can change results for existing
  callers that don't pin these parameters explicitly.** `run_cdnots_plus` now
  follows PCMCI+'s conventions more closely: colliders that conflict during
  orientation are abstained on rather than tie-broken (`priority=1`, was `2`),
  MCI conditioning excludes only the exact tested lag rather than every lag of
  a variable (`legacy_mci_conds=False`), the nonstationarity sink search stops
  when candidates aren't clearly separated rather than always committing
  (`orient_margin=0.1`, was unconditional), and the default significance level
  is `alpha=0.01` (was `0.05`), matching PCMCI+ and empirically better for
  CDNOTS+ (plain `run_cdnots` is unaffected and keeps `alpha=0.05`). In
  aggregate these changes track PCMCI+ much more closely on stationary and
  latently-confounded data while widening CDNOTS+'s advantage over plain
  CDNOTS where nonstationarity is real. Pin the old values explicitly
  (`priority=2, legacy_mci_conds=True, orient_margin=0.0, alpha=0.05`) to
  reproduce prior behavior.
* `causalts.ci_tests.SigKCIGPU` no longer uses the optional `sigkernel`
  package: it crashed with a buffer dtype mismatch whenever `sigkernel` was
  installed, and measured slower than the existing pure-torch fallback at the
  path lengths this test uses. `SigKCIGPU` now always uses that fallback.

* The `guided_discovery` example notebook is now `agentic_discovery` ("Agentic
  Causal Discovery"), naming it after the `causal-ts-discovery` agent skill whose
  workflow it walks through. The old `examples/guided_discovery.html` URL is gone;
  the page is at `examples/agentic_discovery.html`.

## [0.26.0]

### Added

* `causal-ts-discovery` agent skill (Claude Code / OpenAI Codex) shipped in the package for model-driven causal discovery
* `causal-ts inspect <file>` — data-health facts plus an algorithm / CI-test / C-preset recommendation and a cost class (JSON)
* `causal-ts discover --json` — echoes the run summary, a named edge list, and a `diagnostics` block (density, self-loops, contemporaneous/lagged counts, hub in-degree, `empty` / `saturated` flags) to stdout
* `causal-ts discover --validate` (with `--n-bootstrap` / `--window-frac`) — temporal-bootstrap edge-stability check
* `causal-ts discover --pvalues` — opt-in p-value matrix in the output (off by default as a high-dimensional memory safeguard)
* `causal-ts install-skill` — install the skill into `~/.claude/skills` and `~/.agents/skills`
* `.claude-plugin/` manifests — the skill can also be added as a Claude Code plugin from a checkout
* `include_C` and `c_preset` for GRACE — `run_cdnots_gated`, `run_stability_selection`, `run_ci_skeleton`, and `causal-ts discover --algorithm grace/grace-ss` now let you configure the C node of the skeleton GRACE refines, rather than always building one with the `linear` basis. `include_C` defaults to `True` (the previous behaviour); multi-column presets such as `linear+sin` are supported end to end.
* Public Python entry points `inspect_df`, `recommend_config`, `discover_df`
* Observed-data (non)stationarity detection (ADF + KPSS) and trend-form detection for C-preset selection
* Multi-format data reader (csv / parquet / feather) with an optional `parquet` extra
* `guided_discovery` example notebook — the inspect → recommend → discover → interpret workflow end to end (renamed to `agentic_discovery` after release; see Unreleased)
* Causal feature selection — `select_features` for O(d) single-target discovery (`causalts.feature_selection`)
* Correlation / association plots — `corrplot` and `compute_association_matrix` (`causalts.plotting`)
* Temporal-subsampling detection — `detect_subsampling` and `DetectionResult` (`causalts.utils`)

### Fixed

* `causal-ts discover --algorithm cdnots+` was an accepted choice with no dispatch branch — it produced no graph and exited successfully. CDNOTS+ now runs (and honours `--impute`).
* `--c-preset` was never forwarded to `run_cdnots`, so every CDNOTS run silently used the default `linear` basis regardless of the flag.
* `--no-c` had no effect on GRACE, whose skeleton always included a C node.
* `discover_df` silently dropped `alpha` for CEDAR and dropped `alpha`, `include_C`, `c_preset`, and `ci_test` for GRACE. Everything it can honour is now forwarded, and anything it cannot raises instead of being ignored. `alpha` now defaults to `None`, meaning "use the algorithm's own default", so CEDAR keeps its 0.01 thresholds.
* `discover --validate` ran its bootstrap windows without the main run's `--impute` settings, so persistence was measured under a different configuration than the graph it annotated.
* GRACE high-dimensional memory usage in `run_cdnots_gated`
* Documentation: the README CI-test table listed `linsig`, which the package does not ship — the path-space test is `sigkci`
* Documentation: the GRACE examples in the algorithms guide unpacked a tuple, but `run_cdnots_gated` / `run_stability_selection` return a `GraceResult`; copying them raised `TypeError`
* Documentation: absolute-value notation in two docstrings was parsed as an RST substitution reference, producing errors in the docs build

## [0.25.2]

### Fixed

* Documentation build: aliased the `importlib.metadata.version` import in
  `docs/conf.py` so it no longer shadows Sphinx's `version` config (had failed
  the Read the Docs build with a `TypeError` in the inventory dump)
* Restored the API Reference example notebook link (moved the symlink to
  `docs/examples/api_reference.ipynb`)
* Version switcher now reports v0.25.2

### Added

* CDNOTS algorithm — constraint-based causal discovery with nonstationarity-based orientation
* CDNOTS+ algorithm — PCMCI+-style two-phase skeleton for improved precision on dense graphs
* CEDAR algorithm — scalable pairwise discovery with automatic lag selection
* GRACE algorithm — hybrid neural gates with L0 regularization for high-dimensional settings
* 8 GPU-accelerated conditional independence tests (KCI, SplitKCI, DFCIT, SigKCI, RCOT, ParCorr, CMIknn, GCMI) plus StratifiedCIT and CMIknnMixedGPU for mixed data
* CLI (`causal-ts`) with `discover`, `generate`, `evaluate`, and `plot` commands
* DoWhy integration for causal effect estimation, counterfactuals, and root-cause analysis
* Comprehensive documentation and example notebooks
* Synthetic data generators (nonstationary, mixed discrete-continuous, Lorenz-96)

[unreleased]: https://github.com/bloomberg/causal-ts/compare/v0.29.0...HEAD
[0.29.0]: https://github.com/bloomberg/causal-ts/compare/v0.28.1...v0.29.0
[0.28.1]: https://github.com/bloomberg/causal-ts/compare/v0.28.0...v0.28.1
[0.28.0]: https://github.com/bloomberg/causal-ts/compare/v0.27.0...v0.28.0
[0.27.0]: https://github.com/bloomberg/causal-ts/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/bloomberg/causal-ts/compare/v0.25.2...v0.26.0
[0.25.2]: https://github.com/bloomberg/causal-ts/compare/v0.25.1...v0.25.2

<!-- textlint-enable -->
