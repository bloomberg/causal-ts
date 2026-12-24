# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- textlint-disable -->

## [Unreleased]

### Added

* One-file HTML report of a discovery run: `result.report(path, df=None, ...)`
  and `causal-ts discover --report` (optionally with the interactive viewer,
  `--report-interactive`). Settings, data-health facts, the graph, an edge table
  and a p-value histogram, with no external CSS or JavaScript by default.
* `result.explain_edge(source, target, lag=None)` on CDNOTS, CDNOTS+ and Cedar
  results: why an edge is present or absent and how it was oriented, read from
  what each stage recorded (nothing is re-tested).
* Graph converters: `result.to(fmt)` and `causalts.convert` export a result or a
  bare graph to networkx, tigramite, causal-learn, DOT, GraphML, an edge table
  or JSON, with `from_*` importers.
* `result.algorithm` records the producing algorithm by its CLI name.
* `causalts.utils.pag_metrics.evaluate_pag`: score a PAG endpoint by endpoint.
* `run_jpcmciplus`: a wrapper for tigramite's J-PCMCI+, and `run_lpcmci` exposes
  LPCMCI's cost options (`max_pds_set`, ...).
* `block_id=` on `run_cdnots` and `run_cdnots_plus` for pooled multi-dataset
  input: the lag embedding shifts within blocks, so no row spans a seam.
* `run_cdnots_plus(c_condition="always")` conditions every CI test between
  observed variables on the lag-0 C columns.
* Synthetic stochastic-process datasets where value-based CI tests fail
  (`causalts.synthetic_data.process_datasets`).
* Docs: an *Extending causal-ts* guide (`docs/extending.md`) with runnable
  plugin examples in `examples/extending/` (a custom algorithm, a custom CI
  test, a small benchmark), and a *Converting graphs* page (`docs/convert.md`).
* Docs tooling: `docs/scripts/run_notebooks.py` executes the example notebooks
  (a fast set by default), `check_version.py` checks the version the docs show,
  and `check_internal_links.py` checks links between pages. A strict docs-build
  workflow (`sphinx-build -W`) runs on pull requests.
* `load_dataset("tutorial")` (`tutorial_system`): the six-variable system
  behind the rebuilt tutorial, with one lag-0 link, one nonlinear link, a time
  trend in one variable and a planted lagged effect whose true value is
  returned. `tutorial.ipynb` is rebuilt around it: inspect, discover, read
  and score the graph, a CI-test overview, CDNOTS+ with REAP, background
  knowledge and one native effect estimate; it runs in seconds on a CPU.
* "Open in Colab" badges on the example notebooks. A first code cell installs
  causal-ts from the GitHub `main` branch, with the extras the notebook needs,
  only when it runs in Google Colab.
* `generate_scp`, a benchmark generator for structural causal processes: one
  call sets the mechanism (linear, nonlinear, MLP, threshold, spline,
  interaction), the topology, the noise regime, latent confounding, an optional
  interaction add-on, interventional blocks and three coefficient knobs
  (`auto_range`, `no_self_frac`, `coupling_scale`). All options are off by
  default. Also `generate_noise_scp`, `subsample_scp`, `select_common_seeds`
  and `make_confounding_plan`.
* `causalts.plotting.plot_interactive` and `CausalResult.plot_interactive()`:
  an interactive graph viewer (Cytoscape.js from a pinned CDN build with an
  SRI hash, or a local copy via `js_source=` for offline pages). Summary mode
  merges the lags of one link into one labelled edge; time-series mode shows
  `X(t-k)` columns. Hover tooltips list each lag's mark and statistics; search,
  lag and threshold filters, neighbourhood highlighting and a C-node toggle; a
  settings panel (theme, sizes, label position, edge colour by statistic,
  layout); PNG and HTML export, and exported positions reusable through
  `load_positions`. Renders inline in Jupyter and saves to one HTML file. No new
  dependency. New example `plotting_interactive.ipynb`; the tutorial and the API
  reference notebook demo it.
* A NumPy backend for the array CI tests (`ParCorr`, `GCMI`, `KCI`, `SplitKCI`,
  `RCoT`, `DFCIT`, `LinSig`, `CMIknn`, `CMIknnMixed`): `backend="auto"` (the
  default), `"numpy"` or `"torch"` on the classes and `create_ci_test`, and
  `causal-ts discover --ci-backend`. `"auto"` runs NumPy on the CPU and torch
  on a GPU. New example `ci_backends.ipynb`: choosing, pinning and recording the
  backend, and how close and how fast the two are on the CPU.
* `device="auto"` for the array CI tests: the first call times a few CI tests on
  CPU and CUDA and keeps the faster device. `probe_device` and `device_record`
  report the choice. With `device=None` (the default) on a CUDA machine, `kci`,
  `splitkci`, `cmiknn`, `cmiknn-mixed` and `dfcit` move to CUDA only above
  per-test row counts where CUDA was faster.
* `parcorr-hac` (`ParCorrHAC`): partial correlation with a HAC (Bartlett) variance,
  for autocorrelated or heteroskedastic residuals where `parcorr`'s t-test is
  over-confident.
* `resolve_ci_test(name)` returns a `CITestSpec` (registry name, the name as given,
  and whether the test is linear, takes `discrete_cols` or is expensive);
  `ci_test_class(name)` gives the class; `list_ci_tests(aliases=True)` also lists
  the former names. `register_ci_test` takes `override=`, `linear=`,
  `auto_discrete_cols=` and `expensive=`.
* The PCMCI wrappers take `"tigramite:<name>"` (e.g. `"tigramite:parcorr"`,
  `"tigramite:cmiknn"`) for tigramite's own CI test, in Python and in
  `causal-ts discover --ci-test`.
* `CMIknn` (`"cmiknn"`) takes `knn=` as an alias of `k=`, and `workers=` (numba
  threads for the neighbour counts).
* `causal-ts discover --knowledge PATH` reads background knowledge from a JSON
  file (forbidden and required edges with lag ranges, exogenous and sink
  variables, tiers, ancestor constraints) and passes it to `cdnots`, `cdnots+`,
  `cedar`, `grace`, `reap`, `lges`, `tges`, `ges`, `pcmci` and `pcmciplus`,
  including every `--validate` window. Unsupported constraint kinds,
  unknown variables and algorithms without knowledge exit 2 before anything
  runs. `summary.json` records the knowledge and a `knowledge_check` of the
  result. New `CausalKnowledge.from_dict` / `to_dict` read and write that
  JSON shape, and `CausalKnowledge.variable_names()` lists the variables the
  constraints mention (#262).
* `causalts.experimental.leadlag` (experimental): post-discovery timing of
  discovered edges. `lead_lag_profile` (also `result.lead_lag_profile()`) gives each
  lagged edge its best predictive lag, a lag-score surface over time and lag, and a lag
  path that follows a drifting lag and abstains where no lag wins; `lag_instability`
  scores whether the lag changes (a bootstrap tail score under a constant-lag fit, not a
  calibrated p-value; `evidence="pearson"`, `"partial"`, `"poly"` or `"auto"`);
  `phase_lag_table` finds lags set by a cycle such as the calendar month;
  `sticky_hmm_lags` and `tv_distributed_lag` are model-based baselines;
  `run_validation_suite` runs the synthetic stress tests. A predictive lag is not a
  physical or causal delay.
* Lead-lag plots in `causalts.plotting`: `plot_lag_path`, `plot_lag_probability` and
  `plot_phase_links` (rows of arrows, or `layout="ring"` with source phases outside and
  target phases inside, each arrow turning clockwise by its lag; options `scale=`,
  `cmap=`, `colorbar=`, `inner_radius=`, `ring_labels=`), plus
  `phase_links_from_table` and `phase_links_from_lags`. New example notebook
  `examples/lead_lag_profile.ipynb`, a section in the plotting notebook, and a
  "Post-Discovery: Lead-Lag Profiles" section on the Algorithms page.
* Multiple imputation for missing values: `impute="mi"` in `run_cdnots`,
  `run_cdnots_plus`, `run_cedar` (experimental), `run_pcmci` and `run_pcmciplus`, and
  `--impute mi` in the CLI. `causalts.imputation.mi_impute` draws completions from a
  Bayesian VAR and `MIPooledCIT` pools each CI test over them (Rubin's rules for
  `ParCorr`; experimental pooled p-values for the nonlinear tests). Assumes data
  missing at random. `causalts.imputation` is now a package (same imports) with
  `mi_bands`, an experimental spline imputer and `plot_imputation`.
* `run_pcmci` and `run_pcmciplus` take `impute="pairwise_complete"`, `"mi"` or
  `"var_em"`, as do `discover_df` and `causal-ts discover --impute` for `pcmci` and
  `pcmciplus` (`lpcmci` stays `var_em` only); the default still raises on NaN. With
  `"mi"`, `pc_alpha` must be a single value.
* `CIUntestableError`: an explicit status for a CI query that cannot be tested (too
  few complete rows, a numerical failure), raised by the CI tests in strict mode.
* `PeltRegimeDetector(dense_labels=True)`: when PELT finds no more segments than
  `n_regimes`, the segments' distinct mean levels are labelled `0, 1, ...` in increasing
  order instead of by quantile bin (which gives one segment `n_regimes - 1`), with a `UserWarning`
  when there are fewer levels than `n_regimes`. Off by default (#196).
* `TigramiteResult` (`causalts.tigramite_result`), a `CausalResult` for tigramite runs:
  `run_pcmci`, `run_pcmciplus` and `run_lpcmci` return it with `return_result=True`
  (the `(G_hat, info)` tuple stays the default). It has `.plot()`, `.to_marks()` with
  tigramite's own marks, and the DoWhy bridge (see `bridge_policy`).
* `pcmci`, `pcmciplus` and `lpcmci` for `causal-ts discover --algorithm`, `discover_df`
  and `run_algorithm` (optional `tigramite` extra). `--alpha`, `--ci-test` and the
  edge marks in `summary.json` are covered under "Tigramite methods" in the CLI docs.
  These names are now built in: an entry-point plugin registered as `pcmci`,
  `pcmciplus` or `lpcmci` is ignored (with a warning) and should be renamed.
* `temporal_bootstrap(retain_graphs=False)` keeps only a running sum of the run
  outputs instead of every graph, so memory no longer grows with `n_bootstrap`;
  `persistence` is the same and `graphs` is `None`.
* Python 3.15 support. CI tests 3.14 and 3.15 with every extra except `dowhy`, which
  does not support Python 3.14 yet.
* `compare_graphs`, `plot_lag_metrics` and `plot_pvalue_distribution` accept
  `undirected=` and `conflict=` for discovered `o-o` and `x-x` marks:
  `"drop"`, `"bidirected"` (the default, so existing results are unchanged) or
  `"adjacency"`, which draws the edge undirected and scores it as a correct
  adjacency with unknown orientation. `plot_lag_metrics` reports separate
  adjacency precision / recall / F1, TP / FP / FN and SHD rows.
* `node_layout="auto"` in `compare_graphs`, `plot_graph` and `compute_node_positions`:
  starts from neato (if Graphviz is installed) and Kamada-Kawai, then moves nodes to cut
  edge crossings and edges passing close to other nodes; works without Graphviz.
* `compare_graphs(show_self_loops=True)` and `plot_graph(show_self_loops=True)` draw
  lagged self-links as loops in the widest gap between each node's edges, as thin as
  missed edges (`self_loop_linewidth`); off by default. `compare_graphs(legend_loc="below")`
  puts the legend under the graph so it never covers an edge.
* `--index-col NAME_OR_POSITION` on `causal-ts inspect`, `discover` and `deconfound`
  reads a column (e.g. a date) as the index instead of as a variable;
  `read_dataframe(path, index_col=...)` does the same in Python (#130).
* `read_dataframe` and the CLI read compressed CSV (`.csv.gz`, `.csv.bz2`, `.csv.zip`,
  `.csv.xz`, `.csv.zst`) and tab-separated `.tsv` files (#128).
* `CausalKnowledge` (the new name of `AncestralKnowledge`, which still works), passed as
  `knowledge=`, is the one way to give background knowledge to CEDAR, CDNOTS / CDNOTS+,
  `run_pcmci` / `run_pcmciplus`, `lges_discovery` / `tges_discovery` / `ges_discovery`,
  GRACE and REAP. `forbid_edge(cause, effect, lags=None)` and
  `require_edge(cause, effect, lags=None, quantifier="any")` take a lag, a range or every
  searched lag; `quantifier="any"` keeps at least one lag of the range and lists a kept
  lag without support in the data in `result.knowledge_unsupported` (with a warning).
  `exogenous(...)`, `sink(...)` and `tiers(...)` are shorthand for `forbid_edge` calls.
* `causalts.knowledge_support.SUPPORTS` lists the constraint kinds each algorithm
  enforces; an algorithm raises `NotImplementedError` for any other kind instead of
  ignoring it. `CausalKnowledge.compile(var_names, lags)` returns the `ConstraintPlan`
  a run enforces, stored as `result.knowledge_plan` (`info["knowledge_plan"]` for the
  tuple-returning wrappers).
* `result.check_knowledge(kn)` audits any result against a `CausalKnowledge` and lists
  each constraint as satisfied, violated, unresolved or not evaluated. Nothing is
  enforced.
* `run_cdnots(skeleton_early_stop=True)`: an opt-in, faster stable skeleton search that
  skips tests that cannot change the skeleton and runs separating-set tests only when
  orientation needs them. Off by default.
* The background knowledge notebook (`examples/background_knowledge.ipynb`) covers the
  full `CausalKnowledge` API.
* Plotting themes: `set_theme("dark")` switches every plot for the session,
  `with plot_theme("dark"):` themes one block, and `get_theme()` returns the active
  theme; the light theme stays the default. Custom themes take `colors=` / `rc=`
  overrides or `get_theme("dark").derive(...)`. Colour parameters that defaulted to a
  fixed colour now default to None (or `"auto"` where None already had a meaning) and
  follow the theme; default output is unchanged.
* `plot_graph` and `compare_graphs`: `latent_nodes` draws unobserved variables with a
  dashed outline and dashed links; `highlight_nodes`, `highlight_edges` and
  `highlight_incident` draw the chosen nodes and links in full and fade the rest
  (`fade_alpha`, `fade_color`).
* `compare_graphs`: `node_color` takes a `{name_or_index: colour}` dict or one colour
  per node; `legend_entries="present"` lists only the categories drawn and
  `return_legend_handles=True` returns the handles for a shared legend; `link_labels`
  (`"all"`, `"errors"`, `"none"` or a callable), `split_mixed_labels` and
  `avoid_label_overlap` control the lag labels.
* `plot_lag_metrics(style=...)`: `"circle"`, `"square"` and `"number"` cells in the
  style of `corrplot`, next to the default `"heatmap"`.
* `causal-ts plot`: `--node-size`, `--positions` (a JSON file of node to `[x, y]`) and
  `--self-loops/--no-self-loops` for network plots.

### Changed

* `pathwise_effects` fits each per-lag effect on the ancestors of the outcome
  only, which gives the same effects (to rounding) and is about 20x faster on
  the 11-variable graph of the effect-estimation notebook (137 s to 7 s).
* `LucidResult.factor_loadings` rows have a fixed sign: each row's
  largest-|loading| entry is positive. A singular vector's sign is arbitrary,
  and it used to differ between LAPACK builds (macOS and Linux printed
  opposite signs).
* `CausalResult.to_marks()`, `plot()` and `to_binary(undirected=...)` read a
  numeric `cg_tig` (e.g. a plugin's weights; float, int, complex, or an object
  array of numbers) as its finite, nonzero cells, so a NaN cell is no longer an
  edge; `to_binary()` with no arguments still returns `cg_tig` unchanged.
* CDNOTS / CDNOTS+ always search the contiguous window `0..num_lags`, and
  `cg_tig`, `to_marks()` and the p-value matrix are always
  `(d, d, max_lag + 1)`, indexed by real lag (#272). New `allowed_lags=[...]`
  (CLI `--allowed-lags`, `CausalKnowledge.allowed_lags`): a hard prior that
  lagged edges between different variables exist only at those lags; self-lags
  and lag 0 are not affected. It works with algorithms whose knowledge support
  includes fixed-lag edge constraints (the others refuse it through
  `check_supported`). `num_lags` defaults to the largest allowed lag. New
  `result.search_domain_mask` (False where `allowed_lags`, other knowledge (raw
  CDNOTS `background_knowledge=` included), time order or the algorithm's own
  settings excluded a cell; the CDNOTS / CDNOTS+ /
  Cedar `pvalue_matrix`, PCMCI(+) `p_matrix` and CLI `pvalues.npy` are NaN
  there, per adjacency at lag 0 except for Cedar) and `result.allowed_lags`.
  Single-lag effect methods and `causal-ts dowhy effect` warn at a
  `treatment_lag` whose direct edge is outside `search_domain_mask`
  (`discover` saves it as `search_domain_mask.npy`): estimation still runs
  under the constrained graph, where that total effect can only flow through
  indirect paths, and its validity depends on the exclusion prior and the usual
  identification assumptions. `discover --ground-truth` scores
  the full lag axis in `metrics.json` (a true edge at an excluded lag is a miss)
  and the searched cells in `metrics_search_domain.json` (with knowledge, or
  when the algorithm's settings leave cells out); `evaluate_graph` takes
  `search_domain_mask=`. Pairs knowledge forbids in both directions are removed
  before the skeleton / MCI adjacency tests in every CDNOTS skeleton mode, and
  the sepset collider rule leaves a triple over such a pair ambiguous instead of
  reading its empty separating set as a separation (the majority rule may still
  CI-test the pair for its orientation votes).
* CDNOTS / CDNOTS+ background knowledge (`make_background_knowledge`,
  `CausalKnowledge.to_background_knowledge`) answers its exact-name rules by set
  lookup instead of scanning one regex rule per forbidden cell on every check.
  Results are unchanged; `allowed_lags=[1, 5, 10]` at d = 50, `max_lag=10` went
  from 342 s to 4.3 s (the full window takes 6.8 s).
* A custom `c_array` whose length differs from the data's rows now raises
  `ValueError` in Cedar and the local skeleton search instead of being padded
  or cut, as CDNOTS already did.
* `KCI`, `RCoT` and `LinSig` raise `ValueError` at construction for an unknown
  `approx`, listing the accepted values. KCI and LinSig used to warn and run
  another null; RCoT failed at the first test with an unrelated `TypeError`.
* CDNOTS / CDNOTS+ `pvalue_matrix` (and `plot_pvalues`, the CLI's `pvalues.npy`)
  holds each link's largest p-value over the conditioning sets tested, the one
  that decides whether the link is kept (it held the smallest).
* The `dowhy` extra needs `dowhy>=0.13`.
* The `tigramite` extra needs `tigramite<6`. tigramite 6.0 changed `CausalEffects`
  (its predictions include an intercept), so the `TigramiteEffects` direct,
  total and pathwise effects read off a prediction were wrong with it.
* The test suite runs in parallel by default (`pytest -n auto`); `-n 0` runs it
  serially. The `dev` extra adds `nbformat` and `nbclient`.
* Docs: the API reference covers the new discovery, data, plotting, lead-lag
  and confounders functions; `llms.txt` is rewritten against the current API;
  `CONTRIBUTING.md` gains *Adding a CI test* and *Docs CI* sections.
* Example notebooks refreshed against this release: Graphviz-free `"auto"`
  layouts, the current CI-test names and options, and re-run outputs (the
  tutorial's p-value column now shows each link's largest p-value). The
  example notebooks marked `slow` or `skip_ci` in their metadata are left out
  of the per-PR notebook run.
* `result.plot()` fills C nodes with a colour of their own (theme key
  `c_node`, the interactive viewer's C-node yellow), since the algorithm adds
  them. Passing `special_nodes` or `val_matrix` keeps the previous look, as
  does Cedar's plot, which colours nodes by its `val_matrix` by default.
* `dfcit` and `linsig` are now marked slow per call (`CITestSpec.expensive`),
  like `kci` and the `cmiknn` tests; at T=2000 they cost as much per call as
  `kci`. `inspect_df` reports `cost_class="expensive"` for them.
* `inspect_df` / `causal-ts inspect` now call data nonlinear when one lagged
  pair is significant after correcting for all lagged pairs, instead of when
  RESET rejects in more than 20% of pairs. A single strong nonlinear link
  (such as `1.2*cos(X2(t-2))` in an otherwise linear system) now gets
  `raft`; before it got `parcorr`. `check_linearity` adds a polynomial test
  given every variable's past and a quadratic trend (each pair must pass both
  an F-test and an HC3 robust Wald test), combined across pairs by Simes at
  `global_alpha=0.01`; inspect tests lags 0 to min(suggested max lag, 3),
  not 0 to 1, and controls for 5 past lags (`control_lag`). Over 83
  simulated linear settings (50 seeds each, including trends, random walks,
  heavy tails, GARCH noise and VAR orders up to 5) it flags at most 6% of
  runs in any setting (the old rule flagged 36% on average), and it catches
  85% of runs across 25 nonlinear settings (was 20%). Lag-0 pairs are left
  out of the new test, since with non-Gaussian noise a linear contemporaneous
  link reads as curved; links acting only at lag 0, and any link at T=200, are
  caught less often. With `max_lag=0`, too few complete rows or only binary
  or constant causes, it falls back to the 20% rule and warns. New keys:
  `global_pvalue`, `any_nonlinear`, `is_nonlinear`, `strongest`, per-pair
  `poly_pvalue`, the `control_lag` parameter, and `global_pvalue`, `strongest`, `max_lag` in
  `facts["linearity"]`; `fraction_nonlinear` now spans the tested lags.
* `apply_confounding`: `ground_truth_ancestral` closes every path whose interior
  is latent (chains of any length, not one hidden node); paths whose summed lag
  exceeds `max_lag` are left out and listed in `ancestral_truncated_pairs`.
  Each latent keeps two observed children, `confound_fraction` is a share of
  what can be hidden (nested across fractions), and `confounder_plan=` (from
  `make_confounding_plan`) fixes the latents across bundles.
* Without Graphviz, the Graphviz layouts (`neato`, the default, and `fdp`,
  `sfdp`, `dot`, ...) of `plot_graph` and `compare_graphs` fall back to the
  `auto` layout instead of a circle, still with a warning (above 500 nodes they
  stay circular). Plots on machines with Graphviz do not change.
* Docs: the examples gallery has a Visualization section, and `plotting.ipynb`
  is split into graph plotting, `plotting_evaluation.ipynb`,
  `plotting_lags.ipynb` and `plotting_data.ipynb`. The CEDAR and GRACE deep
  dives are grouped under Algorithm Deep Dives at the end of the page.
* PyTorch and PyTorch Lightning are now optional. `pip install causalts` no longer
  installs them: CDNOTS, CDNOTS+, Cedar, REAP, the PCMCI wrappers and every CI test
  (on its NumPy backend) run without them. `pip install "causalts[torch]"` adds the
  torch backend of the CI tests (GPU); `pip install "causalts[grace]"` adds torch and
  Lightning for GRACE's neural gates (`run_grace`, `grace-ss`), which raise an
  `ImportError` naming the extra when they are missing.
* `backend="auto"` picks NumPy on the CPU, also when torch is installed. Deterministic
  tests give the same p-values up to float rounding. The randomised tests (`rcot`,
  `splitkci`, `dfcit`) draw NumPy's random streams, so their p-values for a given seed
  (and possibly the edges found) differ from earlier releases; `backend="torch"` gives
  the previous values. CDNOTS's kernel orientation score follows the CI test's backend.
* The CI-test classes and modules lose their `GPU` / `_gpu` suffix, since they run on
  the CPU too: `ParCorrGPU` is now `ParCorr`, `CMIknnGPU` is `CMIknn`,
  `CMIknnMixedGPU` is `CMIknnMixed`, `KCIGPU` is `KCI`, `SplitKCIGPU` is `SplitKCI`,
  `DFCITGPU` is `DFCIT`, `GCMIGPU` is `GCMI`, `RCOTGPU` is `RCoT` and `LinSigCIGPU` is
  `LinSig`; `causalts.ci_tests.parcorr_gpu` is now `causalts.ci_tests.parcorr`, and so
  on (`pyRcot_gpu` is `rcot`). The old names and module paths still work, with a
  `FutureWarning`, and objects pickled under them still load.
* One registry name per CI test, with the device and backend deciding where it runs:
  `"parcorr"` now builds `ParCorr` (it was the CPU `PartialCorr`), `"cmiknn"` builds
  `CMIknn` (it was `CMIKNN`) and `"cmiknn-mixed"` is the new name of
  `"cmiknn-mixed-gpu"`. `"parcorr-gpu"`, `"cmiknn-gpu"` and `"cmiknn-mixed-gpu"`
  still work as aliases, with a `FutureWarning`. On the CPU, `ParCorr`'s p-values agree
  with `PartialCorr`'s to about 1e-6. The CLI's default `--ci-test` is `parcorr`, and
  `inspect` / `recommend_config` print the new names.
* With the PCMCI algorithms (`run_pcmci`, `run_pcmciplus`, `run_lpcmci`,
  `run_tigramite`, `discover_df`, `causal-ts discover --algorithm pcmci...`), a
  causal-ts CI-test name means the causal-ts test, run through an adapter; `"parcorr"`,
  `"cmiknn"` and `"gsquared"` ran tigramite's tests before. The default (no
  `ci_test`) is now the causal-ts `"parcorr"` too. Use `"tigramite:<name>"` for
  tigramite's own test; names only tigramite has (`"gpdc"`, `"robust_parcorr"`, ...)
  work as before. `run_rpcmci` keeps `"tigramite:parcorr"` as its default and takes
  tigramite tests only. `ci_kwargs` the causal-ts test does not take, and capitalised
  spellings such as `"ParCorr"`, now raise `ValueError` pointing to
  `"tigramite:<name>"`. `info["ci_test"]` and `summary.json` (`ci_test_provider`)
  record which library's test ran.
* GRACE's default candidate-graph test is `ParCorr` on every machine (it was
  `PartialCorr` without CUDA).
* `register_ci_test` refuses a built-in name or alias unless `override=True`.
* `CMIknn` (`"cmiknn"`) runs its shuffle test as tigramite's `CMIknn` does (the same
  Z-neighbours, ties broken by row index, each surrogate jittered and re-ranked), so
  the NumPy and torch backends give the same p-value for a seed. p-values of
  conditional queries change for a given seed, and earlier cached results are not
  reused.
* Faster CI tests on the CPU: numba kernels for `cmiknn` and `cmiknn-mixed`
  neighbour counts, a partial eigensolve for `kci`, and faster `linsig`, `splitkci`,
  `gcm`, `wgcm`, `raft` and `rift`. `dfcit` sums its permutation statistics in
  O(n^2) memory (at n=3000, 4 MiB instead of 3.35 GiB). p-values are unchanged.
* `GCMI` (`"gcmi"`) on the torch backend draws its tie-breaking jitter from NumPy's
  generator, so both backends agree on tied data; torch p-values on tied data change.
* SplitKCI wild-bootstrap p-value computation (`_wild_bootstrap_pvalue`, used when
  `pval_method="bootstrap"` / `"wild_bootstrap"`) now evaluates the quadratic form
  `((Q @ KL) * Q).sum(dim=1) / n**2` after computing `KL = K * L` once outside the
  chunk loop, avoiding `(batch, n, n)` intermediate tensors and reducing working
  memory from `O(batch * n^2)` to `O(n^2 + batch * n)` (#231).
* `causal-ts --help`, `--version` and shell completion no longer import torch,
  causal-learn or the CDNOTS/CEDAR/Tigramite implementations, cutting CLI startup
  from about 2.8 s to 0.6 s. `causalts` serves its heavy exports through PEP 562
  (public names, `__all__`, `dir()` and star imports are unchanged),
  `list_algorithms()` reads installed entry-point names without loading them, and
  the `--algorithm`, `--ci-test` and `--dataset` choices are unchanged.
* CEDAR's `forbidden=` / `required=` lists and `CausalKnowledge.add_forbidden_edge` /
  `add_required_edge` are deprecated (removal planned for 0.31); use `knowledge=` with
  `forbid_edge` / `require_edge`. The warning names the replacement call.

* CI-test constructors built on `CIT_Base` warn (`UserWarning`) about keyword
  arguments they ignore, naming each key and suggesting a close valid spelling,
  e.g. RCOT's `nperm` passed as `nperms`, or `widht_x` to KCI. The arguments still
  have no effect, so results are unchanged; `device` stays accepted by CPU-only tests.
  A custom test that reads options back from `**kwargs` after `super().__init__` lists
  them in a `_kwargs_read_by_subclass` frozenset to avoid the warning (#229).
* With missing values, an untestable CI query is no longer read as independence:
  CDNOTS, CDNOTS+ and PCMCI keep the adjacency, Cedar skips the decision, and the
  queries are listed in `result.untested_queries` (for PCMCI, the CLI's `summary.json`
  flags those links `"untested"`). CDNOTS+ first retests on a smaller
  conditioning set. Graphs on data with gaps change; complete-data results do not.
* The DoWhy bridge methods on `CausalResult` (`estimate_effect`, `fit_scm`, `summary`, ...)
  have docstrings, so they show up in the API reference and `help()`.
* `FeatureSelectionResult.to_design_matrix(dropna=True)` drops only as many leading
  rows as the largest lag it actually uses, not always `max_lag`, so its row count now
  depends on the selection: align the target on the index (`y = df[target].loc[X.index]`).
* The `chisq` and `gsquared` CI tests return the plug-in conditional mutual
  information in nats (`G² / (2n)`) as their statistic instead of always `0.0`.
  Their p-values for each query are unchanged, and cached results from earlier
  releases are not reused. Strength-based ordering, and graphs from searches that
  cap the conditioning combinations tried, may change.
* More tests: forecasting, plotting, the DoWhy bridge, GRACE, the CLI, the Tigramite
  wrappers and the data generators.
* `corrplot` sizes coefficient numbers by magnitude, like `pairs_panel`, colours numbers
  on white by sign, and outlines `diag="hist"` bars; plots showing numbers default to
  about an inch per cell. Pass `scale_numbers=False` for the previous look.
* `plot_graph`: `node_size` defaults to None, which sizes nodes to fit the longest
  variable name (0.2 to 0.35; wider names get an elliptical node). Pass `node_size=0.2`
  for the previous fixed size. Lag labels are bold black text on a white halo above
  the edges, as in `compare_graphs`; `link_label_style="outline"` gives the previous
  look.
* `compare_graphs`: the default `legend_loc="best"` also avoids edges and lag labels,
  and moves the legend below the graph when no spot inside the axes is clear.

### Removed

* `PartialCorr`, `CMIKNN` and their base `CondIndTest`, with the module
  `causalts.ci_tests.independence_tests_base`: copies of tigramite code. Importing
  them raises an `ImportError` naming the replacement: `ParCorr` / `CMIknn` (or the
  names `"parcorr"` / `"cmiknn"`), tigramite's own tests via
  `ci_test="tigramite:parcorr"` / `"tigramite:cmiknn"`, or `CIT_Base` to write a
  causal-ts CI test. Tests built as `"parcorr"` / `"cmiknn"` no longer have
  `CondIndTest` methods such as `run_test_raw`.
* The deprecated `sigkci` name, `SigKCIGPU` class and `causalts.ci_tests.sigkci_gpu`
  module: use `linsig` / `LinSig`. Each raises an error that says so.
* `lag_list` (`run_cdnots`, `run_cdnots_plus`, `cdnots_discovery`,
  `iterative_causal_impute`) and `discover --lag-list`, with no deprecation
  period: they embedded only the listed time slices and returned a
  slot-indexed graph that consumers read as real lags (#272). Passing a list
  raises an error pointing to `allowed_lags` / `--allowed-lags`
  (`lag_list=None`, the old default, is ignored). `allowed_lags` takes
  `lag_list`'s positional slot but is keyword-only in effect: a non-None value
  given there positionally raises the same error, so an old positional
  `lag_list` never becomes a hard prior. The CLI refuses a graph from an older
  gapped `--lag-list` run when its `summary.json` is beside it (a contiguous
  `1..L` list is accepted: its slots were real lags). A `CdnotsResult` pickled from a gapped
  `lag_list` run raises `ValueError` when unpickled (an older contiguous one
  gets its search domain rebuilt and its p-values set to NaN outside it).
  `allowed_lags` cannot be
  combined with `background_knowledge` (it compiles to `CausalKnowledge`): a
  `lag_list` + `make_background_knowledge(...)` call moves its edge
  constraints to `knowledge=` (`forbid_edge` / `require_edge`).

### Fixed

* `explain_edge` and `causal-ts discover --explain` reject a non-integer, bool or
  negative lag (`TypeError` / `ValueError`, exit 2 on the CLI) instead of
  explaining `lag=1.5` or `lag=True` as lag 1 and printing a negative lag as
  `x(t--1)` (#292).
* KCI `approx="bootstrap"`: the null now pairs its random draws with the
  eigenvalues largest first and requests them in fixed-size blocks. Before, a
  change of one in the number of near-zero eigenvalues kept (a new torch or
  NumPy release, or the partial eigensolve on CUDA) redrew the samples of the
  dominant terms and moved a seeded p-value by several draws. Seeded
  bootstrap p-values change once; cached bootstrap results from earlier
  versions are not reused.
* The on-disk CI test cache (`cache_dir=`) read p-values back up to one ulp off
  under pandas < 3, so a cache hit could differ from the computed value; it now
  reads them exactly.
* `plot_theme` keeps the interactive mode set inside the block. In Jupyter,
  when the session's first figure was made inside `with plot_theme(...)`, the
  block turned interactive mode back off on exit, so figures in later cells
  were not shown until a cell called `plt.show()`, and then in that cell.
* Cedar lag selection: one NaN lag p-value made every BH-FDR adjusted p-value
  NaN, so no lag was selected for any pair. Untestable cells now sit outside
  the family and are never selected, with a warning that counts them.
* CDNOTS with `stable=False` (the CLI default): a pair forbidden in both
  directions ended the skeleton's neighbour loop for that node, so other
  forbidden pairs could stay in the graph and trip the knowledge invariant
  (`RuntimeError: CDNOTS broke its knowledge`). Such pairs are now all removed
  before any test.
* `refute_effect` returns a no-verdict result with a `reason` instead of a
  DoWhy error when the graph has no directed path from the lagged treatment to
  the outcome.
* The `dowhy` subcommands refuse a graph from `discover --lag-list` with gaps,
  whose lag axis holds window slots rather than lags.
* Many smaller fixes across CDNOTS, Cedar, GRACE / REAP, LUCID, the CI tests,
  the CLI and plotting: clearer errors for invalid inputs and CI-test
  edge cases (constant or redundant columns, ties, CUDA numerics).
* `check_stationarity_observed` and `detect_trend_form` now accept a
  `pandas.Series` (keeping `Series.name` or falling back to `"X0"`) and 1-D
  arrays (named `"X0"`), instead of failing with `AttributeError` or
  `IndexError`, and raise `ValueError` naming the expected `(T, N)` shape on
  scalar or higher-dimensional inputs (#258).
* `plot_interactive` now renders in Google Colab. Colab rebuilds each output
  `<script>` without its attributes, so the viewer found neither its graph
  data nor the Cytoscape.js URL and showed "could not be loaded". Notebook
  output now has no script that depends on its attributes: the data and the
  library (URL or inlined code) sit in the scripts' own code. The saved
  viewer outputs in the tutorial, API reference and interactive plotting
  notebooks are rebuilt.
* `plot_graph`'s automatic node size (`node_size=None`) no longer lets nodes
  cover each other: the height grows past 0.2 only up to half the distance
  between the two closest nodes (divided by `node_aspect` above 1), a node
  widens for its label only into its share of the room beside the nodes level
  with it, and labels overflow instead. In tight layouts (Graphviz `fdp`
  clusters, small subplots) nodes had grown to fit their labels and hidden the
  short links between them.
* `SplitKCI` and `DFCIT` now validate `pval_method`, `bandwidth`, and
  `sig_blocklength` in their constructors and raise `ValueError` on invalid
  values. Values that used to run and now raise: an unknown `SplitKCI`
  `pval_method` (ran the wild bootstrap); a zero, negative, bool or
  numeric-string `bandwidth`; and a negative, bool or float `sig_blocklength`
  (#275).
* CDNOTS / CDNOTS+ phase 3 and the KCI, SplitKCI and LinSig tests no longer crash on
  Linux (Intel MKL) with 2895 or more rows ("linalg.eigh: Argument 8 has illegal
  value"), and on CUDA no longer stop with `LinAlgError` when a float32 eigensolve
  fails: those solves fall back to float64. Results are unchanged otherwise.
* `KCI(approx="bootstrap")` left the largest eigenvalues out of its null whenever there
  were more than about `1e6 / T` of them, returning p = 0 on true nulls.
* `causal-ts discover` writes `edge_marks.npy` for every algorithm (before, only
  tigramite runs and GRACE / baseline runs with lag-0 edges did) and gives every
  `--json` edge its `mark`, looked up by numeric index so C-node edges and column
  names that collide with C labels stay attached to the right edge. An
  unoriented lag-0 edge stays listed in both directions, now each with
  `"mark": "o-o"`, which tells it apart from a two-cycle where the algorithm
  keeps its own marks (e.g. CDNOTS, tigramite); otherwise the marks are rebuilt
  from the binary graph and any symmetric lag-0 pair reads `o-o`; `n_edges` still
  counts graph cells. Marks the binary graph does not hold (`x-x`, or an `o-o`
  it dropped) are listed in `unresolved_links`, and `diagnostics.empty` is then
  false, as tigramite runs already did. Every edge in `--json` output and
  `summary.json` now has a `mark` key, so code that compares edge dicts exactly
  needs updating (#276).
* `CMIknn` on CUDA (and on the CPU above 4096 rows) no longer under-estimates the
  statistic: float32 made the strict-radius shrink a no-op, so ties on the radius were
  counted.
* `ParCorr` runs its least-squares paths (complete-case tests on data with NaN, the
  fallback for near-singular tests, `method="ols"` on the CPU) in float64 on centred
  data, where float32 could give p-values far from `PartialCorr`'s.
* CI-test results computed on CUDA or MPS are cached under their own key, so a CPU
  run no longer reads a value computed on a GPU.
* CDNOTS's kernel orientation score returns NaN (and phase 3 abstains) for a constant
  column instead of failing on CUDA.
* `inspect_df` / `causal-ts inspect` run the variance-dependence and latent-factor
  checks on data with a few missing values, with the gaps linearly interpolated (rows
  before a series starts or after it ends left out) and a
  warning saying so, instead of reporting them as not checked. One missing value no
  longer switched the recommendation from `rcot` / GRACE to `parcorr-gpu` / REAP. With
  more than 20% of all values, or half of a column, missing, fewer than half the rows
  left once those ends are dropped, or an infinite value, both
  checks stay not checked (#261).
* `var_em_impute` and `mi_impute` reject frames with duplicate column labels up
  front, naming the repeated labels, instead of failing with an unrelated pandas
  error or a misleading "not continuous numeric data" message (#250).
* `causal-ts plot` labels a graph from `discover` with the variable names saved in
  its `summary.json` (plus `C` labels for the time-index rows) instead of `0, 1, 2, ...`,
  and `--var-names` may list just the observed variables of such a graph. Any other
  name count is still rejected, now with a hint that the graph may contain C nodes
  (#257).
* `var_em_impute` now refuses a column that is not continuous numeric data, such
  as a date, text or Boolean column, with a `ValueError` that starts with
  `var_em_impute:` and names the column(s), like `mi_impute` does. It used to
  fail deep inside statsmodels or pandas with a message that did not name the
  column. The check runs before the no-missing-values return (#256).
* The `dowhy` subcommands (`effect`, `fit-scm`, `root-cause`, `validate`, `strength`, `drift`) read their data the way `discover` does: they accept `--index-col`, read CSV, TSV, parquet and feather files, and stop with a usage error naming any non-numeric column. A date column left in the data used to become the first variable, so `dowhy effect` matched every graph row to the wrong name and reported an effect of exactly 0 with exit code 0, and `dowhy validate` crashed on the date string (#260). In `drift`, one `--index-col` applies to both files. The format comes from the file extension; an unsupported extension (e.g. `.txt`) is now a usage error in every command that reads data, not a traceback.
* `QuantileRegimeDetector` and `ColumnRegimeDetector` no longer invent a regime
  for a row whose indicator is missing: the row gets `REGIME_UNASSIGNED` (-1),
  which `run_regime_discovery` reports as an ignored row, instead of the top
  quantile (`np.digitize` sorts NaN high) or an undefined `int32` cast of NaN. A
  label column with fractional, infinite or out-of-`int32` values now raises
  `ValueError` instead of being truncated (#259).
* `compute_association_matrix` / `corrplot` with `metric="dcor"` or a callable drop
  missing rows per pair, like the pandas presets, instead of turning a variable's whole
  row and column NaN when it has one missing value (#247). Callables now get
  each pair's complete rows as compacted arrays, not the full columns, so NaN-aware or
  order/lag-dependent callables should handle missing data before calling.
* `discover` now rejects `--alpha`, `--lag-alpha`, `--alpha-cond1` and `--alpha-cond2`
  values outside (0, 1), or NaN, with a usage error naming the option, instead of a bare
  `AssertionError` (CDNOTS, CDNOTS+) or a run on a meaningless level (Cedar) (#243).
* `shd_2d`, `shd_3d`, and `precision_recall_3d` now require exact shape equality and
  raise `ValueError("Shape mismatch: ...")` instead of silently broadcasting graphs
  with different shapes such as differing `max_lag` (#245).
* An unknown or empty dependency-function list now fails up front, whatever the seed:
  `SCPGraphGenerator` and `topology_scp` raise a `ValueError` naming the bad entry and
  listing the valid ones, and `generate --dep-funcs` gives a usage error, instead of a
  bare `KeyError` from the simulator (#246).
* `CIT_Base` built its default `data_hash` (the on-disk p-value cache key) from
  `str(data)`, which NumPy truncates for large arrays, so two datasets differing only in
  the elided values shared a cache file. The default key now hashes the shape, dtype and
  array contents. Caches written by earlier releases are not reused (#239).
* `run_ci_skeleton` (GRACE) keyed its CI cache on `df.shape` alone, so with a `cache_dir`
  any two datasets of the same shape read each other's cached p-values. The key now
  hashes the data the CI test actually runs on: normalized, lagged, with the C columns
  (#241).
* A negative `max_lag` / `num_lags` now raises a clear `ValueError` in `run_cdnots`,
  `run_cdnots_plus`, LGES/TGES/GES and `inspect_df`, and `--max-lag` rejects it in
  `discover`, `inspect` and `generate`, instead of a pandas concatenate error or silent
  acceptance (#225, #227).
* Inside PCMCI, `CITestAdapter` gives `GCM`, `PCM` and `WGCM` the query's lag depth
  for their cross-fitting embargo, and `cut_off="2xtau_max"` selects the same samples
  as tigramite. P-values of these tests inside PCMCI change slightly.
* `var_em_impute` (also used by `impute="var_em"`, `--impute var_em` and
  `iterative_causal_impute`) no longer crashes with a statsmodels `ValueError` when a
  column's observed values are all equal: the column is filled with that value and the
  VAR is fitted on the other columns. If fewer than two non-constant columns are left
  (including a single-column frame), it warns and returns the column-mean fill instead
  of a statsmodels `ValueError`. A column with no observed values now raises a
  `ValueError` naming it, instead of being returned all-NaN with a "singular matrix"
  warning (#219).
* `graph_to_networkx`'s final cycle error now depends on `cycle_resolution`:
  `"drop"` and `"first"` only resolve opposing lag-0 pairs, so when any other
  lag-0 cycle survives one of them the error asks the caller to orient or remove
  a lag-0 edge instead of recommending the policy already in use. Under
  `"error"` the same check is only reachable for a cycle neither policy can
  resolve, so its message no longer recommends one either. A lag-0 self-loop is
  such a cycle only in `mode="transition"`; `"unrolled"` skips self-loops as it
  builds the graph. An unknown `cycle_resolution` now raises `ValueError`, as an
  unknown `mode` already did. `fit_scm`'s docstring records that it builds the
  graph with `"drop"` and may still raise on such a cycle (#226).
* `discover --json` listed the C node as `C<index>` (which could clash with a real
  column) and counted its links in `diagnostics`. C-node edges now take the result's
  `c_node_names` (made unique against the columns) and carry `"c_node": true`, and
  `diagnostics` covers the edges between data variables, with the C links summarised
  as `nonstationary_vars`. `edges_from_graph` and `diagnostics_from_graph` take a new
  keyword-only `c_names` for this; without it their output is unchanged.
* `kci`, `cmiknn`, `cmiknn-gpu` and `cmiknn-mixed-gpu` return `p = 1` (statistic 0)
  when a tested variable is constant on the rows used, including after NaN rows are
  dropped. `kci` raised `RuntimeError` for it when conditioning, and the k-NN tests
  returned a seed-dependent p-value, sometimes 0. A constant conditioning column, or
  one constant component of a multivariate X or Y, still runs the full test.
* Frames with pandas nullable numeric columns (`Float64`, `Int64`, `UInt32`, ...,
  with `pd.NA` for missing values) no longer crash `inspect_df`, `discover_df`,
  `run_cdnots`, `run_cdnots_plus`, `run_cedar` and `run_baseline`: those columns
  are read as `float64` with `pd.NA` as `NaN`, and a low-cardinality `Int64`
  column is detected as discrete like an `int64` one.
* `Cedar` and `run_cedar` raise `ValueError` for an unknown `lag_pvalue_method`,
  `normalize`, `multi_lag_keep`, `direction_method` or `target_var` (not a column of
  `df`), instead of silently changing the method or failing later; `compute_lag_pvalues`
  raises on an unknown `method` instead of running the permutation test (#206).
* `CausalResult.plot()`, `CdnotsResult.plot()`, `TigramiteResult.plot()`,
  `StabilitySelector.plot_stability_path()`, and `plot_graph(..., target_node=...)`
  now accept `pandas.Index` and NumPy arrays for `var_names` (such as
  `df.columns`) and fall back on empty sequences without raising `ValueError` on
  truthiness checks (#207).
* `detect_confounded_clusters` (and so `check_tetrads`) tested the same tetrad
  twice and never tested `s02*s13 - s03*s12`, so a quartet could be reported as
  vanishing when that tetrad was significant, and the result depended on column
  order. It now tests all three tetrads of each quartet.
* Corrected ancestral knowledge docstrings about lag-0 paths, force-added
  edges, and when required-ancestor violations are reported (#198).
* `load_dataset` now registers `lorenz96`, `ex1_nonstationary`, `confounded_trends`,
  `mixed_a`, `mixed_b` and `mixed_c`, raises `ValueError` listing
  `sorted(DATASET_FUNCS)` for unknown names instead of a bare `KeyError`, and
  `causal-ts generate --dataset` dynamically offers every registered dataset and
  handles optional bundle keys (`var_names`, `include_C`, `discrete_cols`, `name`,
  `stations`, `meta`) consistently (#179).
* `temporal_bootstrap` validates `n_bootstrap` (a positive integer) and
  `window_frac` (finite, in the open interval `(0, 1)`) up front, the "window
  too small" message now says to increase `window_frac` instead of reducing it,
  and a `discovery_fn` that returns inconsistent output shapes across runs raises
  a `ValueError` naming the run index and both shapes instead of NumPy's generic
  inhomogeneous-shape error (#180).
* `run_regime_discovery` validates that regime labels are 1-D with length equal
  to the data and warns when labels outside `[0, n_regimes)` are ignored (#161).
* `discover_df` runs algorithms registered with `register_algorithm` (or installed as
  entry-point plugins), as `causal-ts discover` already did, instead of raising
  "unknown algorithm"; `include_C`, `c_preset` and `alpha` raise for plugins (#181).
* `causal-ts discover` and `deconfound` given a non-numeric column (e.g. a date) exit
  with a usage error that names it, before any engine runs, instead of a `TypeError`
  from deep inside the engine; `deconfound` reads Booleans as 0/1, as `discover` does
  (#130).
  A `category` column with numeric categories (as parquet and feather keep them) is
  read as numbers; `inspect` used to leave it out as non-numeric.
  `deconfound` stops with a usage error when the data's columns do not match the
  variables the graph was discovered on (e.g. a different `--index-col`).
* `aggregate_majority` keeps an edge found in exactly the threshold fraction of regimes
  (e.g. 7 of 25 at `threshold=0.28`) instead of dropping it to floating-point rounding (#164).
* `causal-ts inspect`, `discover`, `deconfound`, `evaluate` and `plot` reject a
  `--var-names` list with the wrong count or a duplicate name as a usage error, before
  creating any output, instead of a pandas or plotting traceback (#133).
* `gcmi` no longer returns p = 1 (independent) when the conditioning set has a redundant column, such as `z` and `2*z` or any increasing function of `z`, which are exact copies after the copula transform (#142). The univariate test now takes the partial correlation from the covariance given Z with a pseudo-inverse of the Z block, as the multivariate test does, and its degrees of freedom count the rank of Z. A variable compared with itself is dependent; X or Y determined by Z still gives p = 1; a covariance that is not finite raises `ValueError`. Results cached by earlier builds are not reused.
* `compare_graphs`: `curved_radius=0` no longer hangs when a node pair has two
  strokes, and a pair with three or more strokes no longer draws two on the same arc.
* `plot_graph` and `plot_time_series_graph` raise a `ValueError` when `var_names` does
  not have one name per graph variable, instead of failing later or mislabelling nodes
  (#160).
* `CausalForecaster.forecast_horizon(targets=...)` with a subset of variables no longer
  returns NaN from the second step on.
* `CausalForecaster.forecast_horizon` only refuses to run when a fitted model uses a
  lag-0 parent, so the default `include_contemp=True` works with lagged-only graphs
  (exogenous columns are allowed); the forecast index continues the input's
  `DatetimeIndex` (using its frequency, or the inferred one), `PeriodIndex` or
  `RangeIndex` and keeps its name (#144).
* `fisherz` returns p = 1 for a constant column instead of NaN, and ignores a constant
  conditioning column, as `parcorr` does (#134).
* `extract_segments` applies `min_length` to the regime run itself, not to the run plus
  its lag buffer, so a short regime run no longer passes on rows from the previous
  regime (#163).
* `plot_time_series_graph(order=...)` lists variables top to bottom, as documented (also
  `order="auto"`); single-variable graphs plot; `plot_lagfuncs(dpi=...)` is honoured.
* The deprecated `causalts.ci_tests.cit_base` import gives the unified `CIT_Base`; pass its
  arguments by keyword.
* `run_regime_discovery` raises when every segment's `discovery_fn` fails, instead of
  returning an empty graph, and warns when some fail; failures are listed in
  `metadata["failed_segments"]`. With `aggregation="weighted"`, each regime is weighted
  by the samples of its successful segments, so a failed regime does not dilute the vote
  (#136).
* `rcot` / `RCOTGPU` with `approx="perm"` no longer emits a NumPy 2
  `DeprecationWarning`; p-values are unchanged (#137).
* `WrappedGraph.summary()` and `run_cdnots_gated(verbose=True)` print correctly;
  `set_up_logging` cleans up after a failed setup.
* `PeltRegimeDetector` raises `TypeError` for an unknown keyword argument (e.g. `penalty=`
  instead of `pen=`) instead of silently ignoring it (#162).
* `CausalForecaster` checks the graph shape and the number of `var_names`, with a hint for
  a time-index (C) node; `exclude_C=True` drops it, and `WrappedGraph.forecast()` forecasts
  the observed variables of a graph discovered with `include_C=True` (#145).
* `import causalts.plotting` no longer loads `dcor` and numba; parallel docs builds crashed
  on numba's cache.
* CLI runs that start in the same second (scripted sweeps, parallel jobs) no longer
  share and overwrite one output directory: the later run gets a `_1`, `_2`, ...
  suffix, and the directory is created atomically (#166).
* `lorenz96` no longer reseeds NumPy's global random state (it drew only from its own
  `default_rng`); its output for a given seed is unchanged (#129).
* `CondIndTest.run_test_raw(x, y)` with the default `z=None` runs the unconditional test
  instead of raising `TypeError` in the cache-key helper.
* `run_pcmci` and `run_pcmciplus` take tigramite's `link_assumptions`; `selected_links`,
  which tigramite 5.2 removed, raises a clear `ValueError`. The `tigramite` extra needs
  `tigramite>=5.2` (#146).
* `precision_recall_3d` counts the true positives of bool graphs (it returned 0 for
  both) and accepts a graph with only lag 0 instead of raising `IndexError`.
* `precision_recall_3d` returns 0.0 recall with no `RuntimeWarning` when the ground
  truth has no links (including when it has only lag-1 self-loops), matching
  `evaluate_graph` (#205).
* `evaluate_graph` and `plot_metrics_summary` raise a `ValueError` for a graph that is not
  0/1 (or bool), such as bootstrap persistence scores, instead of casting it to `int8`,
  which scored 0.7 as "no edge"; a shape mismatch is a `ValueError`, not an `assert` (#165).
* The `fisherz` CI test's statistic is the partial correlation behind its p-value when
  the conditioning variables have a nonzero mean (it regressed on `Z` without an
  intercept, so value matrices and edge strengths could be far off).
* `iterative_causal_impute` regresses each variable on its Markov blanket at the
  right time offsets (parents and own lags, children as leads, spouses shifted
  accordingly) instead of the same-time values of those variables, fits only on rows
  where the target is observed, and leaves a variable with an empty blanket unchanged
  (it regressed the target on itself). Lags from a stepped `lag_list` are mapped
  correctly (#141).
* `corrplot`: `tl_pos="ld"` and `"d"` drew no labels and `tl_offset` was ignored; an
  unknown `tl_pos`, `cl_pos` or `type` now raises `ValueError` and an unknown keyword
  `TypeError`; an empty `sig_level` list with `insig="blank"` or `"label_sig"` no longer
  crashes.
* `plot_lag_probability`: the `band` overlay did not line up with the heatmap rows when
  lags were not 1 apart.
* `plot_graph` ignored `title` when `fig_ax` was given, and `plot_time_series_graph`
  drew a title on top of its `t-k` column labels.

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

[unreleased]: https://github.com/bloomberg/causal-ts/compare/v0.28.1...HEAD
[0.28.1]: https://github.com/bloomberg/causal-ts/compare/v0.28.0...v0.28.1
[0.28.0]: https://github.com/bloomberg/causal-ts/compare/v0.27.0...v0.28.0
[0.27.0]: https://github.com/bloomberg/causal-ts/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/bloomberg/causal-ts/compare/v0.25.2...v0.26.0
[0.25.2]: https://github.com/bloomberg/causal-ts/compare/v0.25.1...v0.25.2

<!-- textlint-enable -->
