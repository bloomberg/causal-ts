# Examples & Tutorials

Hands-on notebooks covering algorithms, CI tests, and the full discovery-to-estimation pipeline.

To run a notebook without installing anything, click the **Open in Colab**
badge at its top. Its first code cell installs causal-ts from the GitHub
`main` branch, with any extras the notebook needs, when it runs in Google Colab
(about a minute), and does nothing elsewhere. To run the notebooks locally,
install causal-ts from a clone of the repository (`pip install -e .`, plus any
extras a notebook names) and open them in Jupyter.

## Tutorials

<div class="ct-gallery">

<a href="beginners_guide.html" class="ct-gallery-item" data-tooltip="Beginner-friendly introduction: causation vs correlation, discovery vs inference, assumptions, constraint-based vs score-based methods, and nonstationarity handling.">
  <img src="../_static/img/thumbnails/beginners_guide_thumb.png" alt="Beginner's Guide" />
  <span class="ct-gallery-title">Beginner's Guide</span>
</a>

<a href="pc_step_by_step.html" class="ct-gallery-item" data-tooltip="Constraint-based (PC-style) discovery walked through one step at a time: skeleton search with CI tests, sepsets, collider detection, and Meek-rule orientation, showing the graph after each step.">
  <img src="../_static/img/thumbnails/pc_step_by_step_thumb.png" alt="PC Step by Step" />
  <span class="ct-gallery-title">Constraint-Based Discovery, Step by Step</span>
</a>

<a href="score_based_step_by_step.html" class="ct-gallery-item" data-tooltip="How score-based discovery actually works: a greedy BIC search run by hand on a four-variable collider, printing every candidate edge and its score change at every step — why the complexity penalty is the whole game, how one edge can make another worthless or more valuable, what Markov equivalence leaves undecided, and a head-to-head against PC.">
  <img src="../_static/img/thumbnails/score_based_step_by_step_thumb.png" alt="Score-Based Discovery Step by Step" />
  <span class="ct-gallery-title">Score-Based, Step by Step</span>
</a>

<a href="agentic_discovery.html" class="ct-gallery-item" data-tooltip="The inspect -> recommend -> discover -> interpret workflow that the causal-ts-discovery agent skill automates inside Claude Code and Codex, driven step by step in Python: from a DataFrame to a scored causal graph.">
  <img src="../_static/img/thumbnails/agentic_discovery_thumb.png" alt="Agentic Discovery" />
  <span class="ct-gallery-title">Agentic Discovery</span>
</a>

<a href="../tutorial.html" class="ct-gallery-item" data-tooltip="Start here: one system with a known graph, from inspect_df and discover_df to reading and scoring the graph, choosing a CI test and an algorithm (CDNOTS+ then REAP), background knowledge and one effect estimate.">
  <img src="../_static/img/thumbnails/tutorial_thumb.png" alt="Tutorial" />
  <span class="ct-gallery-title">Tutorial</span>
</a>

<a href="api_reference.html" class="ct-gallery-item" data-tooltip="Worked examples of the CI tests, discovery algorithms, inspection, effects and plotting utilities; the API reference pages document every function.">
  <img src="../_static/img/thumbnails/api_reference_thumb.png" alt="API Reference Notebook" />
  <span class="ct-gallery-title">API Reference Notebook</span>
</a>

</div>

## Discovery Features

<div class="ct-gallery">

<a href="multi_c_nonstationarity.html" class="ct-gallery-item" data-tooltip="How to choose the right C node basis for different nonstationarity patterns — quadratic trends, seasonal effects, regime changes.">
  <img src="../_static/img/thumbnails/multi_c_nonstationarity_thumb.png" alt="Multi-C Nonstationarity" />
  <span class="ct-gallery-title">Multi-C Nonstationarity</span>
</a>

<a href="regime_discovery.html" class="ct-gallery-item" data-tooltip="PELT changepoint detection + per-regime CEDAR/CDNOTS+ discovery for variable-lag systems. Compares with RPCMCI (tigramite).">
  <img src="../_static/img/thumbnails/regime_discovery_thumb.png" alt="Regime Discovery" />
  <span class="ct-gallery-title">Regime Discovery</span>
</a>

<a href="lead_lag_profile.html" class="ct-gallery-item" data-tooltip="Lead-lag profiles of discovered edges: the predictive lag of each edge, the lag-score surface, a drifting-lag path and when it is identified, a lag that moves while the delay stays fixed, El Niño -> Indian monsoon links whose lag is set by the calendar month, periodic causes and outliers. Experimental.">
  <img src="../_static/img/thumbnails/lead_lag_profile_thumb.png" alt="Lead-Lag Profiles" />
  <span class="ct-gallery-title">Lead-Lag Profiles</span>
</a>

<a href="background_knowledge.html" class="ct-gallery-item" data-tooltip="Give domain knowledge as a CausalKnowledge: forbid and require edges at fixed lags, lag ranges, ancestor (path) constraints and tiers / exogenous / sink variables. Audit any result against knowledge with check_knowledge, use edge knowledge with GRACE and REAP, and see what happens when lag-0 knowledge and data disagree.">
  <img src="../_static/img/thumbnails/background_knowledge_thumb.png" alt="Background Knowledge" />
  <span class="ct-gallery-title">Background Knowledge</span>
</a>

<a href="feature_selection.html" class="ct-gallery-item" data-tooltip="Select one target's causal features (parents / Markov blanket) — O(d) tests with the parent-only cedar and fastpc backends; three backends (cedar, fastpc, cdnots). Covers interventional validity via backdoor adjustment and a predictor payoff (parsimony, robustness to distribution shift, nuisance rejection) vs Lasso.">
  <img src="../_static/img/thumbnails/feature_selection_thumb.png" alt="Causal Feature Selection" />
  <span class="ct-gallery-title">Causal Feature Selection</span>
</a>

<a href="latent_confounder_detection.html" class="ct-gallery-item" data-tooltip="LUCID: regime-adaptive deconfounding — diagnose whether latent confounding is sparse or pervasive from the residual spectrum, then apply the matching correction.">
  <img src="../_static/img/thumbnails/latent_confounder_detection_thumb.png" alt="Unobserved Confounders and LUCID" />
  <span class="ct-gallery-title">Unobserved Confounders (LUCID)</span>
</a>

</div>

## CI Tests

<div class="ct-gallery">

<a href="ci_test_comparison.html" class="ct-gallery-item" data-tooltip="Selected CI tests (linear, kernel, RFF, distribution-free, random-feature and signature) benchmarked on ex1/ex2/ex3 and a nonstationary dataset — F1, Precision, SHD and runtime at two sample sizes.">
  <img src="../_static/img/thumbnails/ci_test_comparison_thumb.png" alt="CI Test Comparison" />
  <span class="ct-gallery-title">CI Test Comparison</span>
</a>

<a href="ci_test_selection.html" class="ct-gallery-item" data-tooltip="Which CI test, at which alpha? Regime maps, calibration and runtime from a 276k-run benchmark of 8 CI tests inside CDNOTS, the simulated mechanisms with their linear R², and a live ex1/ex2/ex3 check.">
  <img src="../_static/img/thumbnails/ci_test_selection_thumb.png" alt="Choosing a CI Test" />
  <span class="ct-gallery-title">Choosing a CI Test</span>
</a>

<a href="ci_backends.html" class="ct-gallery-item" data-tooltip="Let causal-ts pick NumPy or torch for a CI test, pin the backend yourself, see how close the two are and which is faster on your machine, and record the backend with the seed so a randomised test reproduces.">
  <img src="../_static/img/thumbnails/ci_backends_thumb.png" alt="NumPy vs Torch Backends" />
  <span class="ct-gallery-title">NumPy vs Torch Backends</span>
</a>

<a href="mixed_data.html" class="ct-gallery-item" data-tooltip="Automatic discrete column detection, stratified CI testing for mixed data types.">
  <img src="../_static/img/thumbnails/mixed_data_thumb.png" alt="Mixed Discrete-Continuous Data" />
  <span class="ct-gallery-title">Mixed Data</span>
</a>

</div>

## Effects, Queries & Forecasting

<div class="ct-gallery">

<a href="effect_estimation.html" class="ct-gallery-item" data-tooltip="End-to-end DoWhy integration: estimate causal effects, fit SCMs, run counterfactuals, root cause analysis, transition-structure validation, and refutation.">
  <img src="../_static/img/thumbnails/effect_estimation_thumb.png" alt="Effect Estimation" />
  <span class="ct-gallery-title">Effect Estimation</span>
</a>

<a href="dowhy_latent_confounders.html" class="ct-gallery-item" data-tooltip="How latent confounding biases DoWhy effect estimates, why correcting the graph with LUCID does not remove that bias on its own, and how to export the graph and aligned data to native DoWhy.">
  <img src="../_static/img/thumbnails/dowhy_latent_confounders_thumb.png" alt="Latent Confounding and DoWhy" />
  <span class="ct-gallery-title">Latent Confounding and DoWhy</span>
</a>

<a href="probabilistic_queries.html" class="ct-gallery-item" data-tooltip="Interventional and observational queries on fitted SCMs — what-if analysis with soft/hard conditioning and distribution visualization.">
  <img src="../_static/img/thumbnails/probabilistic_queries_thumb.png" alt="Probabilistic Queries" />
  <span class="ct-gallery-title">Probabilistic Queries</span>
</a>

<a href="forecasting.html" class="ct-gallery-item" data-tooltip="Graph-informed forecasting using discovered causal structure — causal vs all-lags baseline, exogenous regressors, multi-step horizon.">
  <img src="../_static/img/thumbnails/forecasting_thumb.png" alt="Causal Forecasting" />
  <span class="ct-gallery-title">Causal Forecasting</span>
</a>

</div>

## Visualization

<div class="ct-gallery">

<a href="plotting.html" class="ct-gallery-item" data-tooltip="Static causal-graph plots: light and dark themes, plot_graph layouts (including the edge-aware auto layout) and position reuse, plot_time_series_graph, custom edge colors, target node highlighting, subgraph extraction, and a customization reference.">
  <img src="../_static/img/thumbnails/plotting_thumb.png" alt="Graph Plotting" />
  <span class="ct-gallery-title">Graph Plotting</span>
</a>

<a href="plotting_interactive.html" class="ct-gallery-item" data-tooltip="Explore a 16-variable CDNOTS graph and a Cedar graph in an interactive viewer: hover edges for lags, marks and p-values, filter by lag or statistic, toggle the C node, and save the viewer as one HTML file.">
  <img src="../_static/img/thumbnails/plotting_interactive_thumb.png" alt="Interactive Graph Viewer" />
  <span class="ct-gallery-title">Interactive Graph Viewer</span>
</a>

<a href="plotting_evaluation.html" class="ct-gallery-item" data-tooltip="Score a discovered graph against the ground truth: compare_graphs (TP / FP / FN overlay, self-links, label modes, highlighting, latent nodes), plot_metrics_summary, plot_lag_metrics and plot_pvalue_distribution.">
  <img src="../_static/img/thumbnails/plotting_evaluation_thumb.png" alt="Evaluation &amp; Diagnostics" />
  <span class="ct-gallery-title">Evaluation &amp; Diagnostics</span>
</a>

<a href="plotting_lags.html" class="ct-gallery-item" data-tooltip="When does a cause act? plot_lag_dependence and compute_lag_dependence straight from raw data (including adjust='parents'), plot_lagfuncs for any lag array, Cedar's lag-importance heatmap, and the lead-lag plots plot_lag_path, plot_lag_probability and plot_phase_links.">
  <img src="../_static/img/thumbnails/plotting_lags_thumb.png" alt="Lag &amp; Lead-Lag Plots" />
  <span class="ct-gallery-title">Lag &amp; Lead-Lag Plots</span>
</a>

<a href="plotting_data.html" class="ct-gallery-item" data-tooltip="Look at the data before discovery: corrplot with seven glyph methods, triangle splits, ordering and significance overlays; compute_association_matrix; the APA-style corr_table; and the pairs_panel scatterplot matrix.">
  <img src="../_static/img/thumbnails/plotting_data_thumb.png" alt="Exploratory Data Plots" />
  <span class="ct-gallery-title">Exploratory Data Plots</span>
</a>

</div>

## Data Handling

<div class="ct-gallery">

<a href="missing_values.html" class="ct-gallery-item" data-tooltip="Handling incomplete data: pairwise-complete masking, multiple imputation (Rubin pooling, D2-pooled nonlinear tests) and single-fill imputers run with CDNOTS and CDNOTS+, a release benchmark against PCMCI+, notes on CEDAR and the PCMCI wrappers, plus imputation bands (mi_bands, plot_imputation) checked for coverage.">
  <img src="../_static/img/thumbnails/missing_values_thumb.png" alt="Missing Values" />
  <span class="ct-gallery-title">Missing Values</span>
</a>

<a href="subsampling.html" class="ct-gallery-item" data-tooltip="Detect temporal aggregation / subsampling via contemporaneous VAR-residual correlation (Gong 2015) — with a calibrated bootstrap null for short series and the non-separability caveat.">
  <img src="../_static/img/thumbnails/subsampling_thumb.png" alt="Subsampling Detection" />
  <span class="ct-gallery-title">Subsampling Detection</span>
</a>

</div>

## Integrations & Extending Causal-TS

<div class="ct-gallery">

<a href="tigramite_integration.html" class="ct-gallery-item" data-tooltip="Run PCMCI+, PCMCI, LPCMCI from tigramite with causal-ts GPU CI tests — head-to-head comparison with CDNOTS.">
  <img src="../_static/img/thumbnails/tigramite_integration_thumb.png" alt="Tigramite Integration" />
  <span class="ct-gallery-title">Tigramite Integration</span>
</a>

<a href="custom_algorithm.html" class="ct-gallery-item" data-tooltip="Step-by-step guide to registering a custom algorithm: subclass CausalResult, decorate with @register_algorithm, and get plotting + DoWhy bridge for free. Worked example: Granger causality.">
  <img src="../_static/img/thumbnails/custom_algorithm_thumb.png" alt="Custom Algorithm Plugin" />
  <span class="ct-gallery-title">Custom Algorithm Plugin</span>
</a>

<a href="custom_ci_test.html" class="ct-gallery-item" data-tooltip="Step-by-step guide to registering a custom CI test: subclass CIT_Base, implement __call__, and decorate with @register_ci_test. Worked example: a Spearman partial-correlation test.">
  <img src="../_static/img/thumbnails/custom_ci_test_thumb.png" alt="Custom CI Test Plugin" />
  <span class="ct-gallery-title">Custom CI Test Plugin</span>
</a>

</div>

## Benchmarks & Case Studies

<div class="ct-gallery">

<a href="baseline_comparison.html" class="ct-gallery-item" data-tooltip="CDNOTS, CDNOTS+ and CEDAR vs. GES, LGES, TGES, VARLiNGAM, LASSO-VAR and Granger on four datasets (ex1, ex2, ex3, Hénon).">
  <img src="../_static/img/thumbnails/baseline_comparison_thumb.png" alt="Baseline Comparison" />
  <span class="ct-gallery-title">Baseline Comparison</span>
</a>

<a href="cdnots_or_cdnots_plus.html" class="ct-gallery-item" data-tooltip="When does the PCMCI+-style two-phase skeleton help? Systematic comparison across scale-free, Erdos-Renyi, and small-world topologies and sample sizes.">
  <img src="../_static/img/thumbnails/cdnots_or_cdnots_plus_thumb.png" alt="CDNOTS or CDNOTS+?" />
  <span class="ct-gallery-title">CDNOTS or CDNOTS+?</span>
</a>

<a href="weather_benchmark.html" class="ct-gallery-item" data-tooltip="Real-world-inspired benchmark: 6-hourly wind/cloud for 8 Texas stations, Weibull wind model, cubic power curve, known 38-edge ground truth.">
  <img src="../_static/img/thumbnails/weather_benchmark_thumb.png" alt="ERCOT Weather Benchmark" />
  <span class="ct-gallery-title">ERCOT Weather Benchmark</span>
</a>

<a href="elbe_river.html" class="ct-gallery-item" data-tooltip="GRACE on 12-station river flow data with temporal bootstrap — recovering causal flow structure from nonstationary real-world time series.">
  <img src="../_static/img/thumbnails/elbe_river_thumb.png" alt="Elbe River Network" />
  <span class="ct-gallery-title">Elbe River Network</span>
</a>

</div>

## Algorithm Deep Dives

### CEDAR

CEDAR (Causal Edge Discovery for Autoregressive processes) is a pairwise causal discovery algorithm for autoregressive time series. It selects the most important significant lag per pair, runs two CI tests per candidate edge (O(d²) pairs overall) and prunes with MCI tests, and supports single-target discovery at O(d). See [arXiv:2607.20696](https://arxiv.org/abs/2607.20696).

<div class="ct-gallery">

<a href="cedar_benchmark.html" class="ct-gallery-item" data-tooltip="CDNOTS+ and CEDAR benchmarked at d=5 to 40 (4 seeds) — F1, precision, recall, SHD, and wall-clock runtime on random sparse SCPs with T=300.">
  <img src="../_static/img/thumbnails/cedar_benchmark_thumb.png" alt="CEDAR Scaling Benchmark" />
  <span class="ct-gallery-title">Scaling Benchmark</span>
</a>

<a href="cedar_deep_dive.html" class="ct-gallery-item" data-tooltip="CEDAR deep dive: multi-lag testing, MCI pruning, target-variable mode, d=20 scaling, nonlinear CI tests — systematic comparison vs CDNOTS.">
  <img src="../_static/img/thumbnails/cedar_deep_dive_thumb.png" alt="CEDAR Deep Dive" />
  <span class="ct-gallery-title">CEDAR Deep Dive</span>
</a>

<a href="cedar_lag_selection.html" class="ct-gallery-item" data-tooltip="Compare lag selection methods (partial_dcor, the default; dcor, pearson) and p-value methods (t_test, circular_shift) — F1, precision, runtime, and the Ramsey RESET linearity guide.">
  <img src="../_static/img/thumbnails/cedar_lag_selection_thumb.png" alt="CEDAR Lag Selection Guide" />
  <span class="ct-gallery-title">Lag Selection Guide</span>
</a>

</div>

### GRACE

Experiments in the settings of the GRACE paper ([arXiv:2606.23880](https://arxiv.org/abs/2606.23880)). REAP, the regression-based refinement, is covered on the [Algorithms](../algorithms.md) page.

<div class="ct-gallery">

<a href="grace_high_dim.html" class="ct-gallery-item" data-tooltip="GRACE vs CDNOTS at d=30 — paper data settings, gate value heatmaps, and how the automatic (Li) gate cutoff separates kept from pruned edges.">
  <img src="../_static/img/thumbnails/grace_high_dim_thumb.png" alt="High-Dimensional Discovery" />
  <span class="ct-gallery-title">High-Dimensional (d=30)</span>
</a>

<a href="grace_ablation.html" class="ct-gallery-item" data-tooltip="Two ablations: (A) GRACE robustness to over/under-specified max_lag; (B) Lorenz-96 multiplicative dynamics — testing GRACE beyond its additive assumption.">
  <img src="../_static/img/thumbnails/grace_ablation_thumb.png" alt="Lag Misspecification & Lorenz-96" />
  <span class="ct-gallery-title">Lag Misspec & Lorenz-96</span>
</a>

</div>

---

```{toctree}
:hidden:
:maxdepth: 1
:caption: Tutorials

beginners_guide
pc_step_by_step
score_based_step_by_step
agentic_discovery
../tutorial
api_reference
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Discovery Features

multi_c_nonstationarity
regime_discovery
lead_lag_profile
background_knowledge
feature_selection
latent_confounder_detection
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: CI Tests

ci_test_comparison
ci_test_selection
ci_backends
mixed_data
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Effects, Queries & Forecasting

effect_estimation
dowhy_latent_confounders
probabilistic_queries
forecasting
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Visualization

plotting
plotting_interactive
plotting_evaluation
plotting_lags
plotting_data
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Data Handling

missing_values
subsampling
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Integrations & Extending Causal-TS

tigramite_integration
custom_algorithm
custom_ci_test
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Benchmarks & Case Studies

baseline_comparison
cdnots_or_cdnots_plus
weather_benchmark
elbe_river
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Algorithm Deep Dives

cedar_benchmark
cedar_deep_dive
cedar_lag_selection
grace_high_dim
grace_ablation
```
