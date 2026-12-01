# API Reference

Full API documentation auto-generated from source docstrings (NumPy format).


::::{grid} 3
:gutter: 3

:::{grid-item-card} {fas}`circle-nodes;1.2em;sd-text-primary` &nbsp; Discovery
:link: discovery
:link-type: doc
:shadow: md

`inspect_df` · `recommend_config` · `discover_df` · `select_features` · `run_cdnots` · `run_cdnots_plus` · `run_cedar` · `Cedar` · `run_grace` · `run_reap` · `run_baseline` · `lges_discovery` · `tges_discovery` · `ges_discovery` · `lasso_var_discovery` · `varlingam_discovery` · `granger_discovery` · `run_regime_discovery` · `run_pcmciplus` · `temporal_bootstrap` · `evaluate_graph`
:::

:::{grid-item-card} {fas}`vials;1.2em;sd-text-primary` &nbsp; CI Tests
:link: ci-tests
:link-type: doc
:shadow: md

`ParCorrGPU` · `SplitKCIGPU` · `DFCITGPU` · `KCIGPU` · `LinSigCIGPU` · `RCOTGPU` · `CMIknnGPU` · `GCMIGPU` · `GCM` · `WGCM` · `PCM` · `RAFTCI` · `RIFTCI` · `CMIknnMixedGPU` · `StratifiedCIT` · `PartialCorr` · `CMIKNN` · causal-learn adapters · `create_ci_test`
:::

:::{grid-item-card} {fas}`chart-line;1.2em;sd-text-primary` &nbsp; Effect Estimation
:link: effects
:link-type: doc
:shadow: md

`wrap_graph` · `estimate_effect` · `fit_scm` · `counterfactual` · `attribute_anomaly` · `validate_transition_graph` · `refute_effect` · `causal_influence` · `distribution_change` · `CausalForecaster`

{bdg-warning-line}`requires dowhy`
:::

:::{grid-item-card} {fas}`shield-halved;1.2em;sd-text-primary` &nbsp; Confounders (LUCID)
:link: confounders
:link-type: doc
:shadow: md

`run_lucid` · `LucidResult` · `deconfound` · `tetrad_filter` · `pds_filter` · `routed_deconfound`
:::

:::{grid-item-card} {fas}`database;1.2em;sd-text-primary` &nbsp; Data Generation
:link: data
:link-type: doc
:shadow: md

`load_dataset` · `SCPGraphGenerator` · `ex1_nl` · `ex2` · `ex3` · `henon_chain` · `lorenz96` · `topology_scp` · `ex1_nonstationary` · `mixed_a` · `ercot_weather` · `check_linearity` · `var_em_impute`
:::

:::{grid-item-card} {fas}`chart-bar;1.2em;sd-text-primary` &nbsp; Plotting
:link: plotting
:link-type: doc
:shadow: md

`plot_graph` · `plot_time_series_graph` · `compare_graphs` · `plot_metrics_summary` · `plot_lag_metrics` · `plot_pvalue_distribution` · `corrplot` · `corr_table` · `pairs_panel` · `extract_subgraph`
:::

:::{grid-item-card} {fas}`stopwatch;1.2em;sd-text-primary` &nbsp; Lead-Lag Profiles
:link: leadlag
:link-type: doc
:shadow: md

`lead_lag_profile` · `LagProfile` · `lag_instability` · `best_lag` · `run_validation_suite` · `plot_lag_path` · `plot_phase_links`

{bdg-warning-line}`experimental`
:::

:::{grid-item-card} {fas}`terminal;1.2em;sd-text-primary` &nbsp; CLI Reference
:link: ../cli
:link-type: doc
:shadow: md

`inspect` · `discover` · `deconfound` · `generate` · `evaluate` · `ci-test-info` · `plot` · `install-skill` · `dowhy`
:::

::::


## Full Auto-Generated Reference

```{toctree}
:maxdepth: 1

discovery
ci-tests
effects
confounders
data
plotting
leadlag
leadlag_validation
autoapi/causalts/index
```
