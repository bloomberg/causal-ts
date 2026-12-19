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

`ParCorr` · `SplitKCI` · `DFCIT` · `KCI` · `LinSig` · `RCoT` · `CMIknn` · `GCMI` · `GCM` · `WGCM` · `PCM` · `RAFTCI` · `RIFTCI` · `CMIknnMixed` · `StratifiedCIT` · causal-learn adapters · `create_ci_test`
:::

:::{grid-item-card} {fas}`chart-line;1.2em;sd-text-primary` &nbsp; Effect Estimation
:link: effects
:link-type: doc
:shadow: md

`wrap_graph` · `estimate_effect` · `fit_scm` · `counterfactual` · `attribute_anomaly` · `validate_transition_graph` · `refute_effect` · `causal_influence` · `distribution_change` · `CausalForecaster`

{bdg-warning-line}`requires dowhy`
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

:::{grid-item-card} {fas}`shield-halved;1.2em;sd-text-primary` &nbsp; Confounders (LUCID)
:link: confounders
:link-type: doc
:shadow: md

`run_lucid` · `LucidResult` · `deconfound` · `tetrad_filter` · `pds_filter` · `routed_deconfound`
:::

:::{grid-item-card} {fas}`stopwatch;1.2em;sd-text-primary` &nbsp; Lead-Lag Profiles
:link: leadlag
:link-type: doc
:shadow: md

`lead_lag_profile` · `LagProfile` · `lag_instability` · `best_lag` · `run_validation_suite` · `plot_lag_path` · `plot_phase_links`

{bdg-warning-line}`experimental`
:::

:::{grid-item-card} {fas}`right-left;1.2em;sd-text-primary` &nbsp; Graph Converters
:link: convert
:link-type: doc
:shadow: md

`CausalResult.to` · `to_networkx` · `to_tigramite` · `to_causallearn` · `to_dot` · `to_graphml` · `to_edges` · `to_json` · `from_networkx` · `from_tigramite` · `from_causallearn` · `from_edges` · `from_json`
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
data
plotting
leadlag
leadlag_validation
confounders
convert
autoapi/causalts/index
```
