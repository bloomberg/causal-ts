# Data Generation API

## Loading Built-in Datasets

```{eval-rst}
.. autofunction:: causalts.synthetic_data.synthetic_datasets.load_dataset
```

## Parametric Generator

```{eval-rst}
.. autoclass:: causalts.synthetic_data.synthetic_datasets.SCPGraphGenerator
   :members:
   :show-inheritance:
```

`generate_scp` is the benchmark generator: one call sets mechanism, topology,
noise regime, latent confounding, interaction terms and interventional blocks,
plus three coefficient axes -- `auto_range` (lag-1 self-loop coefficients),
`no_self_frac` (variables with no self-loop) and `coupling_scale` (effect size
of the cross edges). All are off by default and leave the output unchanged.

```{eval-rst}
.. autofunction:: causalts.synthetic_data.synthetic_datasets.generate_scp
```

For a sample-size curve, generate one bundle at the largest `T` and slice it with
`subsample_scp`.

```{eval-rst}
.. autofunction:: causalts.synthetic_data.synthetic_datasets.subsample_scp
```

Two narrower generators share `SCPGraphGenerator`'s graph distribution:
`generate_mlp_scp` gives every cross edge its own random MLP mechanism, and
`generate_noise_scp` keeps one graph per seed and swaps only the noise regime.

```{eval-rst}
.. autofunction:: causalts.synthetic_data.synthetic_datasets.generate_mlp_scp

.. autofunction:: causalts.synthetic_data.synthetic_datasets.generate_noise_scp
```

## SCP Building Blocks

The low-level helpers the generators above are built on: draw random links,
simulate a links dict, and check or convert it. A links dict has the form
`{j: [((i, -tau), coeff, func), ...]}`, with `func` a key of `func_map`.

```{eval-rst}
.. autofunction:: causalts.synthetic_data.structural_causal_processes.generate_structural_causal_process

.. autofunction:: causalts.synthetic_data.structural_causal_processes.structural_causal_process

.. autofunction:: causalts.synthetic_data.structural_causal_processes.check_stationarity

.. autofunction:: causalts.synthetic_data.structural_causal_processes.links_to_graph

.. autofunction:: causalts.synthetic_data.structural_causal_processes.var_process
```

## Built-in Datasets

```{eval-rst}
.. autofunction:: causalts.synthetic_data.synthetic_datasets.ex1_nl

.. autofunction:: causalts.synthetic_data.synthetic_datasets.ex2

.. autofunction:: causalts.synthetic_data.synthetic_datasets.ex3

.. autofunction:: causalts.synthetic_data.synthetic_datasets.henon_chain

.. autofunction:: causalts.synthetic_data.synthetic_datasets.ex1_nonstationary

.. autofunction:: causalts.synthetic_data.synthetic_datasets.confounded_trends

.. autofunction:: causalts.synthetic_data.synthetic_datasets.tutorial_system

.. autofunction:: causalts.synthetic_data.synthetic_datasets.lorenz96
```

## Topology Generators

```{eval-rst}
.. autofunction:: causalts.synthetic_data.synthetic_datasets.topology_scp

.. autofunction:: causalts.synthetic_data.synthetic_datasets.scale_free

.. autofunction:: causalts.synthetic_data.synthetic_datasets.erdos_renyi

.. autofunction:: causalts.synthetic_data.synthetic_datasets.small_world

.. autofunction:: causalts.synthetic_data.synthetic_datasets.scale_free_dense

.. autofunction:: causalts.synthetic_data.synthetic_datasets.erdos_renyi_dense

.. autofunction:: causalts.synthetic_data.synthetic_datasets.small_world_dense
```

## Real-world Benchmark and Confounding

```{eval-rst}
.. autofunction:: causalts.synthetic_data.ercot_weather

.. autofunction:: causalts.synthetic_data.apply_confounding
```

## Mixed Datasets

```{eval-rst}
.. autofunction:: causalts.synthetic_data.mixed_datasets.mixed_a

.. autofunction:: causalts.synthetic_data.mixed_datasets.mixed_b

.. autofunction:: causalts.synthetic_data.mixed_datasets.mixed_c
```

## Utilities

```{eval-rst}
.. autofunction:: causalts.utils.linearity.check_linearity

.. autofunction:: causalts.imputation.mi_impute

.. autofunction:: causalts.imputation.mi_bands

.. autoclass:: causalts.imputation.ExperimentalImputationWarning

.. autofunction:: causalts.imputation.var_em_impute

.. autofunction:: causalts.imputation.iterative_causal_impute

.. autofunction:: causalts.utils.heteroskedasticity.check_variance_dependence

.. autofunction:: causalts.utils.subsampling.detect_subsampling

.. autoclass:: causalts.utils.subsampling.DetectionResult
   :members:
   :undoc-members:
```
