# CI Tests API

Class reference for every registered test. For choosing a test, see the
[CI Test Selection Guide](../ci_tests.md). Tests can also be created by name:

```{eval-rst}
.. autofunction:: causalts.ci_tests.create_ci_test

.. autofunction:: causalts.ci_tests.list_ci_tests

.. autofunction:: causalts.ci_tests.register_ci_test

.. autofunction:: causalts.ci_tests.resolve_ci_test

.. autoclass:: causalts.ci_tests.CITestSpec
   :members: is_alias

.. autofunction:: causalts.ci_tests.ci_test_class
```

## ParCorr

```{eval-rst}
.. autoclass:: causalts.ci_tests.parcorr.ParCorr
   :members:
   :show-inheritance:
```

## ParCorrHAC

```{eval-rst}
.. autoclass:: causalts.ci_tests.parcorr_hac.ParCorrHAC
   :members:
   :show-inheritance:
```

## GCMI

```{eval-rst}
.. autoclass:: causalts.ci_tests.gcmi.GCMI
   :members:
   :show-inheritance:
```

## SplitKCI

```{eval-rst}
.. autoclass:: causalts.ci_tests.splitkci.SplitKCI
   :members:
   :show-inheritance:
```

## KCI

```{eval-rst}
.. autoclass:: causalts.ci_tests.kci.KCI
   :members:
   :show-inheritance:
```

## DFCIT

```{eval-rst}
.. autoclass:: causalts.ci_tests.dfcit.DFCIT
   :members:
   :show-inheritance:
```

## RCoT

```{eval-rst}
.. autoclass:: causalts.ci_tests.rcot.RCoT
   :members:
   :show-inheritance:
```

## CMIknn

```{eval-rst}
.. autoclass:: causalts.ci_tests.cmiknn.CMIknn
   :members:
   :show-inheritance:
```

## LinSig

```{eval-rst}
.. autoclass:: causalts.ci_tests.linsig.LinSig
   :members:
   :show-inheritance:
```

## StratifiedCIT

```{eval-rst}
.. autoclass:: causalts.ci_tests.stratified_cit.StratifiedCIT
   :members:
   :show-inheritance:
```

## CMIknnMixed

```{eval-rst}
.. autoclass:: causalts.ci_tests.cmiknn_mixed.CMIknnMixed
   :members:
   :show-inheritance:
```

## GCM

```{eval-rst}
.. autoclass:: causalts.ci_tests.gcm.GCM
   :members:
   :show-inheritance:
```

## WGCM

```{eval-rst}
.. autoclass:: causalts.ci_tests.wgcm.WGCM
   :members:
   :show-inheritance:
```

## PCM

```{eval-rst}
.. autoclass:: causalts.ci_tests.pcm.PCM
   :members:
   :show-inheritance:
```

## RAFT / RIFT

```{eval-rst}
.. autoclass:: causalts.ci_tests.raft.RAFTCI
   :members:
   :show-inheritance:

.. autoclass:: causalts.ci_tests.raft.RIFTCI
   :show-inheritance:
```

## MIPooledCIT (multiple imputation)

```{eval-rst}
.. autoclass:: causalts.ci_tests.mi_pooled.MIPooledCIT
   :members: set_mi_data, batch_test_status
   :show-inheritance:

.. autoclass:: causalts.ci_tests.mi_pooled.MICopyError

.. autofunction:: causalts.ci_tests.mi_pooled.rubin_pool

.. autofunction:: causalts.ci_tests.mi_pooled.mi_pooling_family

.. autofunction:: causalts.ci_tests.mi_pooled.resolve_mi_pool

.. autofunction:: causalts.ci_tests.mi_pooled.pool_pvalues

.. autoclass:: causalts.ci_tests.mi_pooled.ExperimentalMIPoolingWarning
```

## Untestable queries

A CI query with too few complete rows, or a numerical failure, has no
p-value. In strict mode (switched on by the discovery engines when the data
have missing values or `impute="mi"`) a test raises `CIUntestableError` for it
instead of the legacy `(1.0, 0.0)`, and the engine abstains: CDNOTS (through
`AbstainingCIT`) and PCMCI keep the adjacency and record the query, Cedar
skips the decision. On complete data tests keep their legacy answers.

```{eval-rst}
.. autoclass:: causalts.ci_tests.cit_test.CIUntestableError

.. autofunction:: causalts.ci_tests.cit_test.sample_adequate

.. autoclass:: causalts.ci_tests.abstain.AbstainingCIT
   :members: untested, untested_counts
```

## causal-learn adapters

```{eval-rst}
.. autoclass:: causalts.ci_tests.causallearn_tests.CausalLearnFisherZ
   :show-inheritance:

.. autoclass:: causalts.ci_tests.causallearn_tests.CausalLearnChisq
   :show-inheritance:

.. autoclass:: causalts.ci_tests.causallearn_tests.CausalLearnGsq
   :show-inheritance:
```

