# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: py311
#     language: python
#     name: python3
# ---

# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/custom_ci_test.ipynb)

# %% [markdown]
# # Plugging a Custom CI Test into causal-ts
#
# causal-ts is designed so that any conditional-independence test can be registered in three steps:
#
# 1. **Subclass `CIT_Base`** — the shared base every built-in test uses (caching, NaN
#    handling, sample-size bookkeeping).
# 2. **Implement `__call__(self, X, Y, condition_set=None)`** — return `(p_value, test_statistic)`.
# 3. **Decorate with `@register_ci_test("name")`** — makes the test available by name to
#    `list_ci_tests()`, `create_ci_test()` and `discover_df(..., ci_test="name")` in the
#    current Python process.
#
# This notebook walks through a complete worked example: a **Spearman partial-correlation**
# test — partial correlation computed on rank-transformed data, which catches monotone
# nonlinear relationships that plain (Pearson) partial correlation misses.

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy import stats

from causalts.ci_tests import register_ci_test, create_ci_test, list_ci_tests
from causalts.ci_tests.cit_test import CIT_Base
from causalts.ci_tests import ParCorr
from causalts import run_cdnots
from causalts.utils import evaluate_graph
import causalts.plotting as tp

print("Before registration:", list_ci_tests())


# %% [markdown]
# ## Step 1 — Implement `__call__`
#
# Subclass `CIT_Base` and implement the test interface: given two column indices and an
# optional list of conditioning-column indices, return `(p_value, test_statistic)`.
# `CIT_Base.__init__` stores `data` as a NumPy array and sets up sample-size
# bookkeeping and the p-value cache — call `super().__init__(data=data, method=...)`
# to get them.

# %%
class SpearmanCIT(CIT_Base):
    """Partial correlation computed on rank-transformed data.

    Rank-transforming before computing (partial) correlation turns any
    monotone relationship into a linear one, so this catches monotone
    nonlinear dependence (e.g. exp, log) that a Pearson-based test misses,
    at the cost of missing non-monotone dependence (e.g. a symmetric
    U-shape) that a Pearson-based test would also miss anyway.
    """

    def __init__(self, data, **kwargs):
        super().__init__(data=data, method="spearman", **kwargs)

    def __call__(self, X, Y, condition_set=None):
        if condition_set is None:
            condition_set = []
        data = self.data
        x = stats.rankdata(data[:, X])
        y = stats.rankdata(data[:, Y])
        n = len(x)

        if len(condition_set) == 0:
            r, _ = stats.pearsonr(x, y)
            dof = n - 2
        else:
            z = np.column_stack([stats.rankdata(data[:, c]) for c in condition_set])
            z = np.column_stack([z, np.ones(n)])  # intercept
            beta_x, *_ = np.linalg.lstsq(z, x, rcond=None)
            beta_y, *_ = np.linalg.lstsq(z, y, rcond=None)
            resid_x = x - z @ beta_x
            resid_y = y - z @ beta_y
            r, _ = stats.pearsonr(resid_x, resid_y)
            dof = n - 2 - len(condition_set)

        r = np.clip(r, -0.999999, 0.999999)
        t_stat = r * np.sqrt(dof / (1 - r**2))
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=dof))
        return p_value, r


# %% [markdown]
# ## Step 2 — Register with `@register_ci_test`
#
# `register_ci_test("name")` is a decorator that stores the class under that name.
# It can be applied at class-definition time (`@register_ci_test("spearman")` directly
# above `class SpearmanCIT`) or, as shown here, applied afterwards — it's just a
# function that returns a decorator, so `register_ci_test("spearman")(SpearmanCIT)`
# does the same thing.

# %%
SpearmanCIT = register_ci_test("spearman")(SpearmanCIT)

print("After registration:", list_ci_tests())

# %% [markdown]
# ## Step 3 — Use it directly
#
# Once registered, `create_ci_test` instantiates it by name like any built-in test.
#
# The planted edges are lagged, so the CI test has to be applied to a lagged pair:
# `X0(t-1)` against `X1(t)`. Below we build a two-column array of those aligned
# series and test it; testing the contemporaneous columns `X0(t)` and `X1(t)` would
# (correctly) find no dependence.

# %%
# A small synthetic system: X0(t-1) -> X1(t) is monotone nonlinear (exp),
# X1(t-1) -> X2(t) is linear.
rng = np.random.default_rng(42)
T = 400
x0 = rng.standard_normal(T)
x1 = np.zeros(T)
x2 = np.zeros(T)
for t in range(1, T):
    x1[t] = np.exp(0.6 * x0[t - 1]) + 0.4 * rng.standard_normal()
    x2[t] = 0.6 * x1[t - 1] + 0.3 * rng.standard_normal()
df = pd.DataFrame({"X0": x0, "X1": x1, "X2": x2})

d, max_lag = 3, 1
gt = np.zeros((d, d, max_lag + 1), dtype=np.int8)
gt[0, 1, 1] = 1  # X0(t-1) -> X1(t)
gt[1, 2, 1] = 1  # X1(t-1) -> X2(t)

# Columns: X0(t-1), X1(t)
lagged = np.column_stack([x0[:-1], x1[1:]])
ci_lag = create_ci_test("spearman", lagged)
p, stat = ci_lag(0, 1)
print(f"X0(t-1) _|_ X1(t): p={p:.4f}, r={stat:.4f}")

ci = create_ci_test("spearman", df.values)
p, stat = ci(0, 1)
print(f"X0(t)   _|_ X1(t): p={p:.4f}, r={stat:.4f}")

# %% [markdown]
# ## Step 4 — Run a discovery algorithm with it
#
# Any CI test instance can be passed straight into `run_cdnots` (or `run_cdnots_plus`,
# `run_cedar`, ...) as `indep_test` — the algorithms only depend on the `__call__`
# interface, not on which class implements it. Because the test is registered,
# `discover_df` can also build it from its name.

# %%
res_spearman = run_cdnots(
    df=df, indep_test=create_ci_test("spearman", df.values),
    num_lags=1, include_C=False, alpha=0.05,
)
m_spearman = evaluate_graph(res_spearman.cg_tig, gt)
print(f"Spearman  F1={m_spearman['F1']:.3f}  Precision={m_spearman['Precision']:.3f}  "
      f"Recall={m_spearman['TPR']:.3f}  SHD={m_spearman['SHD']}")

# Same run, with the test looked up by its registered name
from causalts import discover_df

res_by_name = discover_df(df, algorithm="cdnots", ci_test="spearman", max_lag=1, alpha=0.05)
print("Same graph via discover_df:", np.array_equal(res_by_name.cg_tig, res_spearman.cg_tig))

# %% [markdown]
# ## Step 5 — Compare against a built-in test
#
# Same data, same algorithm, only the CI test differs. `ParCorr` (Pearson partial
# correlation) treats the exponential `X0 -> X1` relationship as noisier than it is,
# since Pearson correlation only sees the linear component of a monotone-but-curved
# relationship — this can cost precision even though the true edge is still detected.

# %%
res_parcorr = run_cdnots(
    df=df, indep_test=ParCorr(df.values.astype(np.float32), device="cpu"),
    num_lags=1, include_C=False, alpha=0.05,
)
m_parcorr = evaluate_graph(res_parcorr.cg_tig, gt)
print(f"ParCorr   F1={m_parcorr['F1']:.3f}  Precision={m_parcorr['Precision']:.3f}  "
      f"Recall={m_parcorr['TPR']:.3f}  SHD={m_parcorr['SHD']}")

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
tp.compare_graphs(
    gt, res_spearman.cg_tig, var_names=list(df.columns),
    fig_ax=(fig, axes[0]), legend_loc=None, node_size=0.2, arrow_linewidth=3,
)
axes[0].set_title(f"Spearman (F1={m_spearman['F1']:.2f})", fontsize=12)
tp.compare_graphs(
    gt, res_parcorr.cg_tig, var_names=list(df.columns),
    fig_ax=(fig, axes[1]), legend_loc=None, node_size=0.2, arrow_linewidth=3,
)
axes[1].set_title(f"ParCorr (F1={m_parcorr['F1']:.2f})", fontsize=12)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 6 — Using the test from other code
#
# Registration is held in memory, so a registered name is visible only in the Python
# process that ran the registration. Put the class in a module and import it before
# looking the test up by name:
#
# ```python
# # my_spearman_plugin.py
# from causalts.ci_tests import register_ci_test
# from causalts.ci_tests.cit_test import CIT_Base
# ...
# @register_ci_test("spearman")
# class SpearmanCIT(CIT_Base): ...
# ```
#
# ```python
# import my_spearman_plugin  # triggers registration
# from causalts import discover_df, run_cdnots
# from causalts.ci_tests import create_ci_test
#
# res = discover_df(df, algorithm="cdnots", ci_test="spearman", max_lag=3)
# res = run_cdnots(df=df, indep_test=create_ci_test("spearman", df.values), num_lags=3)
# ```
#
# The `causal-ts` command line tool does not see custom tests: its `--ci-test` option
# is a fixed list of the built-in names, and there is no plugin entry point for CI
# tests. Use the Python API for a custom test.

# %% [markdown]
# ## Summary — Minimal interface checklist
#
# To integrate any conditional-independence test:
#
# ```python
# from causalts.ci_tests import register_ci_test
# from causalts.ci_tests.cit_test import CIT_Base
#
# @register_ci_test("my_test")
# class MyCITest(CIT_Base):
#     def __init__(self, data, **kwargs):
#         super().__init__(data=data, method="my_test", **kwargs)
#
#     def __call__(self, X, Y, condition_set=None):
#         # ... your test logic ...
#         return p_value, test_statistic
# ```
#
# **Inherited for free:**
# - `self.data`, `self.sample_size`, `self.num_features` — set from the array passed in
# - `cache_dir=` — sets up an on-disk p-value cache file (`self.pvalue_cache`,
#   `self.save_incremental_cache`). The cache is only used if your `__call__` reads and
#   writes it, as the built-in tests do; the Spearman example above does not.
# - NaN detection (`self._has_nan`) — built-ins use this to fall back to pairwise-complete rows
# - `list_ci_tests()` / `create_ci_test("my_test", data)` / `discover_df(..., ci_test="my_test")`
#   — lookup by name within the current Python process
# - Drop-in compatibility with every discovery algorithm's `indep_test=` parameter
#
# **Optional overrides:**
# - `seed=` — pass a fixed seed to `CIT_Base.__init__` for any test that samples internally
# - `min_samples=` — raise/lower the pairwise-complete-rows floor for NaN handling
# - A custom `__repr__` or additional constructor kwargs (e.g. a bandwidth, a kernel choice)

# %% [markdown]
# ## Going further
#
# [Add your own CI test or algorithm](https://causal-ts.readthedocs.io/en/latest/extending.html) is the reference for a custom CI test: what it must handle inside the discovery algorithms (missing values, strict mode, the cache key and seeds), using it from the command line through a small wrapper script (CI tests have no entry point), and benchmarking it against the built-ins.
