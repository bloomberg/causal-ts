# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: .venv-nbrun
#     language: python
#     name: python3
# ---

# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/plotting_lags.ipynb)

# %% [markdown]
# # Lag & Lead-Lag Plots
#
# Plots of *when* a cause acts: `plot_lag_dependence` / `compute_lag_dependence` (lag functions straight from raw data), `plot_lagfuncs` / `setup_matrix` (any lag array, several overlaid), Cedar's lag-importance heatmap, and the lead-lag plots `plot_lag_path`, `plot_lag_probability` and `plot_phase_links`.
#
# Other visualization notebooks: [graph plotting](plotting.ipynb) · [interactive graphs](plotting_interactive.ipynb) · [evaluation & diagnostics](plotting_evaluation.ipynb) · [lags & lead-lag](plotting_lags.ipynb) · [exploratory data plots](plotting_data.ipynb).

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt

import causalts.plotting as tp
from causalts.plotting import extract_subgraph
from causalts.synthetic_data.synthetic_datasets import ex1_nl, ex3

# %% [markdown]
# ## 1. Setup: Generate Data
#
# We use `ex1_nl` (5-variable nonlinear) from the built-in datasets. The lag-dependence plots need only the data; the Cedar section also builds an RCoT CI test.

# %%
data1 = ex1_nl(T=500, seed=42)
df1, gt1, names1 = data1["df"], data1["ground_truth"], list(data1["df"].columns)
print(f"ex1_nl: {data1['name']}, d={len(names1)}, T={len(df1)}, max_lag={data1['max_lag']}")

# %% [markdown]
# ## 2. `plot_lag_dependence` — Lag Functions from Raw Data
#
# Cell (i, j) shows how strongly `X_i(t-k)` depends on `X_j(t)` at each lag `k`, computed straight from the data (no discovery run). It is the same Phase-0 score Cedar uses for lag selection, and a quick way to pick `max_lag`.
#
# - `method`: `"dcor"` (default, unbiased distance correlation), `"partial_dcor"` (removes the target's own AR(1) part first), `"dcor_biased"`, `"pearson"`, `"lasso"`, or any callable `metric(source, target) -> float`.
# - `alpha`: highlight lags whose dependence test p-value is below `alpha`, for `"dcor"` (circular-shift permutation test, which respects autocorrelation) and `"partial_dcor"` (t-test). P-values are not corrected for multiplicity, and each variable's own lags (grey) are not tested.
#
# Scores are pairwise and unconditional, so indirect paths and autocorrelation also show up; treat the plot as a lag screen, not a causal graph.

# %%
fig = tp.plot_lag_dependence(
    df1, max_lag=data1["max_lag"] + 2, method="dcor", alpha=0.01, figsize=(7, 6.5)
)
plt.show()

# %% [markdown]
# A linear score such as `"pearson"` can miss nonlinear links that dcor picks up (here the squared effects of X0):

# %%
tp.plot_lag_dependence(df1, max_lag=data1["max_lag"] + 2, method="pearson", figsize=(7, 6.5))
plt.show()

# %% [markdown]
# `compute_lag_dependence` returns the underlying `(d, d, max_lag+1)` array (`[cause, effect, lag]`), e.g. to tabulate the peak lag of each pair:

# %%
import pandas as pd

scores = tp.compute_lag_dependence(df1, max_lag=data1["max_lag"] + 2, method="dcor")
peak = pd.DataFrame(
    [
        (names1[i], names1[j], int(np.argmax(scores[i, j, 1:])) + 1, scores[i, j, 1:].max())
        for i in range(len(names1)) for j in range(len(names1)) if i != j
    ],
    columns=["cause", "effect", "peak_lag", "score"],
).sort_values("score", ascending=False)
peak.head(8).round(3)

# %% [markdown]
# ### Any lag array: `plot_lagfuncs` and `setup_matrix`
#
# `plot_lagfuncs` draws any `(d, d, max_lag+1)` array as a grid of lag functions: a `compute_lag_dependence` result, a cross-correlation array, or test statistics from another package. `setup_args` go to `setup_matrix` (names, size, y-range, ticks) and `add_lagfunc_args` to `add_lagfuncs` (colour, marker, legend label).

# %%
pearson_scores = tp.compute_lag_dependence(
    df1, max_lag=data1["max_lag"] + 2, method="pearson"
)

tp.plot_lagfuncs(
    scores,  # the dcor array from the cell above
    setup_args=dict(var_names=names1, figsize=(7, 6), minimum=0, maximum=1),
    add_lagfunc_args=dict(color="black", label="dcor"),
);

# %% [markdown]
# To overlay several lag functions in one grid, build the grid with `setup_matrix` and call `add_lagfuncs` once per array. Both scores flag X0 → X2 at lag 3, while only dcor picks up the squared effects X0 → X1 and X0 → X3 at lag 2.

# %%
matrix = tp.setup_matrix(
    N=len(names1), tau_max=scores.shape[2] - 1, var_names=names1,
    figsize=(7, 6), minimum=0, maximum=1,
)
matrix.add_lagfuncs(scores, color="black", label="dcor")
matrix.add_lagfuncs(pearson_scores, color="tab:orange", marker="x", label="|pearson|")
matrix.savefig();  # no file name: draw in the notebook

# %% [markdown]
# ### Adjusting for parents: `adjust="parents"`
#
# Pairwise scores mix direct effects with indirect paths and common causes: X1 → X4 scores high above without a direct link, while the weak direct X4 → X3 is buried under X0.
#
# `adjust="parents"` first selects each variable's potential lagged parents, then scores every lag after removing them (MCI-style, with a flexible nonlinear adjustment). Markers test each source-target pair over all lags and mark its peak lag. Scores are an exploratory ranking and markers evidence, not proof; see the `compute_lag_dependence` docstring for details and known weak spots. `true_graph=` shades the true lags of this simulated system: blue found, red missed, a cross on a false marker.

# %%
fig = tp.plot_lag_dependence(
    df1, max_lag=data1["max_lag"] + 2, adjust="parents", alpha=0.01,
    true_graph=gt1, figsize=(7, 6.5),
)
plt.show()

# %% [markdown]
# ## 3. CEDAR Plots
#
# `CedarResult` (returned by `run_cedar`) has built-in visualization methods:
# - `.plot()` — causal graph (wraps `plot_graph`)
# - `.plot_lag_importance()` — heatmap of lag-wise dcor/pearson scores per variable pair (for raw data without running Cedar, see `plot_lag_dependence` in section 2)

# %%
from causalts.ci_tests import RCoT

ci_test = RCoT(df1.values, num_f=100, num_f2=10, seed=42)

# %%
from causalts.cedar import run_cedar

res_cedar = run_cedar(
    df=df1,
    ci_test=ci_test,
    max_lag=data1["max_lag"],
    lag_method="dcor",
    alpha_cond1=0.01,
    alpha_cond2=0.01,
    normalize="minmax",
    verbose=False,
)
res_cedar.plot_lag_importance(
    x_base=1, show_gridlines=True,
    maximum=1, minimum=0,
    figsize=(8, 5),
)
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
pos = tp.plot_graph(
    gt1, var_names=names1,
    arrow_linewidth=3, show_colorbar=False,
    fig_ax=(fig, axes[0]),
    return_pos=True,
)
axes[0].set_title("Ground Truth")
res_cedar.plot(
    node_pos=pos[2],
    fig_ax=(fig, axes[1]),
    node_size=0.25, arrow_linewidth=3,
)
axes[1].set_title("CEDAR Discovered")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Lead-lag plots
#
# Three plots describe the timing of a discovered edge; the [lead-lag notebook](lead_lag_profile.ipynb) shows how to compute and read them. `plot_lag_path` draws the lag in force at each time step, here on a pair whose lag drifts from 1 to 4.

# %%
import numpy as np

from causalts.experimental.leadlag import (
    lag_instability,
    phase_lag_table,
    sticky_hmm_lags,
)
from causalts.plotting import (
    phase_links_from_table,
    plot_lag_path,
    plot_lag_probability,
    plot_phase_links,
)

rng = np.random.default_rng(3)
n = 2000
true_lag = np.repeat([1, 2, 3, 4], n // 4)  # the lag drifts from 1 to 4
x = rng.normal(size=n)
y = rng.normal(size=n)
for t in range(4, n):
    y[t] += 0.8 * x[t - true_lag[t]]

r = lag_instability(x, y, max_lag=6, evidence="auto", n_boot=19, seed=0)
fig, ax = plot_lag_path(
    r.lag_path, true=true_lag, title="plot_lag_path: estimated lag over time"
)

# %% [markdown]
# `plot_lag_probability` shows how likely each lag is at each time, here the posterior of the sticky-HMM baseline, with its own most probable (Viterbi) path on top.

# %%
hmm = sticky_hmm_lags(x, y, max_lag=6)
fig, ax = plot_lag_probability(
    hmm.posterior[:, : len(hmm.lags)],
    hmm.lags,
    path=hmm.viterbi_path,
    true=true_lag,
    title="plot_lag_probability: probability of each lag",
)

# %% [markdown]
# `plot_phase_links` draws lags set by a cycle, such as the day of the week: a weekend cause lands on Monday, and Tuesday to Friday act the same day. The default layout draws the cause phases on top and the effect phases below, with an arrow per link; `layout="ring"` wraps the cycle around two rings, with color and width by link strength.

# %%
days = 7 * 300  # daily data, Monday first
d = np.arange(days) % 7
cause = rng.normal(size=days)
effect = rng.normal(size=days)
for t in range(7, days):
    if d[t] == 0:
        effect[t] += 0.6 * (cause[t - 1] + cause[t - 2])  # weekend -> Monday
    elif d[t] <= 4:
        effect[t] += 0.6 * cause[t]  # Tuesday to Friday: same day
tab = phase_lag_table(cause, effect, period=7, max_lag=3, n_perm=199, seed=0)
links = phase_links_from_table(tab.corr, tab.pvalue_fwer, alpha=0.05)
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, ax = plot_phase_links(
    links, labels=DAYS, source_label="cause", target_label="effect", figsize=(6, 2)
)

# %%
fig, ax = plot_phase_links(
    links,
    labels=DAYS,
    source_label="cause",
    target_label="effect",
    layout="ring",
    scale="global",
    cmap="viridis_r",
    colorbar=True,
    figsize=(6, 4.5),
)
