# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/cdnots_or_cdnots_plus.ipynb)

# %% [markdown]
# # CDNOTS or CDNOTS+?
#
# Both discover causal structure in nonstationary time series, and both use the
# same surrogate variable `C` to absorb distribution shift. They differ in **how
# the skeleton is searched**.
#
# - **CDNOTS** uses a PC-style search: iterate over all pairs at increasing
#   conditioning-set depth. At a hub of degree 22 and depth 5 that is
#   $\binom{21}{5} = 20{,}349$ conditioning sets for a *single* pair. With finite
#   samples, some subset will make a true edge look independent, and the edge is
#   removed.
# - **CDNOTS+** uses PCMCI+'s two-phase search: phase 1 finds a superset of each
#   variable's lagged parents; phase 2 re-tests each link conditioning only on
#   *those* parents plus contemporaneous subsets. Conditioning sets stay small,
#   so power survives at hubs.
#
# ## TL;DR: which to use
#
# | your data | use |
# |---|---|
# | dense graphs, or graphs with hubs | **CDNOTS+**: up to +0.08 F1 with ParCorr on linear data |
# | sparse or moderately dense graphs | **CDNOTS+**: still ahead with ParCorr (+0.01 to +0.08), and never materially worse |
# | nonlinear data with a nonlinear test (RaFT) | either: they are within about 0.02 F1 of each other |
#
# CDNOTS+ is the safer default. The rest of this notebook shows why, and where
# the difference comes from.

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import matplotlib.pyplot as plt

from causalts import run_cdnots, run_cdnots_plus
from causalts.ci_tests import ParCorr
from causalts.synthetic_data.synthetic_datasets import generate_scp
from causalts.utils import evaluate_graph

ALPHA = 0.01

# %% [markdown]
# ## 1. The effect, live
#
# A dense scale-free graph: 20 variables, mean degree 8, 300 time steps, linear
# mechanisms, maximum lag 2, and 30% of the edges contemporaneous. Both methods
# use ParCorr at `alpha=0.01`. This is one cell of the density study in
# section 2.

# %%
rows = []
for seed in range(3):
    ds = generate_scp(20, 300, seed, mechanism='linear', topology='scale_free',
                      max_lag=2, n_links=80, contemp_fraction=0.3)
    df, gt = ds['df'], ds['ground_truth']
    d = gt.shape[0]
    for name, fn in [('CDNOTS', run_cdnots), ('CDNOTS+', run_cdnots_plus)]:
        res = fn(df, ParCorr(df.to_numpy()), num_lags=2, alpha=ALPHA,
                 show_progress=False)
        m = evaluate_graph(res.cg_tig[:d, :d], gt)  # the C node row is not scored
        rows.append((seed, name, m['F1'], m['Precision'], m['TPR']))

print(f"{'seed':>4s} {'method':10s} {'F1':>7s} {'Prec':>7s} {'Recall':>7s}")
for r in rows:
    print(f"{r[0]:4d} {r[1]:10s} {r[2]:7.3f} {r[3]:7.3f} {r[4]:7.3f}")

# %% [markdown]
# CDNOTS+ is ahead on every seed, by about 0.1 F1, and on both sides of it: it
# recovers more of the true edges (recall) and keeps fewer false ones
# (precision). At a hub, CDNOTS's PC-style search tries many conditioning sets,
# and with 300 samples some of them make a true edge look independent.

# %% [markdown]
# ## 2. When does it help? Density and sample size
#
# A larger study swept Erdős–Rényi, scale-free and small-world graphs with mean
# degree 1.5 to 8, $d \in \{20, 40\}$, $T \in \{300, 1000, 2000\}$, 10 seeds
# per setting and `alpha=0.01`: 1,760 problems. It pairs linear data with
# ParCorr and spline (nonlinear) data with RaFT. Mean paired gap
# F1(CDNOTS+) − F1(CDNOTS), by mean degree:
#
# | data / test | topology | ≤ 2 | 2–4 | 4–6 | > 6 | all |
# |---|---|---|---|---|---|---|
# | linear / ParCorr | Erdős–Rényi | +0.034 | +0.046 | +0.053 | +0.077 | +0.051 |
# | | scale-free | +0.065 | +0.075 | +0.065 | +0.081 | +0.072 |
# | | small-world | +0.008 | +0.045 | +0.067 | +0.081 | +0.049 |
# | spline / RaFT | Erdős–Rényi | +0.007 | −0.001 | +0.004 | +0.019 | +0.005 |
# | | scale-free | +0.004 | +0.004 | +0.011 | +0.015 | +0.007 |
# | | small-world | +0.003 | −0.004 | −0.001 | +0.021 | +0.003 |

# %%
# The table above as a chart.
BINS = ['≤ 2', '2–4', '4–6', '> 6']
GAP = {
    'linear / ParCorr': {'Erdős–Rényi': [0.034, 0.046, 0.053, 0.077],
                         'scale-free': [0.065, 0.075, 0.065, 0.081],
                         'small-world': [0.008, 0.045, 0.067, 0.081]},
    'spline / RaFT': {'Erdős–Rényi': [0.007, -0.001, 0.004, 0.019],
                      'scale-free': [0.004, 0.004, 0.011, 0.015],
                      'small-world': [0.003, -0.004, -0.001, 0.021]},
}
COLORS = {'Erdős–Rényi': '#257de0', 'scale-free': '#f47230', 'small-world': '#00b894'}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
x, w = np.arange(len(BINS)), 0.26
for ax, (pair, by_topo) in zip(axes, GAP.items()):
    for k, (topo, vals) in enumerate(by_topo.items()):
        ax.bar(x + (k - 1) * w, vals, w, color=COLORS[topo], label=topo,
               edgecolor='white', linewidth=1.5)
    ax.axhline(0, color='#8a8a8a', lw=0.8)
    ax.set_xticks(x, BINS)
    ax.set_xlabel('mean degree')
    ax.set_title(pair)
    ax.grid(axis='y', alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('F1(CDNOTS+) − F1(CDNOTS)')
axes[1].legend(frameon=False, fontsize=9, loc='upper left')
plt.tight_layout(); plt.show()

# %% [markdown]
# **With ParCorr on linear data the gain grows with density**, in all three
# topologies, and is larger with fewer samples: +0.057 overall, +0.071 at
# T=300 and +0.048 at T=2000. **With RaFT on spline data the two methods are
# within about 0.02 everywhere** (+0.005 overall). The study pairs each kind of data
# with one test, so it does not say whether the smaller gap comes from the
# nonlinearity or from RaFT.

# %% [markdown]
# ## 3. CDNOTS+ and PCMCI+
#
# CDNOTS+ borrows PCMCI+'s skeleton search, so on stationary data it should
# behave like PCMCI+, and it does. In the density study the mean F1 difference
# from PCMCI+ is within 0.001 in every group, and in a separate benchmark of
# stationary problems (linear, spline and MLP mechanisms; ParCorr and RaFT) it
# is within 0.002.
#
# The difference is the `C` node, which PCMCI+ has no mechanism for. On the same
# mechanisms and tests with mean shifts, CDNOTS+ is ahead of PCMCI+ by +0.017 to
# +0.029 F1, and by +0.019 to +0.034 when the series are also strongly
# autoregressive. On linear data, detrending before PCMCI+ does as well; with
# RaFT on spline or MLP data, CDNOTS+ is also ahead of detrended PCMCI+ (+0.021
# to +0.035). Neither method helps against variance shifts.

# %% [markdown]
# ## 4. Choosing alpha
#
# `run_cdnots_plus` defaults to `alpha=0.01` and `run_cdnots` to `alpha=0.05`.
# The comparisons above use `alpha=0.01` for both, so pass `alpha=0.01` to
# `run_cdnots` for a like-for-like run.
#
# ---
#
# ### Caveats
#
# All numbers here are synthetic: structural processes from `generate_scp` with
# Gaussian noise and maximum lag 2, with 30% of the edges contemporaneous. The
# live cell and the density study use stationary data, where the `C` node plays
# no part; section 3 is where it matters.
