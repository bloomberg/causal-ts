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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/tigramite_integration.ipynb)

# %% [markdown]
# # Tigramite Integration
#
# Run tigramite's discovery algorithms (PCMCI+, PCMCI, LPCMCI, PC-stable, etc.) from within causal-ts and feed results directly into the full effects/forecasting/query pipeline.
#
# **Features demonstrated:**
# 1. PCMCI+ with tigramite's ParCorr (+ CDNOTS+ baseline comparison)
# 2. PCMCI+ with causal-ts CI tests (ParCorr, SplitKCI, RCoT)
# 3. LPCMCI for latent confounder detection
# 4. Generic dispatcher (`run_tigramite`) for other algorithms
# 5. Head-to-head comparison: CDNOTS and CDNOTS+ vs PCMCI+ and PCMCI on ex3, plus a nonlinear example
# 6. Downstream integration: effects, queries, forecasting on tigramite outputs

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts[dowhy,tigramite] @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from causalts.synthetic_data.synthetic_datasets import ex2, ex3
from causalts.utils import evaluate_graph
import causalts.plotting as tp

# dowhy.gcm.fit() passes `disable=not config.show_progress_bars` explicitly,
# so TQDM_DISABLE and friends do not reach it -- this is the only switch that
# keeps the stored outputs free of progress-bar spam on re-execution.
from dowhy.gcm.config import disable_progress_bars

disable_progress_bars()

# %% [markdown]
# ## 1. PCMCI+ with Tigramite's ParCorr
#
# The simplest usage — pass a string CI test name and get a standard binary graph back.

# %%
from causalts import run_pcmciplus, run_cdnots, run_cdnots_plus
from causalts.ci_tests import ParCorr

result = ex2(seed=42, T=300)
df = result['df']
true_graph = result['ground_truth']
var_names = df.columns.tolist()
print(f'{result["name"]}, T={len(df)}, max_lag={result["max_lag"]}')

# Run PCMCI+ with tigramite's ParCorr
G_pcmci, info = run_pcmciplus(df, tau_max=3, ci_test='tigramite:parcorr', pc_alpha=0.01)
m_pcmci = evaluate_graph(G_pcmci, true_graph)

# Run CDNOTS+ as baseline
ci = ParCorr(data=df.values)
_res = run_cdnots_plus(df, ci, num_lags=3, include_C=False, alpha=0.01)
G_cdnots_ex2 = _res.cg_tig
m_cdnots = evaluate_graph(G_cdnots_ex2, true_graph)

print(f'\n{"Method":<12} {"F1":>6} {"Prec":>6} {"Rec":>6} {"SHD":>5} {"Edges":>6}')
print('-' * 45)
print(f'{"PCMCI+":<12} {m_pcmci["F1"]:>6.3f} {m_pcmci["Precision"]:>6.3f} '
      f'{m_pcmci["TPR"]:>6.3f} {m_pcmci["SHD"]:>5} {int(G_pcmci.sum()):>6}')
print(f'{"CDNOTS+":<12} {m_cdnots["F1"]:>6.3f} {m_cdnots["Precision"]:>6.3f} '
      f'{m_cdnots["TPR"]:>6.3f} {m_cdnots["SHD"]:>5} {int(G_cdnots_ex2.sum()):>6}')

# %%
# Side-by-side: PCMCI+ vs CDNOTS+ on ex2
fig, axes = plt.subplots(1, 2, figsize=(8, 4))

pos = tp.compare_graphs(
    true_graph, G_pcmci, var_names=var_names,
    fig_ax=(fig, axes[0]),
    node_layout='auto', node_size=0.15,
    title=f'PCMCI+: F1={m_pcmci["F1"]:.2f}, Prec={m_pcmci["Precision"]:.2f}',
    legend_loc='lower right', arrow_linewidth=3,
    return_pos=True,
)

tp.compare_graphs(
    true_graph, G_cdnots_ex2, var_names=var_names,
    fig_ax=(fig, axes[1]),
    node_layout='auto', node_size=0.15,
    legend_loc='lower right',
    node_pos=pos[2],arrow_linewidth=3,
    title=f'CDNOTS+: F1={m_cdnots["F1"]:.2f}, Prec={m_cdnots["Precision"]:.2f}',
)

plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. PCMCI+ with Causal-TS CI Tests
#
# Pass any causal-ts CI test instance (a `CIT_Base` subclass) directly — the adapter wraps it automatically for tigramite. A plain registry name such as `ci_test='parcorr'` or `'kci'` also runs the causal-ts test; `'tigramite:<name>'` runs tigramite's.
#
# This lets you use causal-ts's tests (GPU-capable ones such as SplitKCI, KCI, DFCIT, RCoT, and CPU ones such as RAFT or GCM) with PCMCI+'s discovery algorithm. `device='cpu'` is used below so the notebook runs without a GPU.

# %%
from causalts.ci_tests import ParCorr

# causal-ts ParCorr — partial correlation (CPU, or CUDA/MPS with torch)
ct_parcorr = ParCorr(data=df.values, device='cpu')
G_ct_parcorr, info_ct = run_pcmciplus(df, tau_max=3, ci_test=ct_parcorr, pc_alpha=0.01)

m_ct = evaluate_graph(G_ct_parcorr, true_graph)
print(f'PCMCI+ (causal-ts ParCorr): F1={m_ct["F1"]:.3f}, '
      f'Precision={m_ct["Precision"]:.3f}, Recall={m_ct["TPR"]:.3f}')

# %%
from causalts.ci_tests import SplitKCI, RCoT


# SplitKCI — nonlinear kernel CI test, 10-20x faster than KCI
# RCoT — random-feature approximation of a kernel CI test
splitkci = SplitKCI(data=df.values, device='cpu')
rcot = RCoT(data=df.values, num_f=25, num_f2=10, device='cpu')
G_splitkci, _ = run_pcmciplus(df, tau_max=3, ci_test=splitkci, pc_alpha=0.05)
G_rcot, _ = run_pcmciplus(df, tau_max=3, ci_test=rcot, pc_alpha=0.05)

m_sk = evaluate_graph(G_splitkci, true_graph)
m_rcot = evaluate_graph(G_rcot, true_graph)
print(f'PCMCI+ (SplitKCI, T=300): F1={m_sk["F1"]:.3f}, '
      f'Precision={m_sk["Precision"]:.3f}, Recall={m_sk["TPR"]:.3f}')
print(f'PCMCI+ (RCoT, T=300): F1={m_rcot["F1"]:.3f}, '
      f'Precision={m_rcot["Precision"]:.3f}, Recall={m_rcot["TPR"]:.3f}')

# %% [markdown]
# ## 3. LPCMCI — Latent Confounder Detection
#
# LPCMCI extends PCMCI+ to handle latent (hidden) confounders. It outputs a Partial Ancestral Graph (PAG) with richer edge types:
# - `-->` : definite cause
# - `o->` : possible cause (could be confounded)
# - `<->` : latent confounder present
# - `o-o` : fully undetermined
#
# **Note on the binary output:** The binary `G_hat` includes both `-->` and `o->` as directed edges and always excludes `<->`, which asserts that there is *no* direct edge. The full PAG with all edge types is preserved in `info["graph_raw"]`, and `info["edge_types"]` gives a count summary. Use the raw PAG when the distinction between definite (`-->`) and possible (`o->`) causes matters.

# %%
from causalts import run_lpcmci

G_lpcmci, info_lpc = run_lpcmci(df, tau_max=3, ci_test='tigramite:parcorr', pc_alpha=0.05)

m_lpc = evaluate_graph(G_lpcmci, true_graph)
print(f'LPCMCI: F1={m_lpc["F1"]:.3f}, Precision={m_lpc["Precision"]:.3f}, '
      f'Recall={m_lpc["TPR"]:.3f}')
print(f'\nEdge types in PAG: {info_lpc["edge_types"]}')
print(f'Binary edges (incl. o->): {int(G_lpcmci.sum())}')
print(f'\nThe full PAG is in info["graph_raw"] (shape {info_lpc["graph_raw"].shape}).')
print('Use it to distinguish definite causes (-->) from possible ones (o->).')

# %%
# Inspect the raw PAG edge types
raw = info_lpc['graph_raw']
print('PAG edges (non-empty):')
for i in range(raw.shape[0]):
    for j in range(raw.shape[1]):
        for tau in range(raw.shape[2]):
            if raw[i, j, tau] != '':
                marker = ' *' if raw[i, j, tau] in ('o->', '<->', 'o-o') else ''
                print(f'  {var_names[i]}(t-{tau}) {raw[i,j,tau]} {var_names[j]}(t){marker}')

# %% [markdown]
# ex2 is fully observed, so there is no latent confounder for LPCMCI to find. The two `<->` marks (`X3(t-1) <-> X5(t)` and `X4(t-3) <-> X2(t)`) are therefore finite-sample errors: neither pair is adjacent in the true graph. Because `<->` asserts that there is no direct edge, the binary graph leaves both out, which happens to be correct here. Of the three `o->` marks, `X0(t-2) o-> X1(t)` and `X0(t-3) o-> X2(t)` are true edges and `X0(t-3) o-> X1(t)` is a false positive; LPCMCI marks them `o->` because, allowing for hidden variables, it cannot rule out a latent common cause.

# %%
# Visualize LPCMCI discovered graph vs true
tp.compare_graphs(
    true_graph, G_lpcmci, var_names=var_names,
    figsize=(12, 5), node_layout='auto', node_size=0.15,
    legend_loc='lower right', arrow_linewidth=3,
    title=f'LPCMCI (PAG -> binary): F1={m_lpc["F1"]:.2f}, Prec={m_lpc["Precision"]:.2f}',
)

# %% [markdown]
# ## 4. Generic Dispatcher
#
# `run_tigramite()` is a single entry point for all tigramite algorithms.

# %%
from causalts import run_tigramite

methods_to_test = ['pcmciplus', 'pcmci', 'lpcmci']

results = {}
for method in methods_to_test:
    G, info = run_tigramite(df, method=method, tau_max=3, ci_test='tigramite:parcorr')
    m = evaluate_graph(G, true_graph)
    results[method] = {'G': G, 'info': info, 'metrics': m}
    print(f'{method:12s}: F1={m["F1"]:.3f}, Prec={m["Precision"]:.3f}, '
          f'Rec={m["TPR"]:.3f}, edges={int(G.sum())}')

# %% [markdown]
# ## 4b. Result objects and `discover_df`
#
# With `return_result=True`, `run_pcmciplus`, `run_pcmci` and `run_lpcmci` return a `TigramiteResult` instead of the `(G_hat, info)` tuple (the tuple stays the default). It is a causal-ts result object: `.cg_tig` is the same binary graph, `.to_marks()` keeps tigramite's own edge marks (`o-o`, `x-x`, `o->`, `<->`), and `.plot()` draws them.

# %%
res = run_pcmciplus(df, tau_max=3, ci_test='tigramite:parcorr', pc_alpha=0.01, return_result=True)
print(type(res).__name__, res.cg_tig.shape)
print('cg_tig equals the tuple graph:', np.array_equal(res.cg_tig, G_pcmci))

marks = res.to_marks()
print('Edge marks:')
for i, j, lag in zip(*np.nonzero(marks != '')):
    if lag > 0 or i < j:  # lag-0 marks are stored in both directions
        print(f'  {var_names[i]}(t-{lag}) {marks[i, j, lag]} {var_names[j]}(t)')

# %%
res.plot()
plt.show()

# %% [markdown]
# `discover_df` runs the same methods by name (`'pcmci'`, `'pcmciplus'`, `'lpcmci'`); `alpha` sets PCMCI+'s `pc_alpha` (PCMCI's `alpha_level`). Left unset, `ci_test` is causal-ts's `'parcorr'` (`ParCorr`); `ci_test='tigramite:parcorr'` selects tigramite's. On the command line this is `causal-ts discover data.csv --algorithm pcmciplus`.
#
# The result has the DoWhy bridge (`estimate_effect`, `fit_scm`, ...), but `bridge_policy` defaults to `"refuse"`: since `cg_tig` drops lag-0 `o-o`/`x-x` and `<->` links and draws LPCMCI's `o->` as directed, the bridge raises while such marks remain. Set `res.bridge_policy = "drop_unresolved"` to bridge without them.

# %%
from causalts.inspection import discover_df

res_df = discover_df(df, algorithm='pcmciplus', max_lag=3, alpha=0.01)
print(type(res_df).__name__)
print('Same graph as run_pcmciplus:', np.array_equal(res_df.cg_tig, res.cg_tig))
print('bridge_policy:', res_df.bridge_policy)

# %% [markdown]
# ## 5. Head-to-Head: CDNOTS vs PCMCI
#
# Compare causal-ts's CDNOTS against tigramite's algorithms on ex3 (Cascade Network, 11-Node).

# %%
from causalts import run_pcmci

result3 = ex3(seed=42, T=500)
df3 = result3['df']
true3 = result3['ground_truth']
var3 = df3.columns.tolist()
print(f'ex3: d={df3.shape[1]}, T={len(df3)}, true edges={int(true3.sum())}')

# CDNOTS
ci = ParCorr(data=np.zeros((2, 2)))
_res = run_cdnots(df3, ci, num_lags=3, priority=2,include_C=False, alpha=0.01)
G_cdnots3 = _res.cg_tig
m_cdn = evaluate_graph(G_cdnots3, true3)

# CDNOTS+
ci = ParCorr(data=np.zeros((2, 2)))
_resp = run_cdnots_plus(df3, ci, num_lags=3, priority=2,include_C=False, alpha=0.01)
G_cdnotsp3 = _resp.cg_tig
m_cdnotsp = evaluate_graph(G_cdnotsp3, true3)

# PCMCI+
G_pcmci3, _ = run_pcmciplus(df3, tau_max=3, ci_test='tigramite:parcorr', pc_alpha=0.01)
m_pcmci3 = evaluate_graph(G_pcmci3, true3)

# PCMCI
G_pcmci_orig, _ = run_pcmci(df3, tau_max=3, ci_test='tigramite:parcorr', alpha_level=0.01)
m_pcmci_orig = evaluate_graph(G_pcmci_orig, true3)

print(f'\n{"Method":<12} {"F1":>6} {"Prec":>6} {"Rec":>6} {"SHD":>5} {"Edges":>6}')
print('-' * 50)
for name, m, G in [('CDNOTS+', m_cdnotsp, G_cdnotsp3),
                   ('CDNOTS', m_cdn, G_cdnots3),
                    ('PCMCI+', m_pcmci3, G_pcmci3),
                    ('PCMCI', m_pcmci_orig, G_pcmci_orig)]:
    print(f'{name:<12} {m["F1"]:>6.3f} {m["Precision"]:>6.3f} {m["TPR"]:>6.3f} '
          f'{m["SHD"]:>5} {int(G.sum()):>6}')

# %%
# Compare graphs for all four methods side-by-side
fig, axes = plt.subplots(1, 4, figsize=(20, 6))

pos3 = tp.compare_graphs(
    true3, G_cdnots3, var_names=var3,
    fig_ax=(fig, axes[0]),
    node_layout='auto', node_size=0.12,
    arrow_linewidth=2.5, fn_linewidth=1.5,
    show_legend=False,
    title=f'CDNOTS: F1={m_cdn["F1"]:.2f}, Prec={m_cdn["Precision"]:.2f}, Rec={m_cdn["TPR"]:.2f}',
    return_pos=True,
)


tp.compare_graphs(
    true3, G_cdnotsp3, var_names=var3,
    fig_ax=(fig, axes[1]),
    node_layout='auto', node_size=0.12,
    arrow_linewidth=2.5, fn_linewidth=1.5,
    show_legend=False,
    title=f'CDNOTS+: F1={m_cdnotsp["F1"]:.2f}, Prec={m_cdnotsp["Precision"]:.2f}, Rec={m_cdnotsp["TPR"]:.2f}',
)

tp.compare_graphs(
    true3, G_pcmci3, var_names=var3,
    fig_ax=(fig, axes[2]),
    node_layout='auto', node_size=0.12,
    arrow_linewidth=2.5, fn_linewidth=1.5,
    node_pos=pos3[2],
    show_legend=False,
    title=f'PCMCI+: F1={m_pcmci3["F1"]:.2f}, Prec={m_pcmci3["Precision"]:.2f}, Rec={m_pcmci3["TPR"]:.2f}',
)

tp.compare_graphs(
    true3, G_pcmci_orig, var_names=var3,
    fig_ax=(fig, axes[3]),
    node_layout='auto', node_size=0.12,
    arrow_linewidth=2.5, fn_linewidth=1.5,
    node_pos=pos3[2],
    show_legend=False,
    title=f'PCMCI: F1={m_pcmci_orig["F1"]:.2f}, Prec={m_pcmci_orig["Precision"]:.2f}, Rec={m_pcmci_orig["TPR"]:.2f}',
)

plt.tight_layout(); plt.show()

# %% [markdown]
# ### 5b. Nonlinear dataset: 5-Node Nonlinear System (ex1_nl, d=5) with KCI
#
# ex1_nl has nonlinear dependencies. Here we run CDNOTS, CDNOTS+, PCMCI+ and PCMCI with KCI (kernel CI test), and CDNOTS and PCMCI+ with ParCorr for comparison.

# %%
from causalts.synthetic_data.synthetic_datasets import ex1_nl
from causalts.ci_tests import KCI
from causalts import run_pcmci

result_nl = ex1_nl(seed=42, T=300)
df_nl = result_nl['df']
true_nl = result_nl['ground_truth']
var_nl = df_nl.columns.tolist()
print(f'ex1_nl: d={df_nl.shape[1]}, T={len(df_nl)}, true edges={int(true_nl.sum())}')

# CDNOTS+ with KCI
kci = KCI(data=df_nl.values, device='cpu')
_res = run_cdnots_plus(df_nl, kci, num_lags=3, include_C=False, alpha=0.05)
G_cdnp_nl = _res.cg_tig
m_cdnp_nl = evaluate_graph(G_cdnp_nl, true_nl)

# CDNOTS with KCI
_res = run_cdnots(df_nl, kci, num_lags=3, include_C=False, alpha=0.05)
G_cdn_nl = _res.cg_tig
m_cdn_nl = evaluate_graph(G_cdn_nl, true_nl)

# PCMCI+ with KCI
kci2 = KCI(data=df_nl.values, device='cpu')
G_pcmci_nl, _ = run_pcmciplus(df_nl, tau_max=3, ci_test=kci2, pc_alpha=0.05)
m_pcmci_nl = evaluate_graph(G_pcmci_nl, true_nl)

# PCMCI with KCI
# kci3 = KCI(data=df_nl.values, device='cpu')
G_pcmci_o_nl, _ = run_pcmci(df_nl, tau_max=3, ci_test=kci2, alpha_level=0.05)
m_pcmci_o_nl = evaluate_graph(G_pcmci_o_nl, true_nl)

# Linear baselines: CDNOTS and PCMCI+ with ParCorr
_res = run_cdnots(df_nl, ParCorr(data=np.zeros((2, 2))), num_lags=3,
                  include_C=False, alpha=0.05)
G_cdn_nl_pc = _res.cg_tig
m_cdn_nl_pc = evaluate_graph(G_cdn_nl_pc, true_nl)
G_pcmci_nl_pc, _ = run_pcmciplus(df_nl, tau_max=3, ci_test='tigramite:parcorr', pc_alpha=0.05)
m_pcmci_nl_pc = evaluate_graph(G_pcmci_nl_pc, true_nl)

print(f'\n{"Method":<18} {"F1":>6} {"Prec":>6} {"Rec":>6} {"SHD":>5} {"Edges":>6}')
print('-' * 55)
for name, m, G in [('CDNOTS (KCI)', m_cdn_nl, G_cdn_nl),
                   ('CDNOTS+(KCI)', m_cdnp_nl, G_cdnp_nl),
                   ('PCMCI+ (KCI)', m_pcmci_nl, G_pcmci_nl),
                   ('PCMCI  (KCI)', m_pcmci_o_nl, G_pcmci_o_nl),
                   ('CDNOTS (ParCorr)', m_cdn_nl_pc, G_cdn_nl_pc),
                   ('PCMCI+ (ParCorr)', m_pcmci_nl_pc, G_pcmci_nl_pc)]:
    print(f'{name:<18} {m["F1"]:>6.3f} {m["Precision"]:>6.3f} {m["TPR"]:>6.3f} '
          f'{m["SHD"]:>5} {int(G.sum()):>6}')

# %%
# Compare graphs side-by-side for ex1_nl with KCI
fig, axes = plt.subplots(1, 4, figsize=(12, 4))

pos_nl = tp.compare_graphs(
    true_nl, G_cdn_nl, var_names=var_nl,
    fig_ax=(fig, axes[0]),
    node_layout='auto', node_size=0.15,
    arrow_linewidth=3, fn_linewidth=1,
    show_legend=False,
    show_self_loops=True,
    title=f'CDNOTS: F1={m_cdn_nl["F1"]:.2f}, SHD={m_cdn_nl["SHD"]}',
    return_pos=True,
)

tp.compare_graphs(
    true_nl, G_cdnp_nl, var_names=var_nl,
    fig_ax=(fig, axes[1]),
    node_layout='auto', node_size=0.15,
    arrow_linewidth=3, fn_linewidth=1,
    show_legend=False,
    show_self_loops=True,
    title=f'CDNOTS+: F1={m_cdnp_nl["F1"]:.2f}, SHD={m_cdnp_nl["SHD"]}',
    node_pos=pos_nl[2],
)
tp.compare_graphs(
    true_nl, G_pcmci_nl, var_names=var_nl,
    fig_ax=(fig, axes[2]),
    node_layout='auto', node_size=0.15,
    arrow_linewidth=3, fn_linewidth=1,
    node_pos=pos_nl[2],
    show_legend=False,
    show_self_loops=True,
    title=f'PCMCI+: F1={m_pcmci_nl["F1"]:.2f}, SHD={m_pcmci_nl["SHD"]}',
)

tp.compare_graphs(
    true_nl, G_pcmci_o_nl, var_names=var_nl,
    fig_ax=(fig, axes[3]),
    node_layout='auto', node_size=0.15,
    arrow_linewidth=3, fn_linewidth=1,
    node_pos=pos_nl[2],
    show_legend=False,
    show_self_loops=True,
    title=f'PCMCI: F1={m_pcmci_o_nl["F1"]:.2f}, SHD={m_pcmci_o_nl["SHD"]}',
)

plt.suptitle('ex1_nl (nonlinear, d=5) — all methods use KCI (kernel CI test)', y=1.02)
plt.tight_layout(); plt.show()

# %% [markdown]
# On this dataset the kernel test improves on ParCorr for both CDNOTS (F1 0.53 vs 0.38) and PCMCI+ (0.71 vs 0.56). With T=300, CDNOTS with KCI recovers only 4 of the 9 true edges and CDNOTS+ and PCMCI+ recover 6; PCMCI finds all 9 but adds 4 false positives. For nonlinear data the library's recommended default CI test is `raft` (fast, but it tests conditional-mean dependence only); KCI is used here as a full conditional-independence test.

# %% [markdown]
# ## 6. Downstream Integration
#
# With `return_result=True`, `run_pcmciplus` returns a `TigramiteResult`, a causal-ts result object, so effect estimation and the SCM methods are available on it directly. The run below is the same PCMCI+ configuration as `G_pcmci3` in section 5 (ex3, `tau_max=3`, `pc_alpha=0.01`), so the numbers are comparable.
#
# PCMCI+ leaves one contemporaneous pair unoriented (`o-o`). The DoWhy bridge will not pick a direction for it (`bridge_policy="refuse"`, the default), so the first call fails with an explanation. With `bridge_policy="drop_unresolved"` it bridges without that pair, which is the same graph as `G_pcmci3` (its binary rendering leaves the pair out too).

# %%
res3 = run_pcmciplus(df3, tau_max=3, ci_test='tigramite:parcorr', pc_alpha=0.01, return_result=True)
print(type(res3).__name__, '| same graph as G_pcmci3:', np.array_equal(res3.cg_tig, G_pcmci3))

try:
    res3.estimate_effect('PKC', 'Mek', treatment_lag=1, confidence_intervals=False)
except ValueError as e:
    print(f'\nRefused: {e}')

res3.bridge_policy = 'drop_unresolved'
est = res3.estimate_effect('PKC', 'Mek', treatment_lag=1, confidence_intervals=False)
print(f'\nATE PKC(t-1) -> Mek: {est.value:.4f}')

# %% [markdown]
# `summary()` lists the edges, tests the fitted transition structure against the data and ranks the parents of one target by arrow strength. `counterfactual()` answers "what would `Erk` have been, row by row, had `Mek(t-2)` been 3?" on the observed data.

# %%
_ = res3.summary(top_k=5)

# %%
np.random.seed(0)
cf = res3.counterfactual({'Mek_lag2': 3.0}, target='Erk')
print(f'Counterfactual Erk with Mek(t-2) set to 3: mean={cf.mean():.3f} '
      f'over {len(cf)} rows (observed mean {df3["Erk"].mean():.3f})')

# %% [markdown]
# `wrap_graph()` is the route for binary arrays from third-party tools, and for the probabilistic query and forecasting API (`interventional_query`, `observational_query`, `forecast`), which lives on `WrappedGraph` rather than on result objects. `wrap_graph` takes an array, not a result object, so pass `res3.cg_tig` together with the data.
#
# The interventional query below sets **lagged** nodes. The SCM is fitted on the lag-embedded transition DAG, where every edge points from a lagged node (`Mek_lag2`) into a current-time node (`Erk`); current-time nodes have no children, so intervening on one would leave every other variable unchanged. See the [Probabilistic Queries notebook](probabilistic_queries.ipynb) for details.

# %%
from causalts.effects import wrap_graph

cg = wrap_graph(res3.cg_tig, df3)
print(cg)

# The query samplers use NumPy's global random state
np.random.seed(0)

print(f'\nObserved Erk: mean={df3["Erk"].mean():.3f}, std={df3["Erk"].std():.3f}')

print('Parents of Erk in the PCMCI+ graph:',
      [f'{var3[i]}_lag{lag}' for i, lag in zip(*np.nonzero(res3.cg_tig[:, var3.index('Erk'), :]))])

# Interventional query on a lagged node
intv = cg.interventional_query({'Mek_lag2': 3.0}, targets='Erk', n_samples=3000)
summary = cg.query_summary(intv)
print(f'\nInterventional: P(Erk | do(Mek_lag2=3))')
print(summary.round(3))

# Observational query on current-time nodes
obs = cg.observational_query({'Mek': 3.0, 'PKA': 2.0}, targets='Erk', n_samples=10000)
summary_obs = cg.query_summary(obs)
print(f'\nObservational: P(Erk | Mek~3, PKA~2)  (ESS={1 / (obs["_weight"]**2).sum():.0f} of 10000)')
print(summary_obs.round(3))

# %% [markdown]
# In the PCMCI+ graph `Erk` has two parents, `Mek_lag2` and `Erk_lag1` (PCMCI+ misses the true edge `PKA(t-1) → Erk(t)`; the local Markov violation at `Erk` that `summary()` reports above is consistent with that). Setting `Mek_lag2=3` moves the mean of `Erk` from 0.07 to about -0.8. The row-by-row counterfactual above lands at the same place (mean about -0.83). `Erk(t)` shares no parent with `Mek(t)` or `PKA(t)` in this graph, so conditioning on Mek≈3 and PKA≈2 carries no information about `Erk`. Its observational mean (-0.12) stays near the observed mean (0.07); the gap is about two standard errors of an importance-weighted estimate that rests on only 276 effective samples, so it does not indicate an effect.

# %% [markdown]
# `cg.forecast()` fits a `CausalForecaster` on the graph. The MAE below is **in-sample**: the forecaster is fitted on `df3` and its one-step predictions are scored on the same `df3`. See the [Causal Forecasting notebook](forecasting.ipynb) for a train/test evaluation.

# %%
forecaster = cg.forecast()
pred = forecaster.predict(df3)
print('In-sample one-step fit of the forecaster on the PCMCI+ graph:')
for col in pred.columns[:5]:
    mae = (pred[col] - df3[col]).abs().mean()  # same row index; NaN warm-up rows skipped
    print(f'  {col}: MAE = {mae:.4f}')

# %% [markdown]
# ## 7. Available CI Tests
#
# Both tigramite's own tests and causal-ts CI tests can be used. See the CI-tests guide in the docs for which test suits which data.

# %%
print('Tigramite CI tests (pass as "tigramite:<name>"; names only tigramite has also work bare):')
print('  "parcorr"        — Partial correlation (fast, linear)')
print('  "robust_parcorr" — Robust partial correlation (handles outliers)')
print('  "parcorr_mult"   — Partial correlation for multivariate X/Y')
print('  "cmiknn"         — Conditional mutual information via k-NN (nonlinear)')
print('  "cmiknn_mixed"   — CMI k-NN for mixed discrete-continuous')
print('  "gpdc"           — Gaussian process distance correlation')
print('  "gpdc_torch"     — GPDC with PyTorch backend')
print('  "gsquared"       — G-squared test for discrete data')
print()
print('Causal-TS CI tests (pass an instance, or the registry name, e.g. "parcorr"):')
print('  GPU-capable (CUDA or CPU):')
print('  ParCorr(data)    — Partial correlation (linear)')
print('  SplitKCI(data)   — Split kernel CI (nonlinear, 10-20x faster than KCI)')
print('  KCI(data)        — Full kernel CI (nonlinear)')
print('  RCoT(data)       — Randomized conditional correlation test (kernel CI approximation)')
print('  DFCIT(data)      — Distribution-free CI')
print('  LinSig(data)     — Linear signature-kernel CI (stochastic processes)')
print('  CMIknn(data)     — Conditional mutual information via k-NN')
print('  CPU-only:')
print('  RAFTCI(data)        — Random-feature F-test, additive (conditional mean, fast)')
print('  RIFTCI(data)        — RAFT with interaction-aware adjustment for Z (conditional mean)')
print('  GCM(data)           — Generalised covariance measure (residual score)')
print('  WGCM(data)          — Weighted GCM (sign-changing conditional covariance)')
print('  PCM(data)           — Projected covariance measure (conditional mean)')

# %% [markdown]
# ## Summary
#
# | Function | Algorithm | Latent confounders? | Edge types |
# |---|---|---|---|
# | `run_pcmciplus()` | PCMCI+ | No | `-->`; at lag 0 also `o-o` (unoriented) and `x-x` (conflict) |
# | `run_pcmci()` | PCMCI | No | `-->` at lags ≥ 1; `o-o` at lag 0 |
# | `run_lpcmci()` | LPCMCI | Yes | `-->`, `o->`, `<->`, `o-o`, `x-x` |
# | `run_tigramite(method=...)` | Any of the above + pcalg, pc_stable, fullci, bivci | Depends | Varies |
#
# All return `(G_hat, info)` by default, where `G_hat` is a standard binary `(d, d, max_lag+1)` graph compatible with:
# - `evaluate_graph()` for benchmarking
# - `wrap_graph()` for effects, queries, forecasting
# - `compare_graphs()` for visualization
#
# With `return_result=True`, `run_pcmci()`, `run_pcmciplus()` and `run_lpcmci()` return a `TigramiteResult` instead: a causal-ts result object with `.cg_tig`, `.plot()`, `.to_marks()` (tigramite's own marks) and the DoWhy bridge methods. See section 4b for the result object and `discover_df`, and section 6 for effect estimation on it.
#
# The binary conversion keeps `-->` and `o->` as directed edges, never writes `<->`, and by default drops lag-0 `o-o` and `x-x` marks, because a binary array cannot express "adjacent but unoriented". The raw graph is always in `info["graph_raw"]`; to keep lag-0 adjacencies as symmetric 1s, re-render it with `causalts.tigramite_discovery.tigramite_graph_to_binary(info["graph_raw"], undirected="bidirected", conflict="bidirected")`.
#
# causal-ts CI tests are auto-wrapped via `CITestAdapter` — just pass the instance.
