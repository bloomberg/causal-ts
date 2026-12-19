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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/agentic_discovery.ipynb)

# %% [markdown]
# # Agentic Causal Discovery
#
# **From a DataFrame to a causal graph in six steps: load, inspect, discover (with an optional refinement), visualize, score, and check stability.**
#
# `causal-ts` recovers the *temporal causal graph* — who causes whom, and at which time lag — from multivariate time series. This tutorial walks the **agentic** workflow: let the library measure your data, recommend a configuration, run discovery, and read off the result.
#
# This is exactly the workflow the **`causal-ts-discovery` agent skill** automates inside coding agents such as Claude Code and OpenAI Codex. Here we drive it directly in Python so you can see each step. The same calls are available on the command line:
#
# ```bash
# causal-ts inspect data.csv          # data health + a recommended config
# causal-ts discover data.csv --json  # run discovery, print the edge list
# ```

# %% [markdown]
# ## Setup
#
# ```bash
# pip install causalts
# ```
#
# Everything below runs on CPU in a few seconds — no GPU required.

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
import warnings

# Two cosmetic, third-party warnings that don't affect results:
#  - PyTorch fires once when it wraps a read-only NumPy array;
#  - tqdm warns if ipywidgets is absent in the kernel.
warnings.filterwarnings('ignore', message='The given NumPy array is not writable')
warnings.filterwarnings('ignore', message='IProgress not found.*')

import json

import numpy as np
import pandas as pd

from causalts import inspect_df, discover_df, temporal_bootstrap
from causalts.inspection import edges_from_graph
from causalts.synthetic_data.synthetic_datasets import ex2
from causalts.utils.helpers import evaluate_graph

# %% [markdown]
# ## 1. Load your data
#
# Any *wide* table works: one **column per variable**, rows ordered in **time**, no index gymnastics required. Here we use a built-in six-node linear vector-autoregressive benchmark so that, at the end, we can score the recovered graph against a known ground truth.

# %%
data = ex2()          # a small, deterministic synthetic benchmark
df = data['df']

print(f"{data['name']}: {df.shape[0]} timesteps x {df.shape[1]} variables")
df.head()

# %% [markdown]
# ## 2. Inspect — data health and a recommended configuration
#
# `inspect_df` returns a single JSON-serializable report:
#
# - **`data`** — shape, missing values, constant or discrete columns
# - **`facts`** — measured properties: linearity, stationarity, a suggested maximum lag, a latent-factor check (`latent_factor`) and a check for lagged parents that move only the noise variance (`variance_dependence`)
# - **`recommendation`** — a discovery algorithm, a conditional-independence test, an optional refinement step (`refine`), and a nonstationarity (C-node) preset, each justified in `rationale`
# - **`cost_class`** — a rough compute estimate (`cheap` / `moderate` / `expensive`)
# - **`warnings`** — data-health flags worth a human's attention
#
# You are never obliged to follow the recommendation, but it is a sensible default derived from the data itself rather than a guess.

# %%
report = inspect_df(df)

print('cost_class:', report['cost_class'])
print('warnings :', report['warnings'] or 'none')
print('\nfacts:')
print(json.dumps(report['facts'], indent=2, default=str))
print('\nrecommendation:')
print(json.dumps(report['recommendation'], indent=2, default=str))

# %% [markdown]
# Reading the recommendation:
#
# - **Discovery** is always **CDNOTS**, at any number of variables; its cost in `d` is set by the CI test rather than by the algorithm.
# - **CI test.** The series look approximately **linear** and no variance-only parents were found, so partial correlation (**parcorr**) is the fast, well-calibrated choice. Discrete or mixed columns would switch this to `cmiknn-mixed`, variance-only parents to `rcot`, and nonlinear series to `raft`.
# - **Refinement** (`refine`) is an optional second step that prunes and re-grows the CDNOTS graph. It is **REAP** (regression-based, no training) here; it would be **GRACE** if variance-only parents had been detected, because GRACE's gated model keeps them.
# - No clear nonstationarity was detected, so no time-index **C node** is added.
# - `latent_factor.detected` is `false`: there is no broad factor structure in the residuals. This does not rule out a hidden cause that touches only two or three variables.
#
# The whole job is classified **cheap**.

# %% [markdown]
# ## 3. Discover the causal graph
#
# `discover_df` is the in-memory twin of the `causal-ts discover` command. We feed it the recommended configuration and get back a result object whose `.cg_tig` attribute is a `(d, d, max_lag + 1)` array where `cg_tig[cause, effect, lag]` marks an edge `cause(t - lag) -> effect(t)`.
#
# We pass `return_pvals=True` so each edge carries the p-value that justified it. (This is off by default — on very high-dimensional data the full p-value matrix is a memory cost you opt into.)

# %%
rec = report['recommendation']

result = discover_df(
    df,
    algorithm=rec['algorithm'],
    ci_test=rec['ci_test'],
    max_lag=rec['max_lag'],
    include_C=rec['include_C'],
    c_preset=rec['c_preset'],
    return_pvals=True,
)

edges = edges_from_graph(result.cg_tig, list(df.columns), pvalue_matrix=result.pvalue_matrix)
print(f'discovered {len(edges)} directed edges (graph shape {result.cg_tig.shape})')

edge_table = pd.DataFrame(edges).sort_values(['lag', 'source', 'target'])
edge_table['pvalue'] = edge_table['pvalue'].map(lambda p: f'{p:.1e}')
edge_table.reset_index(drop=True)

# %% [markdown]
# Each row reads as **`source(t - lag) -> target(t)`**, with the p-value from the conditional-independence test that admitted it. For example, a row with `source=X0, target=X1, lag=2` means *X0 two steps ago drives X1 now*.

# %% [markdown]
# ### Optional: refine the graph
#
# `discover_df(algorithm=rec['refine'], ci_test=rec['ci_test'], ..., **rec['refine_params'])` builds the same CDNOTS candidate graph and then refines its lagged edges, here with REAP. REAP's `refine_params` are `{'contemporaneous': True}`, which re-adds lag-0 edges after the lagged refinement (GRACE refines lagged edges only, so with GRACE keep the CDNOTS graph's lag-0 edges). The refined result exposes the same `.cg_tig` array.

# %%
refined = discover_df(
    df,
    algorithm=rec['refine'],
    ci_test=rec['ci_test'],
    max_lag=rec['max_lag'],
    include_C=rec['include_C'],
    c_preset=rec['c_preset'],
    verbose=False,
    **rec['refine_params'],
)

cdnots_set = {(e['source'], e['target'], e['lag']) for e in edges}
refined_set = {(e['source'], e['target'], e['lag']) for e in edges_from_graph(refined.cg_tig, list(df.columns))}
print(f"{rec['refine'].upper()}: {len(refined_set)} edges")
print('added  :', sorted(refined_set - cdnots_set) or 'none')
print('removed:', sorted(cdnots_set - refined_set) or 'none')

# %% [markdown]
# ## 4. Visualize
#
# The result object plots itself as a time-lagged causal graph, using a Graphviz **neato** spring layout by default (install `pygraphviz` for it; it falls back to the `auto` layout otherwise).

# %%
result.plot(var_names=list(df.columns));

# %% [markdown]
# ## 5. Score against the ground truth
#
# Because this dataset is synthetic, we know the true graph and can measure how well discovery did.
#
# One detail: `inspect` suggested a maximum lag slightly larger than the benchmark's true lag, so the estimated graph has an extra (empty) lag slice. Searching a longer lag than the truth is harmless; we simply pad the ground truth with an empty slice so the two arrays line up.

# %%
gt = data['ground_truth']
gt_padded = np.zeros(result.cg_tig.shape, dtype=gt.dtype)
gt_padded[..., : gt.shape[2]] = gt

for label, graph in [('CDNOTS', result.cg_tig), (rec['refine'].upper(), refined.cg_tig)]:
    m = evaluate_graph(graph, gt_padded)
    print(f"{label}")
    print(f"  Precision : {m['Precision']:.2f}   (fraction of found edges that are real)")
    print(f"  Recall    : {m['TPR']:.2f}   (fraction of real edges we found)")
    print(f"  F1        : {m['F1']:.2f}")
    print(f"  SHD       : {int(m['SHD'])}    (structural Hamming distance to truth)")


# %% [markdown]
# CDNOTS has perfect precision (no spurious edges) and recovers 8 of the 11 real edges. The REAP refinement keeps all 8 and adds 4, which recovers the remaining 3 real edges at the cost of one spurious edge (recall 1.00, precision 0.92, SHD 1). Refinement is optional: it trades a little precision for recall here, and the stability check below is a way to judge its extra edges on real data.

# %% [markdown]
# ## 6. Check stability when there is no ground truth
#
# Real data has no answer key. The practical substitute is **stability**: re-run discovery on many contiguous sub-windows and see which edges keep reappearing. `temporal_bootstrap` does this and returns a `persistence` score per edge — the fraction of windows in which it was found. This is the same check behind `causal-ts discover --validate`.
#
# Read it as a *robustness* signal, not a correctness proof: an edge driven by a systematic bias can be perfectly stable. High persistence means *not an artifact of which slice of time you happened to sample*.

# %%
def discovery_fn(sample):
    return discover_df(
        sample,
        algorithm=rec['algorithm'],
        ci_test=rec['ci_test'],
        max_lag=rec['max_lag'],
        include_C=rec['include_C'],
        c_preset=rec['c_preset'],
    ).cg_tig

boot = temporal_bootstrap(df, discovery_fn, n_bootstrap=20, window_frac=0.6, seed=0, show_progress=False)
pers = boot['persistence']
cols = list(df.columns)

stability = pd.DataFrame(
    [
        {
            'source': e['source'],
            'target': e['target'],
            'lag': e['lag'],
            'persistence': round(float(pers[cols.index(e['source']), cols.index(e['target']), e['lag']]), 2),
        }
        for e in edges
    ]
).sort_values('persistence', ascending=False)

print(f"bootstrap windows: {boot['n_success']} of 20 succeeded (window size {boot['window_size']})")
stability.reset_index(drop=True)

# %% [markdown]
# Here every edge persists across all windows — expected for a clean, strongly-linear synthetic signal. On noisy real data you will see a spread: the edges that recur in most sub-windows are the ones to trust first, while a low-persistence edge is a candidate for a closer look or a larger sample.
#
# ## Where to go next
#
# - **Your own data:** swap `df` for any wide, time-ordered DataFrame, or point the CLI at a CSV/Parquet/Feather file.
# - **From structure to effect size:** discovery answers *whether* X drives Y; estimating *how much* (ATE, counterfactuals) is a separate step via `pip install causalts[dowhy]` and `result.estimate_effect(...)`.
# - **Let an agent drive it:** inside Claude Code or Codex, the `causal-ts-discovery` skill runs this entire inspect -> discover -> refine -> interpret loop from a plain-language request.
