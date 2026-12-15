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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/plotting.ipynb)

# %% [markdown]
# # Graph Plotting
#
# Static causal-graph plots: themes, `plot_graph` layouts and position reuse, `plot_time_series_graph`, custom edge colours, target node highlighting, subgraph extraction, and a customization reference.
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
# ## 1. Setup: Generate Data & Run Discovery
#
# We use `ex1_nl` (5-variable nonlinear) and `ex3` (11-variable cascade) from the built-in datasets, then run CDNOTS to get a discovered graph with p-values.

# %%
data1 = ex1_nl(T=500, seed=42)
df1, gt1, names1 = data1["df"], data1["ground_truth"], list(data1["df"].columns)
print(f"ex1_nl: {data1['name']}, d={len(names1)}, T={len(df1)}, max_lag={data1['max_lag']}")

data3 = ex3(T=500, seed=42)
df3, gt3, names3 = data3["df"], data3["ground_truth"], list(data3["df"].columns)
print(f"ex3: {data3['name']}, d={len(names3)}, T={len(df3)}, max_lag={data3['max_lag']}")

# %%
from causalts import run_cdnots_plus
from causalts.ci_tests import RCoT

# ex1_nl has nonlinear dependencies (x^2 terms) — use RCoT which
# handles nonlinearity well and is fast (Random Fourier Features).
# seed fixes the random features, so the discovered graph is reproducible.
ci_test = RCoT(df1.values, num_f=100, num_f2=10, seed=42)
result = run_cdnots_plus(
    df1, ci_test, num_lags=data1["max_lag"],
    alpha=0.05, include_C=False, verbose=0,
    return_pvals=True,
)
discovered = result.cg_tig
print(f"Discovered graph shape: {discovered.shape}")
print(f"P-value matrix shape: {result.pvalue_matrix.shape}")

# %% [markdown]
# ## Themes: light and dark
#
# Every plot has a light theme (the default) and a dark theme. `tp.set_theme("dark")` switches for the rest of the session; `tp.plot_theme("dark")` themes one `with` block and restores the previous theme afterwards. Colours you pass explicitly always win. Both also take overrides (`colors={...}`, `rc={...}`) or a custom theme from `tp.get_theme("dark").derive(...)`. Create the figure inside the block, as below. A custom theme is one line, e.g. `tp.plot_theme("dark", colors={"tp": "#1B9E77", "fn": "#D81B60"})`.

# %%
for name in ("light", "dark"):
    with tp.plot_theme(name):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        tp.plot_graph(
            gt1, var_names=names1, fig_ax=(fig, axes[0]),
            show_colorbar=False, title=f"plot_graph ({name})",
        )
        tp.compare_graphs(
            gt1, discovered, var_names=names1, fig_ax=(fig, axes[1]),
            title=f"compare_graphs ({name})", legend_fontsize=7,
        )
        tp.corrplot(df1, method="circle", add_coef=True, fig_ax=(fig, axes[2]),
                    colorbar=False, title=f"corrplot ({name})")
        plt.show()

# %% [markdown]
# ## 2. Basic `plot_graph`
#
# The core network visualization. Variables are nodes; straight edges are contemporaneous, curved edges are lagged.

# %%
tp.plot_graph(gt1, var_names=names1, figsize=(4, 4), title="Ground Truth");

# %%
# Built-in layout algorithms (no Graphviz needed). 'auto' is edge-aware:
# it moves nodes to cut edge crossings and keep edges clear of other nodes.
layouts = ["circular", "spring", "kamada_kawai", "shell", "spectral", "auto"]
fig, axes = plt.subplots(2, 3, figsize=(10, 7))
for ax, layout in zip(axes.flat, layouts):
    tp.plot_graph(
        gt1, var_names=names1, fig_ax=(fig, ax),
        node_layout=layout, node_size=0.2,
        arrow_linewidth=3, show_colorbar=False,
    )
    ax.set_title(layout)
plt.tight_layout()
plt.show()

# %%
# Graphviz layouts (requires: pip install pygraphviz; brew install graphviz)
# These produce higher-quality layouts but need system-level graphviz.
# Falls back to 'circular' if pygraphviz is not installed.
import shutil

graphviz_layouts = ["neato", "fdp", "sfdp"]

if shutil.which("neato"):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, layout in zip(axes, graphviz_layouts):
        tp.plot_graph(
            gt1, var_names=names1, fig_ax=(fig, ax),
            node_layout=layout, node_size=0.2,
            arrow_linewidth=3, show_colorbar=False,
        )
        ax.set_title(layout)
    plt.tight_layout()
    plt.show()
else:
    print("Graphviz not found — skipping neato/fdp/sfdp layouts.")
    print("Install with: brew install graphviz && pip install pygraphviz")

# %% [markdown]
# ### Edge-aware layout: `node_layout="auto"`
#
# Stress layouts such as `neato` place nodes by graph distance and never look at the edges as drawn, so an edge can run through a node it does not touch. `"auto"` starts from neato (when Graphviz is installed), Kamada-Kawai and a few spring layouts, then moves nodes to cut crossings and keep every curved edge clear of other nodes. It works without Graphviz, and `compare_graphs` accepts it too. It is slower than a single layout: well under a second for small graphs, about a second at 40 variables.

# %%
from causalts.synthetic_data.synthetic_datasets import SCPGraphGenerator

# A denser 10-variable graph, where neato draws edges through other nodes
gt_dense = SCPGraphGenerator(n_vars=10, max_lag=2, density="dense").sample(
    seed=7, T=200
)["ground_truth"]

# Compare against neato when Graphviz is installed, else Kamada-Kawai
baseline = "neato" if shutil.which("neato") else "kamada_kawai"

fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
for ax, layout in zip(axes, [baseline, "auto"]):
    tp.plot_graph(
        gt_dense, fig_ax=(fig, ax), node_layout=layout,
        node_size=0.13, arrow_linewidth=2.5, show_colorbar=False,
    )
    ax.set_title(f'node_layout="{layout}"')
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Position reuse with `return_pos`
#
# Compute positions once and reuse across plots for consistent layout.

# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
_, _, pos = tp.plot_graph(
    gt1, var_names=names1, node_layout="neato", fig_ax=(fig, axes[0]),
    show_colorbar=False, return_pos=True, title="Ground truth (neato)"
)

tp.plot_graph(
    discovered, var_names=names1, fig_ax=(fig, axes[1]),
    node_pos=pos, show_colorbar=False, title="Discovered (reused positions)"
);


# %% [markdown]
# ### Convenience method: `result.plot()`
#
# The `CdnotsResult` object has a bound `.plot()` method that wraps `plot_graph` and auto-handles C node labels.

# %%
result.plot(
    var_names=names1, node_layout="neato",
    node_size=0.2, show_colorbar=False,
    arrow_linewidth=3, link_label_fontsize=8,
    title="result.plot() convenience method",
);

# %% [markdown]
# ## 3. `plot_time_series_graph`
#
# Time-unrolled DAG: variables on rows, time on columns. Lagged edges are drawn as curved arrows across time steps.

# %%
tp.plot_time_series_graph(
    gt1, var_names=names1,
    arrow_linewidth=3, node_size=0.06, figsize=(10, 4),
    title="Time-series graph",
    edge_color='steelblue', node_label_size=8,
    order=[1,2,0,4,3] # custom node order (optional)
)
plt.show()

# %%
# order='auto' (the default) sorts the rows with the barycenter heuristic to
# cut edge crossings. Shuffle the 11 variables of ex3 to see it at work;
# pass order=list(range(N)) to keep the given order.
from causalts.plotting._core import _barycenter_order

perm = np.random.default_rng(2).permutation(len(names3))
gt_shuf = gt3[np.ix_(perm, perm, range(gt3.shape[2]))]
names_shuf = [names3[k] for k in perm]


def crossings(g, order):
    # pairs of same-lag edges whose rows cross
    row = {v: r for r, v in enumerate(order)}
    e = [(row[i], row[j], t) for i, j, t in zip(*np.nonzero(g)) if t > 0 and i != j]
    return sum(t1 == t2 and (i1 - i2) * (j1 - j2) < 0
               for k, (i1, j1, t1) in enumerate(e) for i2, j2, t2 in e[k + 1:])


given, auto = list(range(len(names3))), _barycenter_order(gt_shuf)
print("auto order:", [names_shuf[k] for k in auto])
print(f"crossings: {crossings(gt_shuf, given)} given -> {crossings(gt_shuf, auto)} auto")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, order, title in [(axes[0], given, "Given (shuffled) order"),
                         (axes[1], "auto", "order='auto' (barycenter)")]:
    tp.plot_time_series_graph(gt_shuf, var_names=names_shuf, order=order,
                              arrow_linewidth=2, node_size=0.05, fig_ax=(fig, ax))
    ax.set_title(title)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Custom Edge Color
#
# Use `edge_color` to change the default edge color (black). It applies when `val_matrix` is not provided.

# %%
fig, axes = plt.subplots(1, 3, figsize=(10, 4))

colors = ["black", "orange", "#8B0000"]
labels = ["Default (black)", "orange", "Dark red (#8B0000)"]

for ax, color, label in zip(axes, colors, labels):
    tp.plot_graph(
        gt1, var_names=names1, fig_ax=(fig, ax),
        edge_color=color, show_colorbar=False,
    )
    ax.set_title(label)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Target Node Highlighting
#
# Highlight one or more variables to distinguish **incoming** (causes) and **outgoing** (effects) edges. Useful for understanding causal neighborhoods in large graphs.
#
# Parameters:
# - `target_node` — variable name, index, **or list** of names/indices for multi-target
# - `target_in_color` — edges INTO target(s) (default: blue `#2196F3`). Pass a list for per-target colors.
# - `target_out_color` — edges OUT OF target(s) (default: orange `#FF9800`). Pass a list for per-target colors.
# - `target_node_color` — fill color for target node(s) (default: green `#4CAF50`). Pass a list for per-target colors.
# - `target_between_color` — edges connecting two target nodes (default: purple `#9C27B0`)
# - `edge_color` — non-target edges (default: black)

# %%
tp.plot_graph(
    gt1, var_names=names1,
    target_node=names1[3],
    target_in_color="#2196F3",
    target_out_color="#FF9800",
    target_node_color="#4CAF50",
    edge_color="#AAAAAA",
    figsize=(4, 4),
    title=f"Target: {names1[3]} — Blue=causes, Orange=effects",
);


# %%
# Compare different target nodes
fig, axes = plt.subplots(1, 3, figsize=(10, 4))
for ax, target in zip(axes, names1[:3]):
    tp.plot_graph(
        gt1, var_names=names1, fig_ax=(fig, ax),
        target_node=target, edge_color="#CCCCCC",
    )
    ax.set_title(f"Target: {target}")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Multi-target highlighting
#
# Pass a list to `target_node` to highlight multiple variables simultaneously. Edges between targets use `target_between_color`.

# %%
fig, ax = tp.plot_graph(
    gt1, var_names=names1,
    target_node=names1[:2], edge_color="#CCCCCC",
    figsize=(4, 4),
)
ax.set_title(f"Targets: {names1[0]}, {names1[1]}")
plt.show()

# %% [markdown]
# ### Target highlighting with `val_matrix`
#
# When `target_node` is set, target highlighting takes precedence over the `val_matrix` colormap.

# %%
# Target highlighting overrides val_matrix colormap
rng = np.random.default_rng(0)
val = rng.standard_normal(gt1.shape) * gt1

fig, axes = plt.subplots(1, 2, figsize=(8, 4))

tp.plot_graph(gt1, val_matrix=val, var_names=names1, fig_ax=(fig, axes[0]))
axes[0].set_title("With val_matrix (colormap)")

tp.plot_graph(
    gt1, val_matrix=val, var_names=names1,
    fig_ax=(fig, axes[1]),
    target_node=names1[2], edge_color="#999999",
)
axes[1].set_title(f"target_node={names1[2]} overrides colormap")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Subgraph Extraction
#
# `extract_subgraph()` extracts the causal neighborhood around a target variable at configurable depth:
# - `depth=1` — direct parents and children
# - `depth=2` — parents/children of parents/children
# - `direction="parents"` / `"children"` — restrict to ancestors or descendants

# %%
# Full 11-variable cascade network
tp.plot_graph(gt3, var_names=names3, figsize=(6, 6), node_layout="auto", show_colorbar=False)
plt.title(f"ex3: Full {len(names3)}-variable graph")
plt.show()

# %%
# We pick a variable with both parents and children for best demonstration
target_var = "Mek"

sub1, idx1, sub_names1 = extract_subgraph(gt3, target=target_var, depth=1, var_names=names3)
sub2, idx2, sub_names2 = extract_subgraph(gt3, target=target_var, depth=2, var_names=names3)
print(f"Target: {target_var}")
print(f"Depth-1: {sub_names1} ({len(sub_names1)} vars)")
print(f"Depth-2: {sub_names2} ({len(sub_names2)} vars)")

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
tp.plot_graph(
    sub1, var_names=sub_names1, fig_ax=(fig, axes[0]),
    target_node=target_var, edge_color="#AAAAAA",
)
axes[0].set_title(f"Depth 1 ({len(sub_names1)} vars)")
tp.plot_graph(
    sub2, var_names=sub_names2, fig_ax=(fig, axes[1]),
    target_node=target_var, edge_color="#AAAAAA",
)
axes[1].set_title(f"Depth 2 ({len(sub_names2)} vars)")
plt.tight_layout()
plt.show()

# %%
# Direction filtering: ancestors vs descendants
sub_p, _, names_p = extract_subgraph(
    gt3, target=target_var, depth=2, var_names=names3, direction="parents",
)
sub_c, _, names_c = extract_subgraph(
    gt3, target=target_var, depth=2, var_names=names3, direction="children",
)

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
tp.plot_graph(
    sub_p, var_names=names_p, fig_ax=(fig, axes[0]),
    target_node=target_var, edge_color="#AAAAAA",
)
axes[0].set_title(f"Ancestors (depth=2): {names_p}")
tp.plot_graph(
    sub_c, var_names=names_c, fig_ax=(fig, axes[1]),
    target_node=target_var, edge_color="#AAAAAA",
)
axes[1].set_title(f"Descendants (depth=2): {names_c}")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Customization Reference
#
# Fine-tune the visual appearance.

# %%
# special_nodes for manual node coloring
tp.plot_graph(
    gt1, var_names=names1,
    special_nodes={
        (names1[0], 0): "#E91E63",
        (names1[3], 0): "#9C27B0",
    },
    edge_color="#22EA2C",
    node_size=0.25,
    arrow_linewidth=4,
    curved_radius=0.3,
    show_colorbar=False,
    figsize=(4, 4),
)
plt.title("special_nodes + edge_color + custom size/curvature")
plt.show()

# %%
# Saving figures
fig, ax = tp.plot_graph(
    gt1, var_names=names1,
    edge_color="steelblue",
    target_node=names1[2],
    figsize=(4, 4),
)
# fig.savefig("my_graph.png", dpi=300, bbox_inches="tight")
# fig.savefig("my_graph.pdf", bbox_inches="tight")
print("Uncomment savefig lines above to export")
plt.show()
