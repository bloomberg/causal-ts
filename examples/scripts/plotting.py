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
# # Visualization Guide
#
# Comprehensive guide to causal-ts visualization: graph plots, time-series graphs, comparison plots, p-value diagnostics, lag metrics, lag-dependence plots, custom edge colors, target node highlighting, subgraph extraction, and CEDAR-specific plots.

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
from causalts.ci_tests import RCOTGPU

# ex1_nl has nonlinear dependencies (x^2 terms) — use RCOTGPU which
# handles nonlinearity well and is fast (Random Fourier Features).
# seed fixes the random features, so the discovered graph is reproducible.
ci_test = RCOTGPU(df1.values, num_f=100, num_f2=10, seed=42)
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
# Every plot has a light theme (the default) and a dark theme. `tp.set_theme("dark")` switches for the rest of the session; `tp.plot_theme("dark")` themes one `with` block and restores the previous theme afterwards. Colours you pass explicitly always win. Both also take overrides (`colors={...}`, `rc={...}`) or a custom theme from `tp.get_theme("dark").derive(...)`. Create the figure inside the block, as below.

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

# A custom theme is one line: override any colour (or managed rcParam)
with tp.plot_theme("dark", colors={"tp": "#1B9E77", "fn": "#D81B60"}):
    tp.compare_graphs(gt1, discovered, var_names=names1, figsize=(4.5, 4),
                      title="dark, custom TP/FN colours", legend_fontsize=7)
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
# ## 7. `compare_graphs` — TP / FP / FN Overlay
#
# Overlays discovered vs ground truth with color-coded edges: TP (green), FP (orange), FN (red dashed).

# %%
tp.compare_graphs(
    gt1, discovered, var_names=names1,
    figsize=(5, 5), show_legend=True, legend_loc="best",
    arrow_linewidth=4, link_label_fontsize=10,
)
plt.show()

# %%
# Custom comparison colors
tp.compare_graphs(
    gt1, discovered, var_names=names1,
    figsize=(5, 5),
    tp_color="#1B5E20", fp_color="#E65100", fn_color="#B71C1C",
    fn_style="dotted",
    show_legend=True, legend_loc="best",
)
plt.title("Custom comparison colors")
plt.show()

# %% [markdown]
# ### Self-links: `show_self_loops=True`
#
# Lagged self-links (`X(t-tau) -> X(t)`, autoregressive terms) are hidden by default. `show_self_loops=True` draws them as loops in the free side of each node, coloured TP / FP / FN like the other edges, so a missed autoregressive lag shows up as a dashed red loop. `plot_graph` accepts the same flag. `legend_loc="below"` puts the legend under the graph so it never covers an edge.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
tp.compare_graphs(
    gt1, discovered, var_names=names1, fig_ax=(fig, axes[0]),
    show_self_loops=True, legend_loc="below", title="compare_graphs",
)
tp.plot_graph(
    gt1, var_names=names1, fig_ax=(fig, axes[1]), show_colorbar=False,
    show_self_loops=True,
)
axes[1].set_title("plot_graph")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Readable labels, label modes, highlighting and latent nodes
#
# The next cells use a small synthetic 8-variable graph with crowded, multi-lag edges, and a hidden-confounder example. `plot_graph` draws lag labels as bold black text on a white halo above the edges, the same style as `compare_graphs` (`link_label_style="outline"` gives the old white-on-black look). By default it sizes the nodes to fit the longest name; `node_size=0.2` gives the old fixed size.

# %%
names8 = ["Temp", "Demand", "Price", "Supply", "Inventory", "Rate", "FX", "C"]
gt8 = np.zeros((8, 8, 4), dtype=int)
for i, j, t in [(0, 1, 1), (0, 1, 2), (1, 2, 1), (2, 3, 1), (3, 4, 2), (4, 2, 1),
                (5, 6, 1), (6, 2, 3), (7, 0, 1), (7, 5, 1), (1, 4, 0), (5, 2, 2),
                (2, 6, 1), (3, 1, 3)]:
    gt8[i, j, t] = 1
disc8 = gt8.copy()
disc8[0, 1, 2], disc8[0, 1, 3] = 0, 1   # Temp -> Demand: lag 2 missed, lag 3 spurious
disc8[6, 2, 3], disc8[6, 2, 1] = 0, 1   # FX -> Price: wrong lag
disc8[3, 4, 2], disc8[3, 4, 1] = 0, 1   # Supply -> Inventory: wrong lag
disc8[4, 5, 1] = disc8[7, 6, 2] = 1      # spurious edges

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
_, _, pos8 = tp.plot_graph(gt8, var_names=names8, node_layout="auto", fig_ax=(fig, axes[0]), return_pos=True)
axes[0].set_title("default: halo labels, nodes fit the names")
tp.plot_graph(gt8, var_names=names8, node_pos=pos8, fig_ax=(fig, axes[1]),
              link_label_style="outline", node_size=0.2)
axes[1].set_title('link_label_style="outline", node_size=0.2')
plt.show()


# %% [markdown]
# `compare_graphs` label options: `link_labels="errors"` labels only FP/FN edges, `link_labels="none"` hides labels, and a callable formats each label from a dict with the edge's default `label` and its lags (`tp_lags`, `fp_lags`, `fn_lags`, `true_lags`, ...). `split_mixed_labels=True` draws `1✓,3✗` as two labels, and `avoid_label_overlap=True` moves labels that would overlap another label or a node, first along their edge, then sideways. Labels from a callable are drawn at normal weight. The third panel's `hide_lag0` keeps the default labels but drops lag 0, so contemporaneous edges show no lag.

# %%
def hide_lag0(e):  # the default label without its lag-0 part
    parts = [p for p in e["label"].split(",") if p.rstrip("✓✗") != "0"]
    return ",".join(parts) or None  # None: a lag-0-only edge gets no label

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
tp.compare_graphs(gt8, disc8, var_names=names8, node_pos=pos8, fig_ax=(fig, axes[0]),
                  split_mixed_labels=True, avoid_label_overlap=True, show_legend=False,
                  title="split_mixed_labels + avoid_label_overlap")
tp.compare_graphs(gt8, disc8, var_names=names8, node_pos=pos8, fig_ax=(fig, axes[1]),
                  link_labels="errors", avoid_label_overlap=True, show_legend=False,
                  title='link_labels="errors"')
tp.compare_graphs(gt8, disc8, var_names=names8, node_pos=pos8, fig_ax=(fig, axes[2]),
                  link_labels=hide_lag0, avoid_label_overlap=True, show_legend=False,
                  title="link_labels=hide_lag0 (no lag 0)")
plt.show()

# %% [markdown]
# `legend_entries="present"` lists only the categories drawn in a panel; with `return_legend_handles=True` side-by-side panels can share one figure legend. `node_color` also takes a dict (or a list) for per-node colours, here to mark the time node C.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 5.5))
handles = []
for ax, graph, title in zip(axes, (gt8, disc8), ("truth vs truth", "truth vs discovered")):
    *_, h = tp.compare_graphs(gt8, graph, var_names=names8, node_pos=pos8, fig_ax=(fig, ax),
                              show_legend=False, legend_entries="present",
                              return_legend_handles=True, node_color={"C": "gold"}, title=title)
    handles += h
fig.legend(handles=list({h.get_label(): h for h in handles}.values()), loc="lower center", ncol=3)
plt.show()

# %% [markdown]
# Highlight and fade: `highlight_nodes`, `highlight_edges` (`(i, j)` or `(i, j, lag)`) and `highlight_incident=True` keep the chosen elements in full and fade the rest (`fade_alpha`, optional `fade_color`). In `plot_graph`, `target_node` with `highlight_incident=True` fades everything not linked to the target and keeps the target colours.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
tp.plot_graph(gt8, var_names=names8, node_pos=pos8, fig_ax=(fig, axes[0]),
              target_node="Price", highlight_incident=True)
axes[0].set_title('target_node="Price", highlight_incident=True')
tp.plot_graph(gt8, var_names=names8, node_pos=pos8, fig_ax=(fig, axes[1]),
              highlight_edges=[("C", "Temp"), ("Temp", "Demand", 2), ("Demand", "Price")],
              fade_color="lightgrey", fade_alpha=1.0)
axes[1].set_title("highlight_edges, fade_color")
tp.compare_graphs(gt8, disc8, var_names=names8, node_pos=pos8, fig_ax=(fig, axes[2]),
                  highlight_nodes=["FX"], highlight_incident=True, show_legend=False,
                  title='compare_graphs: highlight_nodes=["FX"]')
plt.show()

# %% [markdown]
# Latent nodes: a hidden variable is an extra row and column of the graph, named in `var_names` and listed in `latent_nodes`. It is drawn with a dashed outline and its links as dashed lines; `compare_graphs` does not score those links, and accepts a discovered graph without the latent rows when they come last. Here a hidden factor H drives X and Y, and discovery reports a spurious X → Y instead.

# %%
truth_h = np.zeros((3, 3, 2), dtype=int)
truth_h[2, 0, 1] = truth_h[2, 1, 1] = 1      # H(t-1) -> X(t), H(t-1) -> Y(t)
found_h = np.zeros((2, 2, 2), dtype=int)
found_h[0, 1, 1] = 1                         # X(t-1) -> Y(t), no H
pos_h = {"x": [-1, 1, 0], "y": [-0.5, -0.5, 0.7]}

fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
tp.plot_graph(truth_h, var_names=["X", "Y", "H"], node_pos=pos_h,
              latent_nodes=["H"], fig_ax=(fig, axes[0]))
axes[0].set_title("plot_graph(latent_nodes=['H'])")
tp.compare_graphs(truth_h, found_h, var_names=["X", "Y", "H"], node_pos=pos_h,
                  latent_nodes=["H"], legend_entries="present", legend_loc="below",
                  fig_ax=(fig, axes[1]), title="compare_graphs(latent_nodes=['H'])")
plt.show()

# %% [markdown]
# ## 8. `plot_metrics_summary` — Evaluation Bar Chart
#
# Horizontal bar chart of Precision, Recall, F1, and SHD. Supports `level='lag'` (default) and `level='pair'`.

# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
tp.plot_metrics_summary(
    gt1, discovered, title="Per-Lag", fig_ax=(fig, axes[0]),
)
tp.plot_metrics_summary(
    gt1, discovered, level="pair", title="Pair-Level", fig_ax=(fig, axes[1]),
)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. `plot_lag_metrics` — Per-Lag Metrics
#
# Precision / recall / F1 broken down by lag. `style=` picks how each cell shows its value: `'heatmap'` (the default), or `corrplot`-style cells. With `'circle'` and `'square'`, the glyph's *area* is proportional to the value on the same fixed [0, 1] colour scale, so a value of 1 fills 90% of the cell and 0 draws nothing. With `'number'`, the font size grows with the value and stays inside the cell. `annotate_numbers=True` writes the value on each circle or square, and `scale_numbers=False` switches back to fixed font sizes.

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.2))
for ax, style in zip(axes, ["heatmap", "circle", "square", "number"]):
    tp.plot_lag_metrics(
        gt1, discovered, fig_ax=(fig, ax), style=style,
        annotate_numbers=style in ("circle", "square"),
        title=f"style={style!r}",
    )
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 10. `plot_pvalue_distribution` — P-Value Diagnostics
#
# Histogram of p-values split by edge type. Two modes:
# - **All tested pairs**: true edges (green) vs non-edges (grey)
# - **Discovered edges only**: TP (green) vs FP (grey) — pass `graph_discovered`

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# log_scale=True spreads out the near-zero p-values so the separation
# between true edges and non-edges is visible
tp.plot_pvalue_distribution(
    result.pvalue_matrix, gt1, alpha_line=0.05,
    log_scale=True,
    title="All tested pairs (log scale)", fig_ax=(fig, axes[0]),
)

tp.plot_pvalue_distribution(
    result.pvalue_matrix, gt1, graph_discovered=discovered,
    alpha_line=0.05, log_scale=True,
    title="Discovered edges — TP vs FP (log scale)",
    fig_ax=(fig, axes[1]),
)
plt.tight_layout()
plt.show()

# %%
# Convenience method on the result object (also supports log_scale)
result.plot_pvalues(gt1, alpha_line=0.05, log_scale=True, title="result.plot_pvalues()")
plt.show()

# %% [markdown]
# ## 11. Combining Features: Discovery + Extract + Highlight + Compare
#
# Full pipeline: extract subgraph around a variable of interest, then compare discovered vs ground truth with target highlighting.

# %%
focus_var = names1[1]
sub_disc, idx_disc, names_disc = extract_subgraph(
    discovered, target=focus_var, depth=1, var_names=names1,
)
sub_gt = gt1[np.ix_(idx_disc, idx_disc, range(gt1.shape[2]))]

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

tp.plot_graph(
    sub_gt, var_names=names_disc, fig_ax=(fig, axes[0]),
    target_node=focus_var, edge_color="#CCCCCC",
)
axes[0].set_title(f"Ground truth around {focus_var}")

tp.plot_graph(
    sub_disc, var_names=names_disc, fig_ax=(fig, axes[1]),
    target_node=focus_var, edge_color="#CCCCCC",
)
axes[1].set_title(f"Discovered around {focus_var}")

tp.compare_graphs(
    sub_gt, sub_disc, var_names=names_disc,
    fig_ax=(fig, axes[2]), show_legend=True,
    legend_loc="best",
    arrow_linewidth=3,
)
axes[2].set_title(f"Comparison around {focus_var}")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 12. CEDAR Plots
#
# `CedarResult` (returned by `run_cedar`) has built-in visualization methods:
# - `.plot()` — causal graph (wraps `plot_graph`)
# - `.plot_lag_importance()` — heatmap of lag-wise dcor/pearson scores per variable pair (for raw data without running Cedar, see `plot_lag_dependence` in section 14)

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
# ## 13. Customization Reference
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

# %% [markdown]
# ## 14. `plot_lag_dependence` — Lag Functions from Raw Data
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
# ## 15. Lead-lag plots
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

# %% [markdown]
# ## `corrplot` — Correlation & Association Matrix
#
# Matrix visualization inspired by R's `corrplot` package. Supports 7 glyph methods, arbitrary pairwise metrics (Pearson, Spearman, dcor, custom callables), significance overlays, confidence intervals, hierarchical ordering, and upper/lower triangle splits.
#
# Two public functions:
# - **`corrplot(data, ...)`** — the main visualization, returns `(fig, ax, matrix)`
# - **`compute_association_matrix(data, metric)`** — computes pairwise associations separately
#

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from causalts.plotting import corrplot, compute_association_matrix

# Self-contained example data: a few correlated variables
rng = np.random.default_rng(0)
n = 300
z = rng.standard_normal(n)
df1 = pd.DataFrame({
    "A": z + 0.2 * rng.standard_normal(n),
    "B": 0.85 * z + 0.5 * rng.standard_normal(n),
    "C": -0.6 * z + 0.7 * rng.standard_normal(n),
    "D": rng.standard_normal(n),
    "E": rng.standard_normal(n),
})
df1["F"] = 0.7 * df1["D"] + 0.5 * rng.standard_normal(n)
corr = df1.corr()
corr.round(2)


# %% [markdown]
# ### All 7 Glyph Methods

# %%
methods = ['circle', 'square', 'ellipse', 'number', 'color', 'shade', 'pie']
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, method in zip(axes.flat, methods):
    corrplot(df1, metric='pearson', method=method, fig_ax=(fig, ax), colorbar=False, tl_cex=0.8)
    ax.set_title(method)
axes.flat[-1].set_visible(False)  # hide unused subplot
fig.suptitle('All 7 Glyph Methods', fontsize=14, y=1.02)
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Coefficient numbers: automatic size and colour
#
# Coefficient numbers (`method='number'` and the `add_coef` overlay) follow `pairs_panel`'s look by default:
#
# - the font size scales with |r|, so strong correlations stand out and weak ones shrink;
# - numbers on white are coloured by sign (blue positive, vermilion negative) in regular weight;
# - with `add_coef=True`, numbers centred on a glyph are black (white on a dark one); on circles, squares or pies, a number that would not fit inside a small glyph goes just below it, in its sign colour;
# - the `diag='hist'` histograms get black bar outlines.
#
# The default figure size for plots that show numbers is also about an inch per cell, like `pairs_panel`.

# %%
from causalts.plotting import pairs_panel

# Six variables with strong, weak, positive and negative correlations
rng = np.random.default_rng(1)
n = 300
z = rng.standard_normal((n, 2))
df_num = pd.DataFrame({
    "X1": z[:, 0] + 0.3 * rng.standard_normal(n),
    "X2": 0.8 * z[:, 0] + 0.6 * rng.standard_normal(n),
    "X3": -0.7 * z[:, 0] + 0.8 * rng.standard_normal(n),
    "X4": z[:, 1] + 0.5 * rng.standard_normal(n),
    "X5": -0.4 * z[:, 1] + rng.standard_normal(n),
    "X6": 0.15 * z[:, 0] + rng.standard_normal(n),
})

fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
corrplot(df_num, method='number', fig_ax=(fig, axes[0]), colorbar=False,
         title="method='number'")
corrplot(df_num, method='circle', add_coef=True, fig_ax=(fig, axes[1]),
         colorbar=False, title="method='circle', add_coef=True")
plt.tight_layout()
plt.show()

# pairs_panel on the same data, for comparison
fig, axes, _ = pairs_panel(df_num, figsize=(7, 7))
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
# Old look: fixed 10 pt / 8 pt bold numbers, black overlays, no histogram outlines
corrplot(df_num, method='number', scale_numbers=False, fig_ax=(fig, axes[0]),
         colorbar=False, title='scale_numbers=False')
corrplot(df_num, method='circle', add_coef=True, scale_numbers=False,
         fig_ax=(fig, axes[1]), colorbar=False,
         title='add_coef=True, scale_numbers=False')
# Keep the scaled sizes but fix the overlay colour
corrplot(df_num, method='circle', add_coef=True, add_coef_col='black',
         fig_ax=(fig, axes[2]), colorbar=False,
         title="add_coef=True, add_coef_col='black'")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Upper / Lower Triangle Split
#
# Different glyph methods per triangle — the signature feature of R's corrplot.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
corrplot(df1, metric='pearson', upper='ellipse', lower='number', fig_ax=(fig, axes[0]),
         tl_cex=0.8, title='ellipse / number')
corrplot(df1, metric='pearson', upper='circle', lower='shade', fig_ax=(fig, axes[1]),
         tl_cex=0.8, title='circle / shade')
corrplot(df1, metric='pearson', upper='pie', lower='color', fig_ax=(fig, axes[2]),
         tl_cex=0.8, title='pie / color')
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Triangle Type & Hierarchical Ordering

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
corrplot(df1, metric='pearson', type='full', fig_ax=(fig, axes[0]), tl_cex=0.8, title='type=full')
corrplot(df1, metric='pearson', type='upper', fig_ax=(fig, axes[1]), tl_cex=0.8, title='type=upper')
corrplot(df1, metric='pearson', type='lower', fig_ax=(fig, axes[2]), tl_cex=0.8, title='type=lower')
plt.tight_layout()
plt.show()


# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, ord_method in zip(axes, ['original', 'hclust', 'AOE', 'FPC']):
    kw = {'addrect': 2, 'rect_col': 'red'} if ord_method == 'hclust' else {}
    corrplot(corr, order=ord_method, method='ellipse',
             fig_ax=(fig, ax), colorbar=False, tl_cex=0.8, **kw)
    ax.set_title(f'order={ord_method}')
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Significance Overlays
#
# Mark insignificant cells given a p-value matrix.

# %%
from scipy import stats

n_vars = len(df1.columns)
pval_matrix = np.zeros((n_vars, n_vars))
for i in range(n_vars):
    for j in range(n_vars):
        if i != j:
            _, p = stats.pearsonr(df1.iloc[:, i], df1.iloc[:, j])
            pval_matrix[i, j] = p

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
corrplot(df1, metric='pearson', pvalues=pval_matrix,
         insig='pch', pch='X', pch_cex=2,
         fig_ax=(fig, axes[0]), tl_cex=0.8, title="insig='pch' (X marks)")
corrplot(df1, metric='pearson', pvalues=pval_matrix,
         insig='blank', method='number', tl_pos='lb', tl_srt=0,
         fig_ax=(fig, axes[1]), tl_cex=0.8, title="insig='blank', number")
corrplot(df1, metric='pearson', pvalues=pval_matrix,
         insig='p-value', method='color', number_fmt='.2f',
         fig_ax=(fig, axes[2]), tl_cex=0.8, title="insig='p-value'")
corrplot(df1, metric='pearson', pvalues=pval_matrix,
         insig='label_sig', sig_level=[0.001, 0.01, 0.05],
         method='color', pch_cex=2.5,
         fig_ax=(fig, axes[3]), tl_cex=0.8, title="multi-level stars")
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Coefficients & Diagonal Options

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
corrplot(corr, method='color', add_coef=True, add_coef_col='white',
         number_cex=0.9, fig_ax=(fig, axes[0]), tl_cex=0.8, title='add_coef on color')
corrplot(corr, diag='names', fig_ax=(fig, axes[1]), tl_cex=0.8, title="diag='names'")
corrplot(corr, diag='values', fig_ax=(fig, axes[2]), tl_cex=0.8, title="diag='values'")
corrplot(df1, metric='pearson', diag='hist', fig_ax=(fig, axes[3]), tl_cex=0.8, title="diag='hist'")
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Different Association Metrics

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
corrplot(df1, metric='spearman', fig_ax=(fig, axes[0]), tl_cex=0.8, title='Spearman')
corrplot(df1, metric='dcor', fig_ax=(fig, axes[1]), tl_cex=0.8, title='dcor (sequential)')
corrplot(df1, metric=lambda x, y: np.abs(np.corrcoef(x, y)[0, 1]),
         is_corr=False, fig_ax=(fig, axes[2]), tl_cex=0.8, title='|Pearson| (custom)')
plt.tight_layout()
plt.show()


# %% [markdown]
# ### `compute_association_matrix` — Reusable Metric Computation
#
# Pre-compute once, plot many times with different visual settings.

# %%
dcor_mat = compute_association_matrix(df1, metric='dcor')
print(f'dcor matrix shape: {dcor_mat.shape}')
print(dcor_mat.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
corrplot(dcor_mat, is_corr=False, method='circle',
         fig_ax=(fig, axes[0]), tl_cex=0.8, title='dcor — circles')
corrplot(dcor_mat, is_corr=False, method='number',
         fig_ax=(fig, axes[1]), tl_cex=0.8, title='dcor — numbers')
plt.tight_layout()
plt.show()


# %% [markdown]
# ## `corr_table` — APA-Style Correlation Table
#
# Inspired by R's `apaTables::apa.cor.table`. Returns a `CorrTableResult` that
# prints nicely in a notebook (`_repr_html_`) or a terminal (`__repr__`):
# lower-triangle r values with significance stars, Mean/SD columns, and a
# footnote — each toggleable (`full_matrix=`, `show_n=`, `sig_stars=`, `show_ci=`).

# %%
from causalts.plotting import corr_table

corr_table(df1)

# %% [markdown]
# ## `pairs_panel` — Scatterplot Matrix
#
# Inspired by R's `psych::pairs.panels`. Diagonal shows a histogram (with a
# Gaussian KDE overlay) per variable, the lower triangle shows scatterplots
# with a linear fit line, and the upper triangle shows the pairwise
# correlation as text, sized/colored by `|r|` (colorblind-safe palette).

# %%
from causalts.plotting import pairs_panel

fig, axes, matrix = pairs_panel(df1)
plt.show()
