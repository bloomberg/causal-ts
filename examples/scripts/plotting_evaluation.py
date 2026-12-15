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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/plotting_evaluation.ipynb)

# %% [markdown]
# # Evaluation & Diagnostic Plots
#
# Plots that score a discovered graph against a ground truth: `compare_graphs` (TP / FP / FN overlay, self-links, labels, highlighting, latent nodes), `plot_metrics_summary`, `plot_lag_metrics` and `plot_pvalue_distribution`.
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
# We use `ex1_nl` (5-variable nonlinear) from the built-in datasets and run CDNOTS+ with p-values, so the discovered graph can be compared against the known ground truth.

# %%
data1 = ex1_nl(T=500, seed=42)
df1, gt1, names1 = data1["df"], data1["ground_truth"], list(data1["df"].columns)
print(f"ex1_nl: {data1['name']}, d={len(names1)}, T={len(df1)}, max_lag={data1['max_lag']}")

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
# ## 2. `compare_graphs` — TP / FP / FN Overlay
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
# ## 3. `plot_metrics_summary` — Evaluation Bar Chart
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
# ## 4. `plot_lag_metrics` — Per-Lag Metrics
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
# ## 5. `plot_pvalue_distribution` — P-Value Diagnostics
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
# ## 6. Combining Features: Discovery + Extract + Highlight + Compare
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
