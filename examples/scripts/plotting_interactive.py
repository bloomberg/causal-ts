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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/plotting_interactive.ipynb)

# %% [markdown]
# # Exploring discovered graphs interactively
#
# A static network plot becomes hard to read above about 15 variables, and it
# can't show what lies behind each edge. `plot_interactive` opens the graph in
# an interactive viewer, inline in the notebook or as one HTML file. You can
# hover an edge to see its lags, marks and statistics, search for a variable,
# click a node to highlight its neighbours, turn lags and the C node on or off,
# and hide weak edges with a slider.
#
# After this notebook you will be able to:
#
# 1. open any discovery result with `result.plot_interactive()`,
# 2. switch between the summary graph and the time-unrolled graph,
# 3. add your own per-edge statistics (here: which edges are true),
# 4. change the look (theme, sizes, edge colours) and reuse a layout you like,
# 5. save a viewer as a self-contained HTML file, also for offline use.
#
# No optional dependencies. The viewer loads the Cytoscape.js library from a
# CDN when the page is shown, so you need network access to see it. The last
# section shows how to make an offline page instead.
#
# Other visualization notebooks: [graph plotting](plotting.ipynb) · [evaluation & diagnostics](plotting_evaluation.ipynb) · [lags & lead-lag](plotting_lags.ipynb) · [exploratory data plots](plotting_data.ipynb).

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
# %matplotlib inline
import tempfile
from pathlib import Path

import numpy as np

from causalts import run_cdnots, run_cedar
from causalts.ci_tests import ParCorr
from causalts.plotting import plot_interactive
from causalts.synthetic_data.synthetic_datasets import generate_scp

SEED = 3

# %% [markdown]
# ## 1. A 16-variable system with a known graph
#
# `generate_scp` simulates a sparse linear system with lags up to 2, and about
# 30% of its links are contemporaneous (lag 0). `ground_truth[cause, effect, lag]`
# is 1 for every true link `cause(t-lag) → effect(t)`, the same convention as
# the discovered graphs.

# %%
bundle = generate_scp(n_vars=16, T=500, seed=SEED, max_lag=2, contemp_fraction=0.3)
df = bundle["df"]
truth = np.asarray(bundle["ground_truth"]).astype(int)
print("data:", df.shape)
print(
    "true links per lag:", {k: int(truth[:, :, k].sum()) for k in range(truth.shape[2])}
)

# %% [markdown]
# ## 2. CDNOTS result in the summary view
#
# CDNOTS returns a CPDAG: lag-0 pairs whose direction the data can't decide stay
# unresolved (`o-o`). The run also adds a time-index node, C, which absorbs
# trends. `return_pvals=True` keeps the p-value of each link.

# %%
res = run_cdnots(
    df,
    ParCorr(data=df.values),
    num_lags=2,
    include_C=True,
    alpha=0.01,
    return_pvals=True,
)
marks = res.to_marks()
print("C node:", res.c_node_names)
print("lagged -->:", int((marks[:, :, 1:] == "-->").sum()))
print("lag-0 -->:", int((marks[:, :, 0] == "-->").sum()))
print("lag-0 o-o pairs:", int((marks[:, :, 0] == "o-o").sum()) // 2)

# %% [markdown]
# `result.plot_interactive()` passes the result's marks, variable names, C
# node, lags and per-edge statistics to the viewer. In the summary view, each
# variable is one node. Links between the same pair at several lags are drawn as
# one edge labelled with its lags, such as `1,2`, and the tooltip lists each lag
# separately. Self-loops show autodependence.
#
# The legend under the graph lists the four marks:
# - `-->` is a dark arrow.
# - `o-o` (unresolved) is one orange line with hollow circles at both ends, never two arrows.
# - `x-x` (conflict) is red and dotted.
# - `<->` (bidirected) is blue and dashed.
#
# The C node is the gold diamond, and the **C nodes** checkbox in the filter
# panel turns it off.
#
# The tools sit in a small icon bar that appears over the graph's top-right
# corner while the pointer is over it:
# - camera, floppy disk and pin: download a PNG, download the page as HTML
#   (online, or offline with Cytoscape.js embedded), and export the node
#   positions after you drag them;
# - magnifier: wheel zoom on or off; four-arrow cross, arrow on a node and
#   dashed box: drag to pan, to move nodes (the default) or to box-select nodes;
# - plus, minus, frame and house: zoom in, zoom out, fit the graph and go back
#   to the first view;
# - funnel and gear: the filter panel and the settings panel.
#
# Scrolling over the graph scrolls the notebook. To zoom with the mouse wheel,
# click the graph or the magnifier: the graph gets an outline. Click it again,
# click outside it or press Esc to stop. Dragging and hovering always work.
#
# Try it: hover an edge, open the funnel and type a name in **Search**, click a
# node, and drag the slider to the right to keep only edges with small p-values. For p-values the
# slider moves on a log scale, so cut-offs such as 1e-4 or 1e-6 are easy to reach.
# The slider never hides a lag that has no value for the chosen statistic.
#
# The gear opens the settings: tooltip fields, node and label size, labels
# below or inside the nodes (or hidden), edge width and colour, self-loops,
# theme and layout. **Export settings** saves them as JSON for `settings=`.

# %%
view = res.plot_interactive(title="CDNOTS, 16 variables")
view

# %% [markdown]
# ## 3. The time-unrolled view
#
# `mode="time_series"` draws one node `X(t-k)` per variable and time slice, with
# one column per slice and the present on the right, like
# `plot_time_series_graph`. Each link is repeated across the window. Here
# `include_c=False` leaves the C node out of the page.

# %%
res.plot_interactive(mode="time_series", include_c=False, height="900px")

# %% [markdown]
# ## 4. Cedar result, with your own statistics
#
# Cedar stores a signed strength (`val_matrix`) and a p-value for each edge,
# so the tooltip shows both. `edge_stats` adds any other array on the same
# `(cause, effect, lag)` axes. For example, `edge_stats={"persistence": P}`
# adds the persistence from `causalts.bootstrap.temporal_bootstrap`. Here
# we add the truth, so that **min |true link|** at 1 keeps only the correct
# edges and the tooltip shows whether each lag is right.
#
# A column of p-values filters the other way: small values are strong. Pass
# `(array, "pvalue")` (or name it exactly `"pvalue"` or `"p-value"`), and its
# slider keeps p ≤ threshold on a log scale.

# %%
cedar = run_cedar(df, ci_test=ParCorr(data=df.values), max_lag=2)
found = cedar.cg_tig.astype(bool)
print(
    "Cedar edges:",
    int(found.sum()),
    "of which true:",
    int((found & (truth == 1)).sum()),
)

# %%
cedar.plot_interactive(edge_stats={"true link": truth}, title="Cedar, 16 variables")

# %% [markdown]
# ### Changing the look
#
# `theme` is `"light"`, `"dark"` or `"auto"` (follows the browser and, inline,
# the JupyterLab or VS Code theme). `settings=` takes the same keys as the settings
# panel (the gear icon), as a dict or the JSON file from **Export settings**. Unknown keys raise
# an error. Here edges are coloured by Cedar's signed strength on a diverging
# scale, and the names sit inside the nodes.

# %%
cedar.plot_interactive(
    theme="dark",
    settings={
        "edge_color": "stat",
        "edge_color_stat": "strength",
        "label_position": "inside",
    },
    title="Cedar, coloured by strength",
)

# %% [markdown]
# ### Reusing a layout
#
# `layout=` takes `{name: [x, y]}` positions, the format **Export positions**
# writes (y up, in the unit square). `causalts.plotting.load_positions(path)`
# reads that file back for `layout=`, and `load_positions(path,
# fmt="plot_graph", var_names=names)` returns the `node_pos` form of the static
# `plot_graph`. With `layout_refine=True` the positions are only a start: the
# force layout refines them, places the nodes you left out, and keeps the
# `pinned` ones where they are. Here four variables are placed by hand.

# %%
names = list(df.columns)
start = {names[0]: [0, 0], names[1]: [1, 0], names[2]: [0, 1], names[3]: [1, 1]}
cedar.plot_interactive(
    layout=start, layout_refine=True, pinned=names[:2], title="Refined layout"
)

# %% [markdown]
# The same viewer also takes a plain graph array. It can be binary or hold
# tigramite marks (`"-->"`, `"o-o"`, ...). Pass the names and, if there are any,
# the C nodes. Here it shows the true graph, which you can compare with the two
# results above.

# %%
plot_interactive(truth, var_names=list(df.columns), title="True graph")

# %% [markdown]
# ## 5. Saving and sharing
#
# `save(path)`, or `filename=` in the call, writes one self-contained HTML
# file that opens in any browser. By default, the page loads a pinned
# Cytoscape.js version from a CDN and checks it against a Subresource Integrity
# hash. For a page that works offline, use `save(path, offline=True)`: it
# embeds Cytoscape.js, downloaded once, checked against the same hash and
# cached in your user cache directory. Without network, download
# `cytoscape.min.js` yourself and pass its path as `js_source`.

# %%
out = Path(tempfile.mkdtemp()) / "cdnots_graph.html"
view.save(out)
print(out.name, f"{out.stat().st_size / 1024:.0f} KiB")
# Offline: view.save(out, offline=True), or js_source="path/to/cytoscape.min.js"

# %% [markdown]
# ## Limitations
#
# - The viewer shows one fixed graph. Time-varying graphs and editing the graph
#   in the browser are not supported.
# - Statistics are shown as the result stores them. A CDNOTS p-value is the
#   largest p-value over the conditioning sets it tested for that link: the
#   test closest to removing it, below alpha for every kept link. It is
#   evidence of dependence, not a measure of effect size.
#
# ## Where to go next
#
# - [Graph plotting](plotting.ipynb): static `plot_graph` and
#   `plot_time_series_graph` figures for papers.
# - [Evaluation & diagnostics](plotting_evaluation.ipynb): `compare_graphs`
#   and the metric plots for scoring a graph against a ground truth.
# - [CDNOTS or CDNOTS+?](cdnots_or_cdnots_plus.ipynb): what the `o-o` edges mean.
# - [CEDAR deep dive](cedar_deep_dive.ipynb): what Cedar's strength and lag scores measure.
# - [Plotting API](../api/plotting.md): every `plot_interactive` option.
