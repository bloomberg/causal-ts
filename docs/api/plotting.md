# Plotting API

Causal-TS provides network, time-series, comparison, and diagnostic plots — all built on Matplotlib, plus an interactive
browser viewer (`plot_interactive`).

```python
from causalts.plotting import (
    plot_graph,
    plot_time_series_graph,
    plot_interactive,
    compare_graphs,
    plot_metrics_summary,
    plot_lag_metrics,
    plot_pvalue_distribution,
    plot_lagfuncs,
    setup_matrix,
    corrplot,
    compute_association_matrix,
    corr_table,
    pairs_panel,
    plot_lag_dependence,
    compute_lag_dependence,
    plot_lag_path,
    plot_lag_probability,
    plot_phase_links,
    phase_links_from_lags,
    phase_links_from_table,
    plot_imputation,
    extract_subgraph,
    build_pvalue_matrix,
    set_theme,
    plot_theme,
    get_theme,
)
```

Worked examples, one notebook per kind of plot:

- [Graph plotting](../examples/plotting): themes, `plot_graph`, `plot_time_series_graph`, highlighting, subgraphs
- [Interactive graphs](../examples/plotting_interactive): `plot_interactive`
- [Evaluation & diagnostics](../examples/plotting_evaluation): `compare_graphs`, `plot_metrics_summary`, `plot_lag_metrics`, `plot_pvalue_distribution`
- [Lag & lead-lag plots](../examples/plotting_lags): `plot_lag_dependence`, `plot_lagfuncs`, Cedar's lag importance, `plot_lag_path`, `plot_lag_probability`, `plot_phase_links`
- [Exploratory data plots](../examples/plotting_data): `corrplot`, `corr_table`, `pairs_panel`

## Themes

Every plot comes in a light theme (the default) and a dark theme.
`set_theme("dark")` switches for the rest of the session; `plot_theme` themes
one block and restores the previous theme (and Matplotlib's rcParams) on exit:

```python
with plot_theme("dark"):
    plot_graph(graph, var_names=names)
```

Colour arguments left at their default (`None`) follow the theme, e.g. edges
and outlines in the theme's foreground (black in the light theme); a colour you
pass always wins. Themes also set Matplotlib's rcParams for figure and axes
faces, text, ticks, grid and legend, so plain Matplotlib figures created in the
block match. Create figures inside the `with` block.

The dark theme also swaps the default colormaps (a red/blue map whose midpoint is
dark, for signed values; dark-based maps for metrics and probabilities) and
picks automatic black or white text by contrast.

Custom themes: pass overrides for one call, or derive a reusable theme.
Colour keys are those of `get_theme().colors`; `rc` accepts only the
rcParams a theme manages (the keys of `get_theme("dark").rc`). The light theme
changes no rcParams: switching back to it restores the values you had before
the first theme was applied, including your own matplotlibrc or style.

```python
with plot_theme("dark", colors={"tp": "#1B9E77", "fn": "#D81B60"}):
    compare_graphs(truth, found)

navy = get_theme("dark").derive(
    name="navy",
    colors={"background": "#0B1A2A"},
    rc={"figure.facecolor": "#0B1A2A", "axes.facecolor": "#0B1A2A"},
)
set_theme(navy)
```

```{eval-rst}
.. autofunction:: causalts.plotting._theme.set_theme
.. autofunction:: causalts.plotting._theme.plot_theme
.. autofunction:: causalts.plotting._theme.get_theme
.. autoclass:: causalts.plotting._theme.Theme
   :members: derive
```

## Graph Plots

### `plot_graph`

Network layout — nodes are variables, edges are contemporaneous or lagged causal links.

Graphviz-family layouts (`graphviz`, `neato`, `dot`, `fdp`, `sfdp`, `twopi`, and
`circo`) use the optional `pygraphviz` backend first and then the optional
`pydot` backend. Both backends require a Graphviz executable (such as `neato`)
to be installed and available on `PATH`; neither Python package is installed by
`causalts`. If both backends are unavailable or fail, `causalts` falls back to
the `auto` layout, which needs no Graphviz (a circular layout above 500
nodes, where `auto` gets slow), and emits a `UserWarning`.

Lag labels are bold black text on a white halo, drawn above the edges
(`link_label_style="outline"` gives the look up to 0.28.1). By default
(`node_size=None`) the nodes are sized to fit the longest variable name, from
0.2 up to 0.35; a longer name widens its own node into an ellipse (latent
nodes too). For a `node_pos` in other units, the range scales with its span.
The height grows past 0.2 only up to half the distance between the two closest
nodes (divided by `node_aspect` when that is above 1), and a node widens for its
label only into its share of the room beside the nodes level with it, so nodes
in a tight layout keep 0.2 (their labels overflow) rather than cover each other
and the links between them. Pass `node_size=0.2` for the old fixed size.

```{eval-rst}
.. autofunction:: causalts.plotting._core.plot_graph
```

### `plot_time_series_graph`

Time-unrolled graph: one row per variable and one column per time slice, from
`t-tau_max` on the left to `t` on the right. Lagged links run between columns and
contemporaneous links within a column.

```{eval-rst}
.. autofunction:: causalts.plotting._core.plot_time_series_graph
```

### `plot_interactive`

Interactive viewer in the browser or notebook, for graphs too large to read
in a static plot (above about 15 variables) and for per-edge details. It
returns an `InteractiveGraph`, which renders inline in Jupyter (JupyterLab,
classic Notebook, VS Code) as one scoped `<div>` (not an iframe, so the mouse
wheel over it scrolls the notebook), and whose `.save(path)` writes one
self-contained HTML file. `width="auto"` (the default) sizes the viewer to the
graph's shape, capped at the notebook width; `width="100%"` fills it.

```python
from causalts.plotting import plot_interactive

view = result.plot_interactive()                    # marks, names, C nodes, stats
view = plot_interactive(graph, var_names=names, mode="time_series")
view = result.plot_interactive(edge_stats={"persistence": boot["persistence"]})
view.save("graph.html")
```

- `mode="summary"` draws one node per variable; the lags of one cause-effect
  pair with the same mark merge into one edge labelled `1,3`, and its tooltip
  lists each lag. Self-loops show autodependence. `mode="time_series"` draws
  `X(t-k)` nodes, one column per time slice.
- Marks: `-->` dark grey arrow; `o-o` one orange line with a hollow circle at
  each end (never two arrows); `x-x` red dotted line with a bar at each end;
  `<->` blue dashed line with two heads. Other PAG marks (`o->`, ...) are grey
  with each end drawn from its character. C nodes are gold diamonds with an
  on/off toggle (`include_c=False` leaves them out).
- Tools: a plotly-style icon bar over the graph's top-right corner, shown on
  hover (always on touch screens and while a panel is open):

  | Group | Icon | Action |
  |---|---|---|
  | export | camera | download PNG |
  | export | floppy disk | download HTML (pop-up: online / offline) |
  | export | pin | export positions (JSON) |
  | mode | magnifier | wheel zoom on/off (highlighted while on) |
  | mode | four-arrow cross | drag mode "pan": dragging anywhere moves the view |
  | mode | arrow on node | drag mode "move nodes" (default): a node drag moves it, a background drag pans |
  | mode | dashed box | box-select nodes; they and the edges among them stand out, Esc clears (wheel zoom is off in this mode; + and - still zoom) |
  | view | plus / minus | zoom in / out, centred on the view |
  | view | fit frame | fit the whole graph in view |
  | view | home | reset to the initial positions and zoom |
  | panels | funnel | filters: search, lag checkboxes, statistic + threshold, C nodes |
  | panels | gear | settings |

- Interaction: hover tooltips (at most 12 lags; click an edge for a scrollable
  list of all), drag, click a node to highlight its neighbourhood (click the
  background to clear), and a threshold slider on a chosen statistic (it hides
  p-values *above* the threshold, moving on a log scale, and other statistics
  with `|value|` *below* it). Wheel zoom starts off, so scrolling a notebook
  over the graph scrolls the notebook: click the graph or the magnifier to turn
  it on (it is outlined), click again, click outside or press Esc to turn it
  off.
- p-value columns in `edge_stats`: pass `(array, "pvalue")`, or name the column
  exactly `pval`, `pvalue`, `p-value`, `p_value` or `p value`, or a plural
  such as `pvalues` (values in [0, 1]). They filter like the built-in p-values. A bare `p` or a suffixed
  name (`"p max"`, `"p_corr"`) is read as a strength, with a warning.
- Settings (the cog): tooltip fields, node and label size, label position
  (`below`, `inside` the node, `hidden`), edge width and colour (by mark, one
  colour, or by a statistic, diverging for signed ones), self-loops, theme and
  layout. **Export settings** writes them as JSON; `settings=` takes that file
  or a dict (unknown keys raise). `theme="light" | "dark" | "auto"` and
  `self_loops=False` are also keyword arguments. Self-loops point into the
  widest free angle around their node, as in `plot_graph`.
- Layouts: `"auto"` is the static plot's edge-aware search up to 10 nodes and
  a Kamada-Kawai layout per connected component above. A `{name: [x, y]}`
  dict fixes the positions; with `layout_refine=True` the force layout starts
  from them, places the nodes left out and keeps `pinned=[...]` nodes in place.
  **Export positions** writes the current positions in that format (y up, unit
  square); `load_positions(path)` reads them back for `layout=`, and
  `load_positions(path, fmt="plot_graph", var_names=names)` gives the
  `node_pos` of `plot_graph`.
- Saving: `save(path)` writes a small page that loads Cytoscape.js from the
  CDN; `save(path, offline=True)` embeds it (downloaded once, checked against
  the SRI hash and cached in the user cache directory, or `$CAUSALTS_CACHE_DIR`).
  The page's **Download HTML** button does the same, keeping the current
  positions and settings.
- `js_source`: Cytoscape.js loads from a pinned jsDelivr build checked with a
  Subresource Integrity hash (`"cdn"`, the default, needs network when the page
  is viewed). Pass a URL, or a local `cytoscape.min.js` to inline it into the
  page for offline use.
- Variable names are user data: the graph is embedded as JSON with `<`, `>`
  and `&` escaped, and tooltips set text, never HTML.

```{eval-rst}
.. autofunction:: causalts.plotting.interactive.plot_interactive
.. autoclass:: causalts.plotting.interactive.InteractiveGraph
   :members: to_html, save
.. autofunction:: causalts.plotting.interactive.load_positions
.. autofunction:: causalts.plotting.interactive.fetch_cytoscape
```

### `plot_lagfuncs`

Lag-function matrix — auto- and cross-correlation as a function of lag.

```{eval-rst}
.. autofunction:: causalts.plotting._core.plot_lagfuncs
```

### `setup_matrix`

Configurable subplot matrix for custom multi-panel displays.

```{eval-rst}
.. autoclass:: causalts.plotting._core.setup_matrix
   :members:
   :show-inheritance:
```

## Comparison & Evaluation Plots

### `compare_graphs`

Overlay TP (green) / FP (orange) / FN (red, dashed) edges between two graphs.

```{eval-rst}
.. autofunction:: causalts.plotting.compare.compare_graphs
```

### Shared options of `plot_graph` and `compare_graphs`

| Option | Functions | What it does |
|--------|-----------|--------------|
| `link_labels` | `compare_graphs` | `"all"` (default), `"errors"` (FP/FN edges only), `"none"`, or a callable that gets one dict per edge and returns its label |
| `split_mixed_labels` | `compare_graphs` | Draws `1✓,2✗` as two labels, `1✓` and `2✗`, along the edge |
| `avoid_label_overlap` | `compare_graphs` | Moves overlapping lag labels apart: first along their edge, then sideways |
| `legend_entries="present"` | `compare_graphs` | Lists only the TP/FP/FN categories drawn |
| `return_legend_handles` | `compare_graphs` | Also returns the legend handles, for one figure legend over several panels |
| `legend_loc` | `compare_graphs` | `"best"` (default) picks a spot clear of nodes, edges and labels, else goes below the graph (own figure only); `"below"` always puts it under the graph |
| `node_color` dict or list | `compare_graphs` | Per-node fill colours, e.g. `{"C": "gold"}` |
| `highlight_nodes`, `highlight_edges`, `highlight_incident`, `fade_alpha`, `fade_color` | both | Draw the chosen nodes and links in full and fade the rest |
| `latent_nodes`, `latent_color` | both | Draw unobserved variables with a dashed outline and their links dashed; `compare_graphs` does not score these links |
| `link_label_style` | `plot_graph` | `"halo"` (default) or `"outline"` (the old look) |

**Latent nodes.** A hidden variable is an ordinary row and column of the
graph, named in `var_names` and listed in `latent_nodes`. For
`compare_graphs`, the discovered graph may leave the latent rows out when they
are the last rows of the true graph:

```python
import numpy as np
from causalts.plotting import compare_graphs

truth = np.zeros((3, 3, 2), dtype=int)       # X, Y observed; H hidden
truth[2, 0, 1] = truth[2, 1, 1] = 1          # H(t-1) -> X(t), H(t-1) -> Y(t)
found = np.zeros((2, 2, 2), dtype=int)
found[0, 1, 1] = 1                           # discovery sees X(t-1) -> Y(t)

fig, ax = compare_graphs(
    truth, found, var_names=["X", "Y", "H"], latent_nodes=["H"],
    legend_entries="present",
)
```

**One legend for several panels:**

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
handles = []
for ax, graph in zip(axes, (graph_a, graph_b)):
    *_, h = compare_graphs(
        truth, graph, fig_ax=(fig, ax), show_legend=False,
        legend_entries="present", return_legend_handles=True,
    )
    handles += h
fig.legend(handles=list({h.get_label(): h for h in handles}.values()), loc="lower center")
```

### `plot_metrics_summary`

Horizontal bar chart of evaluation metrics (default Precision, Recall, F1 and SHD) for
one discovered graph against the true graph; `metrics=` picks other keys of
`evaluate_graph`, and `level="pair"` scores pairs instead of lags.

```{eval-rst}
.. autofunction:: causalts.plotting.compare.plot_metrics_summary
```

### `plot_lag_metrics`

Heatmap of per-lag Precision, Recall, and F1 — useful for spotting which lags are hardest.
`style='circle'`, `'square'` or `'number'` draws `corrplot`-style cells instead (glyph area or font size grows with the value).

```{eval-rst}
.. autofunction:: causalts.plotting.compare.plot_lag_metrics
```

### `plot_pvalue_distribution`

Histogram of CI test p-values split by true edges vs. non-edges.

```{eval-rst}
.. autofunction:: causalts.plotting.compare.plot_pvalue_distribution
```

## Association Matrix (Corrplot)

### `corrplot`

R-corrplot-style association matrix — 7 glyph methods (circle, square, ellipse,
number, color, shade, pie), significance overlays, confidence intervals, and
hierarchical variable ordering.
Coefficient numbers are sized by magnitude and cell size by default
(`scale_numbers=False` keeps a fixed size).

```{eval-rst}
.. autofunction:: causalts.plotting.corrplot.corrplot
```

### `compute_association_matrix`

Pairwise association matrix from raw data (Pearson, Spearman, Kendall, dcor,
or a custom callable) — the usual input to `corrplot`.

```{eval-rst}
.. autofunction:: causalts.plotting.corrplot.compute_association_matrix
```

### `corr_table`

APA-style correlation table (inspired by R's apaTables::apa.cor.table) —
lower-triangle r values with significance stars, Mean/SD columns, and a
footnote, all individually toggleable. Prints nicely in notebooks
(`_repr_html_`) and terminals (`__repr__`).

```{eval-rst}
.. autofunction:: causalts.plotting.corrplot.corr_table
```

## Pairs Panel

### `pairs_panel`

Scatterplot matrix (inspired by R's psych::pairs.panels) — histogram
diagonal, scatter + linear fit below the diagonal, and correlation text
above.

```{eval-rst}
.. autofunction:: causalts.plotting.pairs.pairs_panel
```

## Lag Dependence

### `plot_lag_dependence`

Grid of lag functions from raw data: cell (i, j) shows the dependence of
`X_i(t-k)` on `X_j(t)` at each lag `k` (dcor, partial dcor, Pearson, Lasso or a
custom callable), with optional significance markers. Useful for choosing
`max_lag` before discovery; the same scores Cedar uses for lag selection.
`adjust="parents"` removes each variable's selected parents first (MCI-style),
which removes most indirect and common-cause dependence when the parents are
found. Its scores are an exploratory ranking: they skip the source's own lags
among its shifted parents, which helps persistent sources but can lift a
persistent non-cause correlated with a missed parent. Its markers test each
source-target pair over all lags; only in a significant pair is the peak lag
marked, plus any other lag that passes its own full-MCI test. With a known graph,
`true_graph=` shades the true lags and flags missed lags and false markers;
`min_score=` hides markers on negligible scores.

```{eval-rst}
.. autofunction:: causalts.plotting.lagplot.plot_lag_dependence
```

### `compute_lag_dependence`

The `(d, d, max_lag+1)` score array behind `plot_lag_dependence`.

```{eval-rst}
.. autofunction:: causalts.plotting.lagplot.compute_lag_dependence
```

## Lead-Lag Plots

`plot_lag_path` (the lag of a source-target pair over time), `plot_lag_probability`
(the probability of each lag over time) and `plot_phase_links` (seasonal phase-to-phase
links, built with `phase_links_from_lags` or `phase_links_from_table`) draw the output
of `causalts.experimental.leadlag`. They are documented, with examples, on the
[lead-lag API page](leadlag.md).

## Imputation

### `plot_imputation`

Observed values, the imputed mean and a shaded pointwise band (from
`causalts.imputation.mi_bands`) over the gaps, one panel per column, with an
optional overlay of the true values for synthetic data. See the
[missing values notebook](../examples/missing_values) (Example 5).

```{eval-rst}
.. autofunction:: causalts.plotting.imputation.plot_imputation
```

## Quick Examples

`run_cdnots` adds the C node(s) (the time index used for nonstationarity) as the last
row(s) of its graph unless you pass `include_C=False`. Below, `res` is a
`run_cdnots(...)` result over the columns of `df`, and `ground_truth` covers those
columns only.

**Network plot from CDNOTS output:**
```python
from causalts.plotting import plot_graph

fig, ax = plot_graph(
    graph=res.cg_tig,                       # shape (d + 1, d + 1, max_lag+1) with C
    var_names=list(df.columns) + ["C"],     # drop "C" for include_C=False
)
fig.savefig("causal_graph.pdf", bbox_inches="tight")
```

`res.plot()` does the same and labels and colours the C node(s) for you. A CDNOTS
result has no `val_matrix`; pass one only when your method returns signed strengths
in [-1, 1] (the tigramite runners' `res.val_matrix`, for example) to colour the edges.

**TP/FP/FN comparison:** the two graphs need the same variables, so drop the C rows
first (or run with `include_C=False`).
```python
from causalts.plotting import compare_graphs, plot_metrics_summary

d = df.shape[1]
discovered = res.cg_tig[:d, :d]            # observed variables only

fig, ax = compare_graphs(ground_truth, discovered, var_names=list(df.columns))

fig2, ax2 = plot_metrics_summary(ground_truth, discovered)   # F1, precision, recall, SHD
```

**P-value diagnostic:**
```python
from causalts.plotting import plot_pvalue_distribution

fig, ax = plot_pvalue_distribution(
    pvalue_matrix=res.pvalue_matrix[:d, :d],   # run_cdnots(..., return_pvals=True)
    graph_true=ground_truth,
    alpha_line=0.05,
)
```

## Graph Utilities

```{eval-rst}
.. autofunction:: causalts.plotting.extract_subgraph

.. autofunction:: causalts.plotting.build_pvalue_matrix
```
