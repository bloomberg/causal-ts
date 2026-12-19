# Graph converters

`result.to(fmt)` exports a discovered graph to other tools, and the
`causalts.convert` importers read other tools' graphs back as a `cg_tig` array
you can score with `evaluate_graph`. The same functions take a bare
`(d, d, max_lag+1)` array (a binary `cg_tig` or a tigramite mark array) in
place of a result.

```python
from causalts import convert

edges = result.to("edges")                      # tidy DataFrame
imported = convert.from_edges(edges)            # and back: imported.marks
                                                # equals result.to_marks()
cg_tig, var_names = convert.from_edges(edges, undirected="bidirected")
```

The marks always round-trip. The binary `cg_tig` round-trips when you pass the
`undirected=` policy the algorithm used: `run_cdnots` keeps an `o-o` pair as
1s in both directions (`undirected="bidirected"`), while `run_cdnots_plus`
drops it (`"drop"`, the default). Exports leave out the C node(s) unless you
pass `include_c=True`, so by default the round trip covers the variables only.

## Formats

| `fmt` | returns | keeps | importer |
|---|---|---|---|
| `"networkx"` | `networkx.DiGraph` (a DAG, via `graph_to_networkx`) | directed edges only; raises on other marks unless `undirected=` says how to render them | `from_networkx` |
| `"tigramite"` | `<U3` mark array, `(d, d, max_lag+1)` | every mark | `from_tigramite` |
| `"causallearn"` | causal-learn `GeneralGraph` over `X(t)`, `X(t-1)`, ... | tail / arrow / circle endpoints; a conflict raises unless `conflict="arrow"` | `from_causallearn` |
| `"dot"` | Graphviz DOT text | every mark, as an edge style and a `mark` attribute | none |
| `"graphml"` | GraphML text (Gephi, yEd, `networkx.read_graphml`) | every mark, as `mark` and `edge_type` attributes, plus `score` / `pvalue` | none |
| `"edges"` | `pandas.DataFrame`: `cause, effect, lag, mark` (+ `score`, `pvalue`) | every mark, plus scores | `from_edges` |
| `"json"` | JSON text of the edge table, with `var_names` and `max_lag` | as `"edges"` | `from_json` |

Every importer returns an `ImportedGraph`: it unpacks as
`cg_tig, var_names`, and `.marks` holds the edge marks it read. Its `cg_tig`
renders `o-o` and `x-x` by `undirected=` and `conflict=` (both `"drop"` by
default), as `tigramite_graph_to_binary` does. Marks tigramite never writes are
rendered too, never dropped: at a lag every mark but `<->` is the forward link;
at lag 0 `---` follows `undirected=`, a mark with an `x` end follows
`conflict=`, and `--o` is a link from its tail end.

## Lagged to static mapping

`cg_tig[cause, effect, lag]` means `cause(t-lag) → effect(t)`; the marks array
(`result.to_marks()`) holds the same cells as tigramite strings (`-->`, `o-o`,
`x-x`, `<->`, `o->`, ...). A static graph has one node per variable and time
slice:

- **Nodes**: every variable at every slice `t, t-1, ..., t-max_lag`, with an
  edge or not. causal-learn, DOT and GraphML name them `X(t)`, `X(t-1)`, ...;
  networkx keeps the `graph_to_networkx` names (`X`, `X_lag1`, ...) so the
  graph can go straight to DoWhy.
- **Edges**: one edge per link, into slice `t`. A lag-0 link, stored from both
  ends in the marks array (`-->` at `[i, j, 0]`, `<--` at `[j, i, 0]`), is one
  edge in its arrow's direction. networkx also has `mode="unrolled"`.
- **Lags**: always real lags. A CDNOTS / CDNOTS+ result run with a gapped
  `lag_list` (for example `[1, 5]`) stores lag 5 in slot 2 of `cg_tig`; the
  converters write it as lag 5 (`A(t-5)`, `A_lag5`), and arrays and slices for
  the lags in between are empty. An unsorted `lag_list` keeps its slot order
  (`[3, 1]` stores lag 3 in slot 1 and lag 1 in slot 2).
- **C nodes**: the CDNOTS nonstationarity node(s) and Cedar's generated
  time-index nodes are left out by default, with their edges, as in
  `graph_to_networkx`. `include_c=True` keeps them as ordinary nodes, named as
  `result.plot()` names them (`C`, `C_lin`, ...). For a bare array, name the
  extra dimensions with `c_names=`; a last variable named `"C"` stays a variable
  unless `c_names=` declares it. For a result, `c_names=` can also declare
  trailing entries of `var_names` as C nodes; names that are not trailing raise.
  The result fixes which dimensions are C: `var_names=` must name each of its
  variables (or those plus its C nodes) and cannot change that. Two exported
  nodes with one name raise; so do repeated `var_names` on import.
- **Marks**: tigramite, edges and JSON keep every mark unchanged. DOT draws one
  style per mark type (`-->` solid, `o-o` dashed grey, `<->` dashed blue,
  `o->` solid grey, a conflict dotted red; arrowheads `normal`, `none`, `odot`,
  `tee` for `>`, `-`, `o`, `x`). GraphML adds an `edge_type` attribute
  (`directed`, `unoriented`, `bidirected`, `partially_directed`, `conflict`);
  every GraphML edge is written cause to effect, since GraphML readers refuse
  a graph mixing directed and undirected edges. causal-learn maps `-` to
  `TAIL`, `>`/`<` to `ARROW` and `o` to `CIRCLE`; `o-o` is `TAIL`-`TAIL` for a
  CPDAG (CDNOTS, PCMCI+) and `CIRCLE`-`CIRCLE` for a PAG (LPCMCI, or any graph
  with `o->`, `<-o` or `<->`); pick one with `unoriented=`.
- **What a format cannot represent raises**, never drops silently:
  - networkx: any mark other than `-->` raises unless `undirected="drop"` or
    `"bidirected"` (and `conflict=` for `x-x`) is given. Other marks then
    follow the graph's binary form, with a warning listing what each became:
    `tigramite_graph_to_binary` for a bare array (`o->` as `-->`, `<->` left
    out), the result's `to_binary` for a result (a PAG's `o->` may be left out).
  - causal-learn: an `x` endpoint (a conflict) raises unless `conflict="arrow"`
    writes it as `ARROW`, as causal-learn's own conflict marking does. Read it
    back with `from_causallearn(..., arrow_arrow="x-x")`, since
    `ARROW`-`ARROW` otherwise reads as `<->`. A lagged mark with an arrowhead
    on the earlier node only (`<--`, `<-o`) raises: causal-learn would read it
    as pointing back in time.
  - everywhere: a lag-0 pair whose two cells disagree raises; a lag-0
    self-loop is skipped with a warning.
  - importers: an edge that is not one stationary link into the window
    (pointing back in time, including a causal-learn arrowhead on the earlier
    node only; deeper than `max_lag`; a copy between past slices with no
    matching slice-`t` link; two contradicting marks for one link; a lag that
    is not a non-negative integer) raises.

## Examples

### networkx

```python
dag = result.to("networkx")                       # transition DAG, for DoWhy
dag = result.to("networkx", mode="unrolled", horizon=4)
dag = result.to("networkx", undirected="drop")    # when the result has o-o links
cg_tig, names = convert.from_networkx(dag)
```

`to("networkx")` stores `var_names` and `max_lag` in `dag.graph`
(`causalts_var_names`, `causalts_max_lag`; kept by `write_graphml` and
`write_gml`), so a variable named like a lag node (`A_lag1`) reads back as
itself. Without them, `from_networkx` reads `X_lag<k>` as a lag of `X` only when
`X` is also a node. The schema also gives back the window of an unrolled DAG,
whose nodes reach down to the horizon. `from_networkx` takes a directed graph
only: an undirected `nx.Graph` raises, since its edge order says nothing about
causal direction. `to("networkx")` leaves lag-0 self-loops out with a warning,
as the other exporters do.

### tigramite

```python
marks = result.to("tigramite")                    # same as result.to_marks()
cg_tig, names = convert.from_tigramite(pcmci_results["graph"], var_names)
```

### causal-learn

```python
gg = result.to("causallearn")                     # GeneralGraph, nodes X(t-k)
imported = convert.from_causallearn(gg, undirected="bidirected")
imported.marks                                    # the endpoint marks, as tigramite strings
```

A graph causal-learn learned on static data (plain node names) imports as a
lag-0 graph.

### DOT

```python
from pathlib import Path

text = result.to("dot")
Path("graph.dot").write_text(text, encoding="utf-8")  # dot -Tsvg graph.dot -o graph.svg
```

Writing the text needs no Graphviz; rendering it does.

### GraphML

```python
from pathlib import Path

Path("graph.graphml").write_text(result.to("graphml"), encoding="utf-8")  # Gephi
```

### Edge table and JSON

```python
edges = result.to("edges")        # cause, effect, lag, mark (+ score, pvalue)
text = result.to("json")
cg_tig, names = convert.from_json(text)

# Score another tool's graph against causal-ts:
from causalts.utils.helpers import evaluate_graph
theirs = convert.from_edges(their_df, var_names=result.var_names, max_lag=2)
evaluate_graph(theirs.cg_tig, ground_truth)
```

See the {doc}`API reference <api/convert>` for every parameter.
