# Graph Converters API

Export a result to networkx, tigramite, causal-learn, DOT, GraphML, an edge
table or JSON, and import those graphs back. See
[Graph converters](../convert.md) for the format table and the lagged-to-static
mapping.

```{eval-rst}
.. automethod:: causalts.result.CausalResult.to
```

## Exporters

```{eval-rst}
.. autofunction:: causalts.convert.to_format
.. autofunction:: causalts.convert.to_networkx
.. autofunction:: causalts.convert.to_tigramite
.. autofunction:: causalts.convert.to_causallearn
.. autofunction:: causalts.convert.to_dot
.. autofunction:: causalts.convert.to_graphml
.. autofunction:: causalts.convert.to_edges
.. autofunction:: causalts.convert.to_json
```

## Importers

```{eval-rst}
.. autoclass:: causalts.convert.ImportedGraph
.. autofunction:: causalts.convert.from_networkx
.. autofunction:: causalts.convert.from_tigramite
.. autofunction:: causalts.convert.from_causallearn
.. autofunction:: causalts.convert.from_edges
.. autofunction:: causalts.convert.from_json
```
