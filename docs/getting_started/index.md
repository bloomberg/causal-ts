# Getting Started

## Installation

Causal-TS needs Python 3.10 or newer.

::::{tab-set}

:::{tab-item} PyPI
```bash
pip install causalts                  # core
pip install "causalts[recommended]"   # core + the common integrations (not PyTorch)
# or, with uv
uv pip install "causalts[recommended]"
```
:::

:::{tab-item} PyTorch
```bash
# 1. the PyTorch build for your hardware (CPU / CUDA / ROCm), from
#    https://pytorch.org/get-started/locally/
# 2. then
pip install "causalts[torch]"      # GPU CI tests, GRACE's neural gates
                                   # ("causalts[grace]" is the same)
```
:::

:::{tab-item} Single extras
```bash
pip install "causalts[causal-learn]"  # causal-learn bridge, to_causallearn, VARLiNGAM / Granger baselines
pip install "causalts[tigramite]"     # PCMCI / PCMCI+ / LPCMCI wrappers
pip install "causalts[dowhy]"         # effect estimation, SCMs, counterfactuals (Python <= 3.13)
pip install "causalts[parquet]"       # read Parquet files
pip install "causalts[graphviz]"      # Graphviz plot layouts (needs the Graphviz binaries)
```
:::

:::{tab-item} From source
```bash
git clone https://github.com/bloomberg/causal-ts.git
cd causal-ts
pip install -e ".[dev,recommended,torch]" "statsmodels>=0.14"   # parity-test reference
```
:::

::::

:::{note}
The core runs CDNOTS, CDNOTS+, Cedar, LUCID, REAP, every CI test (on NumPy, CPU), `inspect_df`, plotting and forecasting; it does not need statsmodels. A method that needs an optional package raises an error naming the extra to install; automatic fallbacks (e.g. the torch backend of the CI tests) use what is installed.
`recommended` adds causal-learn, tigramite, pyarrow, pydot and, on Python 3.13 or older, DoWhy (effect estimation, SCMs and counterfactuals; DoWhy does not support 3.14 yet).
PyTorch is separate because its build depends on your hardware. With the `torch` (or `grace`) extra the CI tests use PyTorch, and **CUDA** and **Apple MPS** are auto-detected at runtime — CPU is the fallback.
The [stable](https://causal-ts.readthedocs.io/en/stable/) docs match the latest PyPI release; the
[latest](https://causal-ts.readthedocs.io/en/latest/) docs follow the `main` branch and can describe features not yet released.
:::

## Quick Start

Follow these four steps to run your first causal discovery:

::::{grid} 2
:gutter: 3

:::{grid-item-card} {fas}`database;1em;sd-text-primary` &nbsp; Step 1 — Load Data
:shadow: sm

```python
from causalts.synthetic_data.synthetic_datasets import load_dataset

data = load_dataset("ex2", seed=42, T=500)
df, ground_truth = data["df"], data["ground_truth"]
```
:::

:::{grid-item-card} {fas}`vial;1em;sd-text-primary` &nbsp; Step 2 — Choose a CI Test
:shadow: sm

```python
from causalts.ci_tests import ParCorr

ci_test = ParCorr(df.values, device="cpu")
```
:::

:::{grid-item-card} {fas}`circle-nodes;1em;sd-text-primary` &nbsp; Step 3 — Run Discovery
:shadow: sm

```python
from causalts import run_cdnots

res = run_cdnots(
    df=df, indep_test=ci_test,
    num_lags=data["max_lag"],
    include_C=True, alpha=0.05, stable=True,
)
```
:::

:::{grid-item-card} {fas}`chart-bar;1em;sd-text-primary` &nbsp; Step 4 — Evaluate & Plot
:shadow: sm

```python
from causalts.utils import evaluate_graph
from causalts.plotting import compare_graphs

d = ground_truth.shape[0]
metrics = evaluate_graph(
    res.cg_tig[:d, :d, :], ground_truth,
)
print(f"F1={metrics['F1']:.3f}, SHD={metrics['SHD']}")
res.plot()
compare_graphs(ground_truth, res.cg_tig[:d, :d, :],
               var_names=list(df.columns))
res.plot_interactive()  # Jupyter: last in the cell; or .save("graph.html")
```
:::

::::

## Choosing a Configuration

Let the library measure the data and recommend a configuration:

```python
from causalts import inspect_df, discover_df
from causalts.inspection import merge_lag0

report = inspect_df(df)
rec = report["recommendation"]
print(rec["rationale"])

common = dict(ci_test=rec["ci_test"], max_lag=rec["max_lag"],
              include_C=rec["include_C"], c_preset=rec["c_preset"])
# rec["params"] holds extra settings, e.g. impute="var_em" when values are missing.
res = discover_df(df, algorithm=rec["algorithm"], **common, **rec["params"])
graph = res.cg_tig
# Optional refinement of that CDNOTS graph's lagged edges (REAP or GRACE;
# rec["refine"] is None when max_lag is 0):
if rec["refine"]:
    refined = discover_df(df, algorithm=rec["refine"], **common,
                          **rec["refine_params"])
    graph = refined.cg_tig
    if rec["refine"] == "grace":
        # GRACE returns no lag-0 edges: put back the CDNOTS graph's.
        graph = merge_lag0(refined, res)
```

The same report is available from the terminal with `causal-ts inspect data.csv`. The rule it applies:

| Data | CI test | Refinement |
|---|---|---|
| Discrete or mixed discrete-continuous columns | `cmiknn-mixed` | REAP |
| Some lagged variable changes another's noise scale only (`facts["variance_dependence"]`) | `rcot` (full conditional independence) | GRACE (keeps variance-only parents) |
| Nonlinear mean effects | `raft` (fast, conditional mean only) | REAP |
| Approximately linear | `parcorr` | REAP |

Both refinements refine **lagged** edges: REAP re-adds lag-0 edges with `contemporaneous=True` (in
`rec["refine_params"]`); with GRACE, keep the CDNOTS graph's lag-0 edges (`merge_lag0`, as above). Discovery itself is CDNOTS at any dimension: its cost in the number of variables is set by the CI test,
not by the algorithm. Nonstationary series get the C node with a preset matched to the detected trend
form. See the [CI Test Selection Guide](../ci_tests.md) for every test and the
[Algorithms](../algorithms.md) page for CDNOTS+, CEDAR, GRACE, REAP and the score-based methods (LGES, TGES, GES) and VAR baselines (Lasso-VAR, VARLiNGAM, Granger).

## CLI Usage

```bash
# Generate synthetic data -> out/generate_<timestamp>/{data.csv, ground_truth.npy}
causal-ts -o out generate --dataset ex1 -T 500

# Measure the data and get a recommended configuration (JSON)
causal-ts inspect out/generate_*/data.csv

# Run discovery -> out/discover_cdnots_<timestamp>/estimated_graph.npy
# (ex1 is nonlinear, so use raft, the test `inspect` recommends for it)
causal-ts -o out discover out/generate_*/data.csv --algorithm cdnots --ci-test raft --max-lag 3

# Evaluate against the ground truth
causal-ts -o out evaluate out/generate_*/ground_truth.npy out/discover_cdnots_*/estimated_graph.npy

# CI test selection guide
causal-ts ci-test-info
```

`-o/--output-dir` is a global option and goes before the subcommand. Each command writes a new
timestamped folder under it (default `./causal_ts_output`). See the [CLI reference](../cli.md).

## Next Steps

::::{grid} 3
:gutter: 2

:::{grid-item-card} {fas}`circle-nodes` Algorithms
:link: ../algorithms
:link-type: doc
:shadow: sm
:text-align: center

CDNOTS, CDNOTS+, CEDAR, the GRACE / REAP refinements, the score-based methods and the VAR baselines — how they work and when to use each.
:::

:::{grid-item-card} {fas}`vials` CI Test Guide
:link: ../ci_tests
:link-type: doc
:shadow: sm
:text-align: center

Strengths, limitations, and tradeoffs of every CI test, linear and nonlinear.
:::

:::{grid-item-card} {fas}`book-open` Examples
:link: ../examples/index
:link-type: doc
:shadow: sm
:text-align: center

Hands-on notebooks from basic discovery to counterfactual analysis.
:::

::::
