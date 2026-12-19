# Add your own CI test or algorithm

Causal-TS has two plugin registries: one for conditional-independence (CI) tests
and one for discovery algorithms. A method you register works by name next to
the built-ins: a CI test in CDNOTS, CEDAR, `discover_df` and the other
CI-test-based algorithms; an algorithm in `run_algorithm`, `discover_df` and
`causal-ts discover`. This page shows how to plug in each one, how to benchmark it
against the built-ins, and what to include if you contribute it upstream.

The code on this page is the source of
[`examples/extending/`](https://github.com/bloomberg/causal-ts/tree/main/examples/extending),
included verbatim and run by the test suite (`tests/test_extending_docs.py`).
To try it, clone the repository and run the commands below from its root.

For a shorter, step-by-step introduction, see the
[custom CI test](examples/custom_ci_test.ipynb) and
[custom algorithm](examples/custom_algorithm.ipynb) notebooks. This page is the
reference: what a CI test must handle inside the algorithms, the cache
key and seeds, the command line, entry points and benchmarking.

## A CI test

A CI test subclasses `CIT_Base` and implements
`__call__(X, Y, condition_set=None)`, which returns `(p_value, statistic)` for
the hypothesis `X ⫫ Y | condition_set`. `X` and `Y` are column indices of
`self.data`, and `condition_set` is `None`, a list or a NumPy array of column
indices. `@register_ci_test("name")` makes the class available by that name.

```{note}
The example calls `CIT_Base` helpers whose names start with an underscore:
`_pairwise_complete`, `_check_rows`, `_raise_untestable`, `_reject_inf`,
`_get_array_hash`, `_test_seed`, `_canonical_query`, `_oi_tag`,
`_min_samples` and `_base_seed`. (A test that reads extra keys from `kwargs`
also lists them in the `_kwargs_read_by_subclass` class attribute; see
[Options](#options).) The built-in tests use them, but they are **provisional**: they are
not yet a public API covered by semantic versioning, and a release may rename
them or change what they return. If you ship a CI test outside Causal-TS, pin
the Causal-TS version you test against and check the CHANGELOG when you
upgrade. `_get_array_hash` and `_test_seed` also feed the cache key and the
random draws, so a change there changes cached and seeded p-values.
```

The example is a partial correlation of the ranks (`rank-parcorr`), which picks up
monotone nonlinear dependence that Pearson partial correlation underrates:

```{literalinclude} ../examples/extending/my_ci_test.py
:language: python
```

Use it by name, or pass an instance to any algorithm:

```python
import sys

sys.path.insert(0, "examples/extending")
import my_ci_test  # noqa: F401  registers "rank-parcorr"

from causalts import discover_df, run_cdnots
from causalts.ci_tests import create_ci_test
from causalts.synthetic_data.synthetic_datasets import load_dataset

df = load_dataset("ex1", seed=0, T=300)["df"]
res = discover_df(df, algorithm="cdnots", ci_test="rank-parcorr", max_lag=3)
res = discover_df(
    df, algorithm="cedar", ci_test="rank-parcorr", max_lag=3, lag_method="pearson"
)
res = run_cdnots(df=df, indep_test=create_ci_test("rank-parcorr", df.values), num_lags=2)
```

### What `__call__` must do

- **Return** a p-value in `[0, 1]` and a float statistic. A small p-value is
  evidence of dependence: the algorithms keep an edge when `p <= alpha`.
- **Read `self.data` on every call.** Algorithms build their own lagged array
  and assign it with `ci_test.data = array` before testing, and the CLI first
  constructs the test on a `(2, 2)` placeholder. Do not precompute anything from
  the data in `__init__`, and do not rely on `self.sample_size` or
  `self._has_nan`, which are not updated by that assignment.
- **Handle missing values per query.** `self._pairwise_complete(X, Y, Z)` gives
  the rows with no NaN in the tested columns. Test on those rows.
- **Too few rows.** Call `self._check_rows(n_rows, Z)` first: in strict mode
  (which the algorithms turn on for data with missing values) it raises
  `CIUntestableError`, and the algorithm abstains on the query instead of reading
  a p-value. Otherwise return `(1.0, 0.0)` when there are fewer than
  `max(self._min_samples, len(Z) + 4)` rows, as the built-ins do.
- **Constant inputs.** A constant is independent of everything: return
  `(1.0, 0.0)` (`is_constant` from `causalts.ci_tests.cit_test` checks this).
  For a numerical failure (for example `Z` explains `X` exactly), call
  `self._raise_untestable("numerical_failure", "...")` before returning
  `(1.0, 0.0)`.
- **Infinite values** are not missing values. Call
  `self._reject_inf(X, Y, Z)`, which raises `ValueError`, and set
  `rejects_inf = True` on the class. Do this before the cache lookup.

### Cache key

Every `CIT_Base` instance keeps its p-values in `self.pvalue_cache`, and with
`cache_dir=` also on disk, in one CSV file per dataset. The key has two parts:

- `self._get_array_hash(X, Y, Z)` hashes the *values* of the tested columns. It
  stays right when an algorithm replaces `self.data`, and it treats
  `(X, Y, Z)` and `(Y, X, Z)` as one test.
- A parameter string you build (`_cache_param` in the example). Put in it
  everything other than the data that changes the answer: the method name (the
  on-disk cache is filtered by it), every option, `min_samples`, the seed if the
  test is randomised, `self._oi_tag` (see below), and a version such as
  `CACHE_VERSION`. **Bump the version whenever a code change alters the p-values
  for the same options**, or an existing on-disk cache keeps returning the old
  ones.

The example writes each new result to the cache with
`self.save_incremental_cache(...)`, which does nothing without `cache_dir`.

### Seeds

`CIT_Base.__init__` takes `seed` (default 42). For a randomised test
(permutations, bootstrap, random features), draw from
`np.random.default_rng(self._test_seed(array_hash))`. `_test_seed` combines
`seed` and the test's array hash with a hash that is stable across processes,
so a p-value depends only on `seed` and the query, not on how many tests ran
before it. `seed=None` leaves the draws unseeded. `causal-ts -s SEED` passes its
seed to the test's `seed` parameter.

Because the cache treats `(X, Y)` and `(Y, X)` as one test, an asymmetric
computation (such as permuting only `X`) gets its answer from whichever
orientation is queried first. Call `self._canonical_query(X, Y, Z)` before
computing, as the example does: with `order_independent=True` it puts the query
in one canonical order, and otherwise it changes nothing.

### Options

Take options as named `__init__` parameters and pass the remaining
`**kwargs` on to `CIT_Base`. An unknown keyword argument makes the constructor
warn. If your class reads a key from `kwargs` itself after
`super().__init__`, list it in a `_kwargs_read_by_subclass` frozenset.

### From the command line

The CLI reads the registered CI-test names once, when `causalts.cli` is first
imported, and there is no entry point for CI tests (see
[Known limitations](#known-limitations)). To use a custom test from the command
line, run a small wrapper that imports your module before the CLI:

```{literalinclude} ../examples/extending/causal_ts_with_plugins.py
:language: python
```

```bash
python examples/extending/causal_ts_with_plugins.py -d cpu discover data.csv \
    --algorithm cdnots --ci-test rank-parcorr --max-lag 3
```

To try it on synthetic data, `causal-ts generate --dataset ex1` writes a
`data.csv` into a new `causal_ts_output/generate_<timestamp>/` folder (under the
`-o` output directory, `./causal_ts_output` by default). Pass that path to
`discover` in place of `data.csv`. The examples here use `--max-lag 3`
because ex1's true graph has an edge at lag 3; a smaller value cannot find it.

## An algorithm

An algorithm is a function decorated with `@register_algorithm("name")`. It is
called as `fn(df=..., ci_test=..., max_lag=..., **kwargs)`, so it must accept
those parameter names, and it returns a subclass of `CausalResult`.

```{literalinclude} ../examples/extending/my_algorithm.py
:language: python
```

### The result

A `CausalResult` subclass sets three attributes:

- `cg_tig`: an array of shape `(d, d, max_lag + 1)` where
  `cg_tig[cause, effect, lag] = 1` means `cause(t - lag) → effect(t)`. Rows are
  causes and columns are effects. Lag 0 holds contemporaneous edges; mark an
  edge whose direction you cannot tell in both directions
  (`cg_tig[i, j, 0] = cg_tig[j, i, 0] = 1`).
- `var_names`: the column names, in order.
- `_df`: the input data frame, used by the effect-estimation methods.

Plotting (`res.plot()`), `evaluate_graph`, the CLI's output files and the
effect-estimation methods then work on your result. Extra attributes (the
example keeps its p-values) are fine.

### The `ci_test` argument

`ci_test` is a CI-test instance, or `None`. The CLI always builds one (on
placeholder data) from `--ci-test`, so call `ci_test.set_data(array)` or assign
`ci_test.data` with the array you test on, and fall back to a default when it is
`None`, as the example does. A method that needs no CI test accepts the
argument and ignores it.

Use it in Python:

```python
import sys

sys.path.insert(0, "examples/extending")
import my_algorithm  # noqa: F401  registers "past-ci"

from causalts import discover_df
from causalts.algorithms import list_algorithms, run_algorithm
from causalts.synthetic_data.synthetic_datasets import load_dataset

df = load_dataset("ex1", seed=0, T=300)["df"]
print("past-ci" in list_algorithms())  # True
res = run_algorithm("past-ci", df=df, ci_test=None, max_lag=3)
res = discover_df(df, algorithm="past-ci", ci_test="parcorr", max_lag=3)
```

### Reaching the installed `causal-ts` command

`@register_algorithm` registers within the running Python process. The
`causal-ts` command is a separate process that never imports your code, so
package the algorithm and advertise it as an entry point in your package's
`pyproject.toml`:

```toml
[project.entry-points."causalts.algorithms"]
past-ci = "my_package.my_algorithm:run_past_ci"
```

After `pip install` of your package, `past-ci` is listed by `list_algorithms()`
and offered by `causal-ts discover --algorithm`, without an import on the
caller's side:

```bash
causal-ts -d cpu discover data.csv --algorithm past-ci --ci-test parcorr --max-lag 3
```

Listing reads only the entry-point names; your module is imported the first time
the algorithm runs. A plugin that fails to import is warned about and skipped, and
an entry point never replaces a built-in name.

On the command line a plugin receives only `df`, `ci_test` and `max_lag`.
Options such as `--alpha`, `--include-c` or `--max-degree` are not passed to it,
and `--validate` is refused for plugins. In Python, `discover_df` forwards extra
keyword arguments (`discover_df(df, "past-ci", alpha=0.01)` is refused because
`alpha` is one of its own options; pass algorithm options through
`run_algorithm(..., alpha=0.01)` instead).

## Benchmarking

Compare a new method with the built-ins on the same datasets and seeds, scored
against the known graph with `evaluate_graph`. Always include a trivial baseline:
here, thresholding the lagged correlations. A method that does not beat it is
not using the conditioning information.

```{literalinclude} ../examples/extending/benchmark.py
:language: python
```

```bash
python examples/extending/benchmark.py --datasets ex1 ex2 --seeds 0 1 2 --out results.csv
```

For each dataset and method it prints the mean and standard deviation across
seeds of precision, recall, F1 and SHD, and the mean run time. Each method runs
once untimed first, so one-time imports and compilation are not counted. Some
points to keep in mind:

- `evaluate_graph(est, truth)` takes two `[cause, effect, lag]` arrays of the
  same shape. Crop *both* to the `d = df.shape[1]` observed variables and the
  true lags first (`g[:d, :d, :L + 1]`): a nonstationary dataset's truth
  (`ex1_nonstationary`) adds a C node, and some built-ins append one to their
  estimate. Edges from C are then not scored. `causal-ts evaluate` scores
  differently: it keeps the truth's variables and zero-pads the estimate, so true
  C edges count as missed (and an estimated edge beyond the true lags counts as a
  false positive). Every method in the script is cropped the same way, so its
  ranking is fair, but its recall, F1 and SHD on C-node datasets are not
  comparable with numbers from the CLI.
  Besides the headline `Precision`, `TPR` (recall), `F1` and `SHD`, it reports
  lag-collapsed (`*_pair`), lag-0 (`*_lag0`, `*_lag0_adj`) and lagged-only
  (`*_lagpos`) scores. Use `*_lag0_adj` for methods that leave lag-0 edges
  unoriented.
- Use several seeds and report the spread, not one run. `load_dataset` lists
  the generators (`ex1` nonlinear, `ex2` linear, the `scale_free` /
  `erdos_renyi` topologies, and more); `causalts.synthetic_data` has the rest.
- Pass the same `alpha` to methods that take one, or compare at several.
  Defaults differ (CEDAR's is 0.01, CDNOTS's 0.05), so the script sets
  `ALPHA` explicitly. `discover_df` and the CLI do not forward `alpha` to a
  plugin algorithm; call `run_algorithm(..., alpha=...)` to set a plugin's own.

## Contributing a method upstream

If you would like to add your method to Causal-TS itself, open an issue first
(see [CONTRIBUTING.md](https://github.com/bloomberg/causal-ts/blob/main/CONTRIBUTING.md)),
then:

- [ ] **One canonical name.** Pick one short lowercase name (hyphenated, for
  example `rank-parcorr`) and use it everywhere: the registry key, the
  `--ci-test` / `--algorithm` choice, the docs heading and the CHANGELOG. Check
  that it does not clash with an existing name (`list_ci_tests()`,
  `list_algorithms()`).
- [ ] **Code** in `causalts/ci_tests/` or its own subpackage, registered lazily so
  that `import causalts` stays cheap: an entry in `_LAZY_REGISTRY`
  (`causalts/ci_tests/__init__.py`) or `_LAZY_ALGO_REGISTRY`
  (`causalts/algorithms/__init__.py`) instead of a decorator that has to be
  imported. Heavy optional dependencies go in an extra in `pyproject.toml`.
- [ ] **Tests** in `tests/test_<name>.py`: known dependence and independence,
  NaN and constant columns, an infinite value, the cache key (options and
  version), reproducibility for a fixed seed, and a small discovery run.
- [ ] **Docs**: a section and a table row in `docs/ci_tests.md` or
  `docs/algorithms.md`, with what the method assumes and when to prefer it, and
  the API page in `docs/api/`.
- [ ] **Benchmark** results from a script like the one above, in the pull
  request.
- [ ] **CHANGELOG**: one line under `## [Unreleased]` → `### Added`.

## Known limitations

- **The `CIT_Base` helpers a custom test needs are provisional.** Missing-value
  handling, the cache key and per-test seeds go through underscore-prefixed
  members (listed in the note under "A CI test"), which are not a
  public, versioned API yet.

- **No entry point for CI tests.** Only algorithms can be advertised to the
  installed `causal-ts` command. A custom CI test reaches the CLI only through
  a wrapper that registers it before importing `causalts.cli`, as shown above.
- **The CLI passes only `df`, `ci_test` and `max_lag` to a plugin algorithm.**
  There is no way to give a plugin its own options on the command line; read
  them from an environment variable or a config file of your own if needed.
  `--validate` is not available for plugins.
- **In-process algorithm registration can replace a built-in.**
  `register_algorithm` does not check for clashes, so registering, say,
  `"granger"` silently replaces the built-in for the rest of the process.
  (`register_ci_test` raises `ValueError` for a built-in name or alias unless
  you pass `override=True`; entry points cannot replace a built-in.)
- **A misleading warning for a decorated entry point.** If a module that uses
  `@register_algorithm` is also advertised as an entry point, importing it
  before the registry is first listed makes the entry-point scan warn that the
  name "clashes with a built-in name". The registered function still works.
- **Data reassignment.** Algorithms set `ci_test.data` directly rather than
  through `set_data`, so attributes derived from the data at construction
  (`sample_size`, `data_hash`, `_has_nan`) can be stale inside `__call__`.
