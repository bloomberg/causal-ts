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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/ci_backends.ipynb)

# %% [markdown]
# # NumPy vs torch backends
#
# causal-ts picks the array library a conditional-independence (CI) test runs on when you
# create it. On a plain install it uses NumPy on the CPU; with PyTorch and a CUDA GPU it can use
# torch on the GPU. This notebook shows how to:
#
# 1. let causal-ts choose, and see what it chose;
# 2. pin the backend yourself;
# 3. check how close the two backends are, and which is faster on your machine;
# 4. reproduce a randomised test, which needs the backend as well as the seed;
# 5. pass the test to a discovery run.
#
# PyTorch is optional. Everything runs after `pip install causalts`; the cells that compare
# against torch are skipped unless `pip install "causalts[torch]"` is installed.

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
# %matplotlib inline
import importlib.util
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

with warnings.catch_warnings():
    # tqdm warns in Jupyter when ipywidgets is missing; unrelated to this notebook.
    warnings.filterwarnings("ignore", message="IProgress not found.*")
    from causalts import run_cdnots
from causalts.ci_tests import create_ci_test, device_record
from causalts.synthetic_data.synthetic_datasets import ex1_nl

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"  # NumPy, torch, reference lines
ALPHA = 0.05

TORCH = importlib.util.find_spec("torch") is not None
print("PyTorch installed:", TORCH)
if not TORCH:
    print("The cells comparing against torch are skipped.")

bundle = ex1_nl(T=300)  # five nonlinear series with a known graph
df = bundle["df"]
data = df.to_numpy()
print(df.shape, list(df.columns))

# %% [markdown]
# ## 1. Let causal-ts choose
#
# `create_ci_test` takes the test's name and the data. Without `backend=`, it uses
# `backend="auto"`: NumPy on the CPU, torch when the test runs on a GPU. `ci.backend_name`
# says which one it picked.

# %%
ci = create_ci_test("kci", data)
print("backend:", ci.backend_name)

# Is column 0 independent of column 1, given column 2?
p_value, statistic = ci(0, 1, [2])
print(f"p-value: {p_value:.3f}")

# %% [markdown]
# A call returns the p-value and the test statistic. On this CPU the test runs on NumPy. On a
# machine with a CUDA GPU and PyTorch, the same line picks torch, with no change to your code.
#
# ## 2. Pin the backend
#
# Pass `backend="numpy"` or `backend="torch"` to choose it yourself: to compare speed on your
# hardware, or to match a run made on another machine. Deterministic tests such as KCI give
# close p-values on both; they differ only by floating-point rounding, so a decision can change
# only for a p-value right at the threshold.

# %%
ci_numpy = create_ci_test("kci", data, backend="numpy")
print(f"NumPy: p = {ci_numpy(0, 1, [2])[0]:.4f}")

if TORCH:
    ci_torch = create_ci_test("kci", data, backend="torch")
    print(f"torch: p = {ci_torch(0, 1, [2])[0]:.4f}")

# %% [markdown]
# ## 3. How close, and how fast
#
# The same check for the tests that use no random numbers, over ten queries with up to two
# conditioning variables. For each test, the table gives the largest difference between the
# backends' p-values, the number of decisions at α = 0.05 that differ, and the NumPy time
# divided by the torch time for the ten queries (below 1: NumPy is faster). The timing is from
# the machine running this notebook and changes with the CPU and the thread settings.

# %% stale_check={"timing_columns": ["NumPy time / torch time"]}
DETERMINISTIC = ["parcorr", "gcmi", "kci", "linsig", "cmiknn"]
rng = np.random.default_rng(0)
queries = []
for _ in range(10):
    x, y = rng.choice(5, 2, replace=False)
    rest = [v for v in range(5) if v not in (x, y)]
    z = sorted(rng.choice(rest, rng.integers(0, 3), replace=False).tolist())
    queries.append((int(x), int(y), z))


def p_values_and_seconds(name, backend):
    # A first call compiles any numba kernels; time a fresh test (results are cached).
    create_ci_test(name, data, backend=backend, seed=0)(*queries[0])
    ci = create_ci_test(name, data, backend=backend, seed=0)
    start = time.perf_counter()
    p = np.array([ci(x, y, z)[0] for x, y, z in queries])
    return p, time.perf_counter() - start


rows = []
if TORCH:
    for name in DETERMINISTIC:
        p_np, t_np = p_values_and_seconds(name, "numpy")
        p_t, t_t = p_values_and_seconds(name, "torch")
        dp = np.abs(p_np - p_t).max()  # rounding level shows as < 1e-12
        rows.append(
            {
                "test": name,
                "largest |Δp|": f"{dp:.1e}" if dp >= 1e-12 else "< 1e-12",
                "decisions that differ": int(((p_np < ALPHA) != (p_t < ALPHA)).sum()),
                "NumPy time / torch time": round(t_np / t_t, 2),
            }
        )
pd.DataFrame(rows).set_index("test") if rows else "skipped: needs PyTorch"

# %% [markdown]
# The backends agree to well below the precision any decision needs; KCI and LinSig differ the
# most, because they invert ill-conditioned matrices in single precision. At 300 rows a query
# takes milliseconds on either backend, so the speed column shows only that neither is far
# slower here. *Backends and devices* in the CI-test guide gives speeds measured at larger
# sizes, and why `"auto"` picks NumPy on the CPU.
#
# ## 4. Reproduce a randomised test
#
# Some tests draw random numbers: SplitKCI splits the series at random, RCoT draws random
# features and DFCIT permutes. A `seed` makes them repeatable, but NumPy and torch turn the
# same seed into different random numbers, so the same seed gives a different p-value on each
# backend. Neither backend's draw is the "right" one: on both, the p-value moves from seed to
# seed.

# %%
SEEDS = range(20)
backends = ["numpy", "torch"] if TORCH else ["numpy"]
pvals = {
    be: np.array(
        [
            create_ci_test("splitkci", data, backend=be, seed=s)(0, 1, [2])[0]
            for s in SEEDS
        ]
    )
    for be in backends
}
for be, p in pvals.items():
    print(
        f"{be:5s}  seed 0: p = {p[0]:.3f}   over {len(SEEDS)} seeds: "
        f"{p.min():.3f} to {p.max():.3f}, below {ALPHA} for {(p < ALPHA).sum()}"
    )

# %%
fig, ax = plt.subplots(figsize=(7, 2.6))
colors = {"numpy": BLUE, "torch": ORANGE}
for row, (be, p) in enumerate(pvals.items()):
    ax.scatter(p, np.full(len(p), row), s=28, color=colors[be], alpha=0.7)
    ax.annotate(
        "seed 0",
        (p[0], row),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8,
    )
ax.axvline(ALPHA, color=GRAY, lw=1, ls=":")
ax.text(ALPHA, len(pvals) - 0.45, f" α = {ALPHA}", color=GRAY, fontsize=8, va="top")
ax.set_yticks(range(len(pvals)), list(pvals))
ax.set_ylim(-0.6, len(pvals) - 0.4)
ax.set_xlim(0, 1)
ax.set_xlabel(f"SplitKCI p-value, one dot per seed ({len(SEEDS)} seeds)")
ax.set_title(
    "The p-value moves with the seed on both backends"
    if TORCH
    else "The p-value moves with the seed"
)
plt.tight_layout()
plt.show()

# %% [markdown]
# To reproduce a randomised result, keep the backend together with the seed.
# `device_record(ci)` returns what to save next to a result:

# %%
device_record(create_ci_test("splitkci", data, seed=0))

# %% [markdown]
# ## 5. Use the test in discovery
#
# A discovery algorithm takes the test object as it is, so the backend you chose carries
# through the whole run.

# %%
ci = create_ci_test("gcmi", data)
result = run_cdnots(df, ci, num_lags=bundle["max_lag"], include_C=False)
print("backend:", ci.backend_name)
print("edges found:", int(result.cg_tig.sum()))

# %% [markdown]
# ## Takeaways
#
# - Leave `backend` unset for normal work: causal-ts uses NumPy on the CPU and torch on a GPU.
# - Set `backend="numpy"` or `backend="torch"` to pin the implementation, to match a run from
#   another machine, or to compare speed on your hardware.
# - For randomised tests (SplitKCI, RCoT, DFCIT), record the backend with the seed:
#   `device_record(ci)` gives both.
#
# ## Limitations
#
# The checks run on the CPU, on one dataset of 300 rows, with ten queries per test. The timing
# is a single small measurement, not a benchmark: which backend is faster depends on the test,
# the data size, the machine and the thread settings.
#
# ## Where next
#
# - *Backends and devices* in the CI-test guide: devices, CUDA selection, thread settings and
#   measured speeds.
# - `ci_test_selection.ipynb`: which CI test to use for your data.
