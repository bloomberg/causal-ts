# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: py311
#     language: python
#     name: python3
# ---

# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/missing_values.ipynb)

# %% [markdown]
# # Missing data in causal discovery
#
# ## Overview
#
# Missing values are not just a preprocessing detail. In a lagged conditional-independence (CI) query, one missing observation can remove several embedded rows. A deterministic fill avoids that deletion, but then treats a model prediction as if it were observed—creating false precision and, in some settings, false edges.
#
# **Terms.**
# - **MCAR** (missing completely at random): whether a value is missing is unrelated to any value in the data, as when a sensor drops readings at random.
# - **MAR** (missing at random): missingness may depend on *observed* values, for example an illiquid bond trades more often after large moves in an always-observed benchmark.
# - **MNAR** (missing not at random): missingness depends on the missing value itself, for example large readings are the ones that get lost. No method here handles MNAR reliably.
# - **Complete case** (`impute="pairwise_complete"`): each CI test uses only the rows where its own variables are all observed (test-wise complete-case deletion: the rows kept differ from query to query).
#
# > **Summary**
# >
# > - **Scattered gaps, about 10% or less:** per-test complete case. It invents no values, loses little information here, and is several times cheaper than MI.
# > - **Heavy missingness (30% or more), long gap blocks, or deep lags:** Bayesian-VAR multiple imputation (`impute="mi"`). Lagged deletion discards many rows in this regime and MI recovers them. In the CDNOTS and PCMCI+ (tigramite) release benchmark (40–60% missing, 50 seeds per setting) MI beat complete case in 79 of 80 settings (Section 3); CDNOTS+ was benchmarked separately.
# > - **Nonlinear CI tests:** pooled-p-value MI is experimental. When the gaps concentrate where the conditioning variable is rarely observed, no imputer is reliable (Section 4); keep complete case there and use MI as a sensitivity check.
# > - **Deterministic single fills** (VAR-EM, causal iterative): only when an algorithm needs a complete array. They treat predictions as observations.
#
# The sections cover modest MCAR gaps, heavier missingness where MI recovers information, a nonlinear MAR case where a misspecified imputer fails, and the imputed copies themselves.
#
# **Scope.** Every example is synthetic and uses fixed seeds. Their numbers are auditable illustrations, not a ranking; the broader evidence is the release-benchmark summary in Section 3.

# %% [markdown]
# ## Example: a point fill and multiple imputation
#
# ![Synthetic illiquid-bond series: observed trades, a forward fill, and the pointwise 90% range of the imputed copies](../docs/_static/img/missing-values-hero.png)
#
# *A deterministic fill supplies one path. Multiple imputation supplies a set of draws whose width changes with the information around each gap. Section 5.2 checks how often that pointwise range covers the hidden truth in this synthetic bond example.*

# %% [markdown]
# ## Choose a strategy
#
# | Situation | `impute=` | Recommendation |
# |---|---|---|
# | Scattered gaps (about 10% or less) and each CI query keeps enough rows | `"pairwise_complete"` | Each CI test drops only the rows where its own `X`, `Y` or `Z` is missing. No values are invented; here it matches MI at a fraction of the cost. |
# | Heavy missingness (30% or more), long blocks or deep lags, and a stationary VAR is a credible imputation model | `"mi"` | **Recommended in this regime.** Draws `m` Bayesian-VAR completions and pools every CI query, so the uncertainty in the gaps is carried into each test. Several to tens of times slower than complete case. |
# | In between (10–30%) | either | Not covered by the benchmark. Complete case if most queries keep enough rows; MI when many lags or gap blocks shrink them. |
# | The CI test is nonlinear | `"mi"` with a supported nonlinear test | Experimental. Helped at heavy missingness in the benchmark, but pooling cannot repair a misspecified imputer or weak overlap (Section 4). |
# | An algorithm requires a complete array | `"var_em"` | Compatibility option only. One deterministic fill, no imputation uncertainty. |
# | Graph-guided deterministic refinement in CDNOTS / CDNOTS+ | `"causal_iterative"` | Exploratory only; not recommended for discovery. |
#
# For CDNOTS and CEDAR, `impute=None` currently aliases per-test complete case. Use the explicit string in reusable code; the PCMCI wrappers require an explicit missing-data option when NaNs are present.
#
#
# ### Quick start
#
# ```python
# # Light, scattered gaps: per-test complete case
# result = run_cdnots(
#     df=df_with_gaps,
#     indep_test=ParCorr(data=np.zeros((2, 2))),
#     num_lags=3,
#     impute="pairwise_complete",
# )
#
# # Heavy missingness, long blocks or deep lags: multiple imputation
# result = run_cdnots(
#     df=df_with_gaps,
#     indep_test=ParCorr(data=np.zeros((2, 2))),
#     num_lags=3,
#     impute="mi",
#     impute_kwargs={"m": 10, "seed": 0},
# )
#
# print(result.impute_info)       # resolved model, pooling rule, and settings
# print(result.untested_queries)  # queries that never had enough usable data
# ```
#

# %% [markdown]
# ## Setup
#
# The same two synthetic systems are reused throughout: a six-variable linear VAR and a nonlinear Hénon chain. Long helper cells are tagged `hide-input` so documentation builds can collapse simulation plumbing without sacrificing reproducibility.
#

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
import warnings

warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm notice

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import causalts.plotting as tp

plt.rcParams["figure.dpi"] = 110
from causalts import run_cdnots, run_cdnots_plus
from causalts.ci_tests import RAFTCI, ParCorr
from causalts.ci_tests.mi_pooled import ExperimentalMIPoolingWarning
from causalts.synthetic_data.synthetic_datasets import ex2, henon_chain
from causalts.utils import evaluate_graph

T_SMALL, T_LARGE = 200, 500

res_ex2_small  = ex2(seed=42, T=T_SMALL)
res_ex2_large  = ex2(seed=42, T=T_LARGE)
res_hc_small   = henon_chain(seed=42, T=T_SMALL)
res_hc_large   = henon_chain(seed=42, T=T_LARGE)

for res, t in [
    (res_ex2_small, "T=200"), (res_ex2_large, "T=500"),
    (res_hc_small,  "T=200"), (res_hc_large,  "T=500"),
]:
    print(f"{res['name']} {t}: d={res['df'].shape[1]}, T={len(res['df'])}, max_lag={res['max_lag']}")


# %% jupyter={"source_hidden": true}
def introduce_nan(df, frac=0.10, seed=99):
    rng = np.random.default_rng(seed)
    arr = df.values.copy()
    mask = rng.random(arr.shape) < frac
    arr[mask] = np.nan
    return pd.DataFrame(arr, columns=df.columns), mask.sum()

_NAN_STRATEGIES = [
    ("Complete case", "pairwise_complete", {}),
    ("MI (m=10)",     "mi",               {"m": 10, "seed": 0}),
    ("VAR-EM",    "var_em",           {"p": 1}),
    ("Causal It", "causal_iterative", {"n_iter": 2}),
]
STRAT_COLS   = ["clean", "Complete case", "MI (m=10)", "VAR-EM", "Causal It"]
STRAT_LABELS = STRAT_COLS
METHODS      = ["cdnots+", "cdnots"]

warnings.warn(
    "MI with RaFT pools p-values by D2, which is experimental "
    "(ExperimentalMIPoolingWarning); repeats are silenced in this notebook.",
    ExperimentalMIPoolingWarning,
)


def run_scenario(df_clean, df_nan, max_lag, make_ci, alpha=0.01):
    """Run both cdnots+ and cdnots for all strategies. make_ci() returns a fresh CI test."""
    out = {}
    for method, runner in [("cdnots+", run_cdnots_plus), ("cdnots", run_cdnots)]:
        out[method] = {}
        out[method]["clean"] = runner(
            df=df_clean, indep_test=make_ci(), num_lags=max_lag,
            include_C=False, alpha=alpha,
        ).cg_tig
        for label, impute, ikw in _NAN_STRATEGIES:
            with warnings.catch_warnings():
                # nonlinear tests pool p-values (D2, experimental): warned once below
                warnings.simplefilter("ignore", ExperimentalMIPoolingWarning)
                out[method][label] = runner(
                    df=df_nan, indep_test=make_ci(), num_lags=max_lag,
                    include_C=False, alpha=alpha,
                    impute=impute, impute_kwargs=ikw,
                ).cg_tig
    return out


def scores(graph, true_graph):
    """F1 and SHD of a discovered graph."""
    return evaluate_graph(graph, true_graph)


def plot_scenario(key, scenarios, figsize=(26, 9)):
    sc        = scenarios[key]
    true_g    = sc["true_graph"]
    var_names = sc["var_names"]
    n_cols    = 1 + len(STRAT_LABELS)

    fig, axes = plt.subplots(len(METHODS), n_cols, figsize=figsize)
    fig.suptitle(key, fontsize=15, fontweight="bold")

    _, _, pos = tp.plot_graph(
        graph=true_g, var_names=var_names,
        arrow_linewidth=3, show_colorbar=False, show_self_loops=True,
        fig_ax=(fig, axes[0, 0]), return_pos=True,
    )
    axes[0, 0].set_title("True Graph", fontsize=11)

    for row_idx, method in enumerate(METHODS):
        if row_idx > 0:
            tp.plot_graph(
                graph=true_g, var_names=var_names, node_pos=pos,
                arrow_linewidth=3, show_colorbar=False, show_self_loops=True,
                fig_ax=(fig, axes[row_idx, 0]),
            )
            axes[row_idx, 0].set_title("True Graph", fontsize=11)

        for col_idx, label in enumerate(STRAT_LABELS, start=1):
            g = sc["results"][method][label]
            ax = axes[row_idx, col_idx]
            m = evaluate_graph(g, true_g)
            tp.compare_graphs(
                graph_true=true_g, graph_discovered=g,
                var_names=var_names, node_pos=pos,
                arrow_linewidth=3, legend_loc=None, show_self_loops=True,
                show_legend=(row_idx == 0 and col_idx == 1),
                fig_ax=(fig, axes[row_idx, col_idx]),
            )
            axes[row_idx, col_idx].set_title(
                f"{label}\nF1={m['F1']:.3f}, SHD={m['SHD']}", fontsize=10
            )

        axes[row_idx, 0].set_ylabel(method, fontsize=13, fontweight="bold", labelpad=10)

    plt.tight_layout()
    plt.show()


# %% [markdown]
# ## 1. Linear VAR with 10% random gaps
#
# **Question.** Does filling or imputing the data improve discovery when only about 10% of entries are missing completely at random and the CI test matches the data-generating process?
#
# **Design.** Six-variable linear VAR, `max_lag=3`, `T ∈ {200, 500}`, CDNOTS and CDNOTS+, `ParCorr`, and `alpha=0.01`. Each entry is removed independently with probability 0.10. `ParCorr` is the matched linear CI test in this example.
#
# Treatments: the clean series (reference), complete case, Bayesian-VAR multiple imputation (`m=10`), and the two deterministic fills VAR-EM and causal iterative.
#

# %%
def make_parcorr():
    return ParCorr(data=np.zeros((2, 2)))


scenarios_ex2 = {}
for t_label, res in [("T=200", res_ex2_small), ("T=500", res_ex2_large)]:
    df_clean = res["df"]
    df_nan, n_missing = introduce_nan(df_clean)
    key = f"{res['name']} {t_label}"
    print(
        f"Running {key}  "
        f"({n_missing}/{df_clean.size} NaN = {100 * n_missing / df_clean.size:.1f}%)"
    )
    scenarios_ex2[key] = {
        "results": run_scenario(df_clean, df_nan, res["max_lag"], make_parcorr),
        "true_graph": res["ground_truth"],
        "var_names": res["df"].columns.tolist(),
    }

rows = []
for key, scenario in scenarios_ex2.items():
    true_graph = scenario["true_graph"]
    for strategy in STRAT_COLS:
        plus = scores(scenario["results"]["cdnots+"][strategy], true_graph)
        base = scores(scenario["results"]["cdnots"][strategy], true_graph)
        rows.append(
            {
                "dataset": key,
                "strategy": strategy,
                "CDNOTS+ F1": plus["F1"],
                "CDNOTS+ SHD": plus["SHD"],
                "CDNOTS F1": base["F1"],
                "CDNOTS SHD": base["SHD"],
            }
        )

linear_summary = pd.DataFrame(rows).set_index(["dataset", "strategy"])
linear_summary.round(3)


# %% [markdown]
# ### Results
#
# Complete case and MI both reproduce the clean-data result at both sample sizes for both algorithms: with about 10% random gaps there is little for MI to recover. The deterministic fills do not help CDNOTS+: at `T=500` its F1 falls from `0.952` to `0.870` with VAR-EM and to `0.833` with causal iterative.
#
# CDNOTS scores F1 `0.842`, SHD `3` under every treatment, clean data included, so its errors are not caused by the gaps. It misses the lag-1 link `X2 → X5` and the lag-1 self-links of `X3` and `X4`, shown as red loops in the figure below.
#
# Here the missingness is modest and each query keeps enough rows, so deletion is enough. That does not carry over to heavy missingness, long gap blocks or high lag orders (Section 3).

# %% [markdown]
# #### Discovered graphs at `T=500`
#
# Green edges are correct, orange edges are spurious, and red edges are missed. Loops are lagged self-links (`X(t-k) → X(t)`), labelled with their lags; the SHD counts them too, so a missed or extra loop explains SHD that the cross-variable arrows alone do not. The table above carries both sample sizes; the figure keeps only the more informative `T=500` case.
#

# %%
plot_scenario("6-Node Linear VAR T=500", scenarios_ex2)


# %% [markdown]
# ## 2. Nonlinear Hénon chain with 10% random gaps
#
# **Question.** On nonlinear dynamics, how much does the missing-data strategy matter compared with the choice of CI test?
#
# **Design.** Five-variable Hénon chain, `max_lag=2`, `T ∈ {200, 500}`, and about 10% MCAR missingness. We compare linear `ParCorr` with `RAFTCI` (RaFT), a nonlinear random-feature CI test, under the same treatments. MI with RaFT pools p-values by D2 and is experimental.
#
# This is a stress test, not an imputer ranking.
#

# %% tags=["long-running"]
def make_raft():
    return RAFTCI(data=np.zeros((2, 2)))


hc_name = res_hc_small["name"]  # "Hénon Chain"

scenarios_hc = {}
for t_label, res in [("T=200", res_hc_small), ("T=500", res_hc_large)]:
    df_clean   = res["df"]
    df_nan, _  = introduce_nan(df_clean)
    max_lag    = res["max_lag"]
    true_graph = res["ground_truth"]
    var_names  = res["df"].columns.tolist()

    for ci_name, make_ci in [("ParCorr", make_parcorr), ("RaFT", make_raft)]:
        key = f"{hc_name} {t_label} {ci_name}"
        print(f"Running {key} ...")
        scenarios_hc[key] = dict(
            results    = run_scenario(df_clean, df_nan, max_lag, make_ci),
            true_graph = true_graph,
            var_names  = var_names,
        )

print("\nDone.")

# %%
rows = []
for t_label in ["T=200", "T=500"]:
    key_pc = f"{hc_name} {t_label} ParCorr"
    key_sk = f"{hc_name} {t_label} RaFT"
    true_graph = scenarios_hc[key_pc]["true_graph"]

    for method in METHODS:
        for strategy in STRAT_COLS:
            pc = scores(
                scenarios_hc[key_pc]["results"][method][strategy], true_graph
            )
            sk = scores(
                scenarios_hc[key_sk]["results"][method][strategy], true_graph
            )
            rows.append(
                {
                    "sample": t_label,
                    "method": method.upper(),
                    "strategy": strategy,
                    "ParCorr F1": pc["F1"],
                    "ParCorr SHD": pc["SHD"],
                    "RaFT F1": sk["F1"],
                    "RaFT SHD": sk["SHD"],
                }
            )

nonlinear_summary = pd.DataFrame(rows).set_index(["sample", "method", "strategy"])
nonlinear_summary.round(3)


# %% [markdown]
# ### Results
#
# With 16 true edges and one seed, one or two edges move F1 by roughly `0.05–0.10`, so read the rows as single runs, not a ranking.
#
# - **The CI test matters most.** On clean data RaFT beats ParCorr in every row: CDNOTS `0.741` vs `0.500` at `T=200` and `0.867` vs `0.560` at `T=500`; CDNOTS+ `0.968` vs `0.571` at `T=500`. No missing-data treatment makes ParCorr suitable for these dynamics.
# - **MI is mixed here.** With RaFT, MI is lower than complete case for CDNOTS (`0.667` vs `0.741` at `T=200`, `0.750` vs `0.857` at `T=500`), roughly ties for CDNOTS+ at `T=200` (`0.720` vs `0.741`) and is higher for CDNOTS+ at `T=500` (`0.812` vs `0.741`). The linear VAR imputer is misspecified for Hénon dynamics and 10% random gaps leave little to recover, in line with the ties or small losses the benchmark found for nonlinear MI at low missing rates.
# - **VAR-EM scores highest at `T=200`** (up to `0.828`, above the clean-data result). That is single-run noise, not a reason to use a deterministic fill: Section 4 and the calibration checks show how single fills create false positives.
# - **CDNOTS+ with RaFT loses most from the gaps at `T=500`** (`0.968` clean, `0.741–0.812` under every treatment).

# %% [markdown]
# #### Discovered graphs at `T=500` with RaFT
#
# The table above contains both sample sizes and both CI tests. The figure isolates the nonlinear CI test at the larger sample size.
#

# %%
plot_scenario(f"{hc_name} T=500 RaFT", scenarios_hc)


# %% [markdown]
# ## 3. Multiple imputation at 10% and 30% missingness
#
# **Question.** Does uncertainty-aware MI help once missingness is high enough that complete-case lagged queries lose substantial information?
#
# **Design.** The same six-variable linear VAR at `T=500`, now with 10% and 30% MCAR missingness over five independent masks. We compare per-test complete case, Bayesian-VAR MI with `m=10`, and VAR-EM under CDNOTS + `ParCorr`.
#
# `lag-0 FP` counts spurious contemporaneous edges; the true graph has none.
#

# %% tags=["long-running"]
import time

res = res_ex2_large
true_g, max_lag = res["ground_truth"], res["max_lag"]
strategies = [
    ("Complete case", "pairwise_complete", None),
    ("MI (m=10)", "mi", {"m": 10, "seed": 0}),
    ("VAR-EM", "var_em", {"p": 1}),
]

rows = []
for frac in (0.10, 0.30):
    for label, impute, impute_kwargs in strategies:
        f1, shd, lag0_fp, seconds = [], [], [], []
        for mask_seed in range(5):
            df_nan, _ = introduce_nan(res["df"], frac=frac, seed=mask_seed)
            start = time.time()
            graph = run_cdnots(
                df=df_nan,
                indep_test=make_parcorr(),
                num_lags=max_lag,
                include_C=False,
                alpha=0.01,
                impute=impute,
                impute_kwargs=impute_kwargs,
            ).cg_tig
            seconds.append(time.time() - start)

            metrics = evaluate_graph(graph, true_g)
            f1.append(metrics["F1"])
            shd.append(metrics["SHD"])
            off_diagonal = ~np.eye(graph.shape[0], dtype=bool)
            lag0_fp.append(
                int(
                    (
                        (graph[:, :, 0] != 0)
                        & (true_g[:, :, 0] == 0)
                        & off_diagonal
                    ).sum()
                )
            )

        rows.append(
            {
                "missing": f"{frac:.0%}",
                "strategy": label,
                "F1": np.mean(f1),
                "SHD": np.mean(shd),
                "lag-0 FP": np.mean(lag0_fp),
                "seconds": np.mean(seconds),
            }
        )

mi_summary = pd.DataFrame(rows).set_index(["missing", "strategy"])
mi_summary.round(3)


# %% [markdown]
# ### Results
#
# At 10% missingness, the three strategies are within roughly one edge of one another. At 30%, MI raises mean F1 from `0.755` to `0.825` and lowers mean SHD from `4.4` to `3.4`, without adding a lag-0 false positive in these runs.
#
# The gain is not free: MI takes about `0.8 s` here, versus `0.2 s` for complete case. This is five masks on one dataset, so treat it as an illustration of the regime where MI can help—not as a performance benchmark.
#

# %% [markdown]
# ### Release benchmark (CDNOTS and PCMCI+)
#
# The five masks above illustrate the effect on one dataset. Before release, the shipped code path was run on 80 settings: linear, mixed and nonlinear systems with `d ∈ {5, 10}`; 40% and 60% MCAR, 60% MAR and 60% block gaps; CDNOTS and tigramite's PCMCI+ with ParCorr, RaFT or RCoT; 50 seeds each. The numbers below are for those two algorithms only; CDNOTS+ (with its reduced conditioning sets) was validated in a separate pre-registered check.
#
# - MI had significantly higher F1 than complete case in **79 of 80** settings and significantly lower F1 in none.
# - The cleanest comparison is CDNOTS where complete case almost never ran out of rows: there MI gained **+0.02 to +0.12 F1**, larger on linear data than on nonlinear data.
# - The much larger PCMCI+ gaps (up to +0.57) partly reflect complete case being unable to test many queries; an untestable query keeps its edge, which adds false positives.
# - With RCoT, MI sometimes scored above the full-data F1. That suggests D2 pooling rejects somewhat too often, one reason nonlinear MI stays experimental.
# - 10–30% missing was not part of this run. Earlier runs at low rates gave ties or small losses for MI, consistent with the 10% rows above.

# %% [markdown]
# ## 4. Nonlinear CI tests with multiple imputation
#
# For supported nonlinear CI tests, `MIPooledCIT` combines the `m` per-copy p-values. `pooling="auto"` selects D2 (Li, Meng, Raghunathan & Rubin, 1991) and emits `ExperimentalMIPoolingWarning`; `pooling="licht_rubin"` is available as a sensitivity check. Neither rule has a general validity theorem for arbitrary nonlinear, serially dependent CI statistics.
#
# The next cell is a deliberate failure case:
#
# - the null `x ⫫ y | z` is true;
# - `x` and `y` depend nonlinearly on `z`;
# - about 40% of `z` is missing under MAR, more often when observed `x` is high;
# - the imputer is a linear VAR, so its conditional model is misspecified;
# - RCoT is evaluated with no gaps, complete-case deletion, and MI + D2.
#
# Because selection depends on the tested variable `x` in this constructed null, complete-case deletion preserves the query structure here. That is not a blanket claim about MAR deletion.
#

# %% tags=["long-running"]
import warnings

from causalts.ci_tests import RCoT
from causalts.ci_tests.mi_pooled import MIPooledCIT
from causalts.imputation import mi_impute


def ar1(rng, T, phi=0.5, scale=1.0):
    e = rng.standard_normal(T) * scale
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    return x


T, R, m = 500, 100, 10
reject = {"no gaps (reference)": 0, "complete case": 0, "MI (VAR imputer, D2)": 0}

for r in range(R):
    rng = np.random.default_rng(r)
    z = ar1(rng, T)
    x = np.tanh(2 * z) + 0.5 * ar1(rng, T)
    y = 0.6 * (z**2 - 1) + 0.5 * ar1(rng, T)  # x _||_ y | z holds
    full = np.column_stack([x, y, z])

    reject["no gaps (reference)"] += RCoT(full, device="cpu")(0, 1, [2])[0] < 0.05

    observed = full.copy()
    sx = (x - x.mean()) / x.std()
    p_missing = 1 / (1 + np.exp(-(-0.9 + 2 * sx)))
    observed[rng.random(T) < p_missing, 2] = np.nan

    gap = np.isnan(observed[:, 2])
    p_complete_case = RCoT(observed[~gap], device="cpu")(0, 1, [2])[0]
    reject["complete case"] += p_complete_case < 0.05

    # Suppress repeated experimental warnings only inside this Monte Carlo loop.
    # The warning and its implication are stated explicitly above.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        copies = mi_impute(pd.DataFrame(observed), m=m, seed=r, n_lags=2)
        test = MIPooledCIT(RCoT(np.zeros((10, 3)), device="cpu"), m=m)
        test.set_mi_data(observed, [copy.to_numpy() for copy in copies])
        reject["MI (VAR imputer, D2)"] += test(0, 1, [2])[0] < 0.05

print(f"RCoT rejection rate of a true x _||_ y | z at 5% ({R} draws):")
for label, count in reject.items():
    print(f"  {label:22s} {count / R:.2f}")


# %% [markdown]
# ### Results
#
# At a nominal 5% level, RCoT rejects the true null in `7%` of complete data sets and `9%` after complete-case deletion, but in `65%` after linear-VAR imputation and D2 pooling.
#
# The pooling procedure is not the source of the missing information: it combines the answers it is given. The failure begins earlier, when the linear imputer supplies the wrong conditional distribution for the missing `z` values. The `0.07` and `0.09` baselines also show that RCoT is slightly above nominal in this autocorrelated design, but that does not explain the jump to `0.65`.
#
# **Use nonlinear MI as a sensitivity analysis, not a default.** Compare pooling rules, examine overlap, and keep weak-overlap MAR and MNAR outside the supported claim. The standalone spline imputer explored later can fit this particular nonlinear shape, but it is not enabled for discovery because its contemporaneous terms can create spurious lag-0 edges.
#

# %% [markdown]
# ## 5. Imputation bands
#
# `mi_impute` returns stochastic completed data sets. Their spread is useful for checking what the imputation model is uncertain about before those copies are used inside discovery.
#
# - `mi_bands(copies, q=(0.05, 0.95), observed=df)` returns the copy-wise mean and pointwise quantiles. Observed cells are exact and have zero width.
# - The band is **model-conditional and pointwise**. It is not a simultaneous confidence band over an entire missing block.
# - With only `m=10`, extreme quantiles are dominated by a few copies. The examples use `M=50` for more informative 5% and 95% summaries; that is not an MCMC convergence diagnostic.
# - Because the examples are synthetic, the hidden truth is known and empirical coverage can be checked. Real data do not provide that validation.
#
# A mean fill is useful for plotting, not for CI-based discovery: collapsing the copies discards the uncertainty that MI was introduced to preserve.
#

# %% jupyter={"source_hidden": true} tags=["hide-input"]
from causalts.imputation import mi_bands, mi_impute, var_em_impute
from causalts.plotting import plot_imputation

plt.rcParams["figure.dpi"] = 150
M = 50  # illustrative tail resolution; not a convergence guarantee


def mask(rng, df, col, rate, mech, driver="x"):
    # MCAR: every cell missing with probability `rate`. MAR: the chance of
    # a gap rises with the observed `driver` (logistic, slope 2 on its
    # standardised value), with the mean rate equal to `rate`.
    obs = df.copy()
    if mech == "MCAR":
        p = np.full(len(df), rate)
    else:
        s = ((df[driver] - df[driver].mean()) / df[driver].std()).to_numpy()
        lo, hi = -10.0, 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if (1 / (1 + np.exp(-(mid + 2 * s)))).mean() < rate else (lo, mid)
        p = 1 / (1 + np.exp(-(mid + 2 * s)))
    obs.loc[rng.random(len(df)) < p, col] = np.nan
    return obs


def inside_band(truth, obs, copies, col):
    # per missing cell of `col`: (true value inside the 90% band, gap length)
    gap = obs[col].isna().to_numpy()
    _, lo, hi = mi_bands(copies)
    t = truth[col].to_numpy()
    inside = (t >= lo[col].to_numpy()) & (t <= hi[col].to_numpy())
    run = np.zeros(len(gap), dtype=int)  # length of the gap containing each cell
    i = 0
    while i < len(gap):
        if gap[i]:
            j = i
            while j < len(gap) and gap[j]:
                j += 1
            run[i:j] = j - i
            i = j
        else:
            i += 1
    return inside[gap], run[gap]


def coverage(truth, obs, copies, col):
    # share of the true values at the gaps of `col` inside the 90% band
    return float(inside_band(truth, obs, copies, col)[0].mean())


# %% [markdown]
# ### 5.1 Linear system
#
# Three variables follow a VAR(1): `z` is AR(1), while `x` and `y` depend linearly on `z` and have AR(1) noise. Gaps are placed in `z`, either completely at random (MCAR) or more often when observed `x` is high (MAR). We use four simulated series per condition, `T=400`, and `M=50` copies.
#
# Here the default `model="var"` is matched to the generator, so this is a calibration check rather than a robustness test.
#

# %% tags=["long-running"]
def linear_system(rng, T=400):
    z = ar1(rng, T, 0.7)
    x = 0.8 * z + ar1(rng, T, 0.5, 0.6)
    y = 0.5 * z + 0.4 * x + ar1(rng, T, 0.5, 0.6)
    return pd.DataFrame({"x": x, "y": y, "z": z})


rows, cells_a, example = [], [], None
for mech in ("MCAR", "MAR"):
    for rate in (0.2, 0.4):
        for rep in range(4):
            rng = np.random.default_rng([rep, int(rate * 10), mech == "MAR"])
            truth = linear_system(rng)
            obs = mask(rng, truth, "z", rate, mech)
            copies = mi_impute(obs, m=M, seed=rep, n_lags=2)
            ins, run = inside_band(truth, obs, copies, "z")
            rows.append((mech, rate, ins.mean()))
            cells_a += [(i, r) for i, r in zip(ins, run)]
            if (mech, rate, rep) == ("MAR", 0.4, 0):
                example = (truth, obs, copies)

cov_a = pd.DataFrame(rows, columns=["mechanism", "missing", "coverage"])
cov_a.groupby(["mechanism", "missing"]).coverage.agg(["mean", "min", "max"]).round(3)

# %%
# coverage by the length of the gap a cell sits in (all mechanisms and rates)
by_len = pd.DataFrame(cells_a, columns=["inside", "gap length"])
by_len["gap length"] = pd.cut(by_len["gap length"], [0, 1, 2, 4, 1000],
                              labels=["1", "2", "3-4", "5+"])
by_len.groupby("gap length", observed=True).inside.agg(["mean", "size"]).round(3)

# %%
truth, obs, copies = example
w = slice(0, 150)
fig, ax = plt.subplots(figsize=(9, 2.4))
plot_imputation(obs.iloc[w], [c.iloc[w] for c in copies],
                true_values=truth.iloc[w], cols=["z"], ax=[ax])
ax.set_title("MAR 40%", fontsize=9, loc="left")
fig.tight_layout()

# %% [markdown]
# Across the four conditions, mean coverage ranges from `0.885` to `0.918`; the per-series minima and maxima range from `0.860` to `0.946`. Coverage by the length of the containing gap ranges from `0.871` to `0.930`.
#
# Those differences are small relative to the design: only four series are used per condition, and cells within one series are strongly dependent. The appropriate conclusion is that coverage is near the nominal 90% under this matched model, not that one missingness rate or gap length is better.
#

# %% [markdown]
# ### 5.2 Illiquid bond (MAR gaps)
#
# A liquid benchmark yield change is observed every day. An illiquid bond tracks the benchmark but is observed only on trade days, and trades are more likely after large benchmark moves. Missingness is therefore MAR: whether the bond is observed depends on an observed variable.
#
# Forward fill and VAR-EM each return one value per missing day. MI should do something different: widen its band as the time since the nearest trade grows.
#

# %% tags=["long-running"]
rng = np.random.default_rng(7)
T = 500
calm = np.zeros(T, dtype=bool)
state = True
for t in range(T):  # persistent volatility regimes
    if rng.random() < 0.03:
        state = not state
    calm[t] = state
vol = np.where(calm, 0.4, 1.5)
bench = vol * rng.standard_normal(T)  # benchmark yield change, always observed
bond = np.zeros(T)
for t in range(1, T):
    bond[t] = 0.95 * bond[t - 1] + 0.8 * bench[t] + 0.3 * vol[t] * rng.standard_normal()
truth_b = pd.DataFrame({"bench": bench, "bond": bond})

s = np.abs(bench) / np.abs(bench).std()
p_trade = 1 / (1 + np.exp(-(-1.6 + 2.0 * s)))
obs_b = truth_b.copy()
obs_b.loc[rng.random(T) >= p_trade, "bond"] = np.nan
print(f"bond observed on {obs_b['bond'].notna().mean():.0%} of days; "
      f"{obs_b['bond'][calm].notna().mean():.0%} in calm regimes, "
      f"{obs_b['bond'][~calm].notna().mean():.0%} in turbulent ones")

copies_b = mi_impute(obs_b, m=M, seed=0, n_lags=2)
fill_b, lo_b, hi_b = mi_bands(copies_b)
ffill_b = obs_b["bond"].ffill().bfill()
varem_b = var_em_impute(obs_b, p=2)["bond"]

# summary by distance to the nearest trade
gap = obs_b["bond"].isna().to_numpy()
idx = np.arange(T)
seen = idx[~gap]
dist = np.abs(idx[:, None] - seen[None, :]).min(axis=1)
t_b = truth_b["bond"].to_numpy()
inside = (t_b >= lo_b["bond"].to_numpy()) & (t_b <= hi_b["bond"].to_numpy())
tab_b = pd.DataFrame({
    "days to nearest trade": pd.cut(dist, [0, 1, 2, 4, 100], labels=["1", "2", "3-4", "5+"]),
    "MI band width": (hi_b - lo_b)["bond"].to_numpy(),
    "MI coverage": inside,
    "|ffill error|": np.abs(ffill_b.to_numpy() - t_b),
    "|VAR-EM error|": np.abs(varem_b.to_numpy() - t_b),
})[gap]
summary_b = tab_b.groupby("days to nearest trade", observed=True).agg(
    cells=("MI coverage", "size"),
    band_width=("MI band width", "mean"),
    coverage=("MI coverage", "mean"),
    ffill_err=("|ffill error|", "mean"),
    varem_err=("|VAR-EM error|", "mean"),
).round(2)
print(f"MI 90% band coverage over all gaps: {inside[gap].mean():.3f}")
ins_b, run_b = inside_band(truth_b, obs_b, copies_b, "bond")
print("coverage by gap length:",
      pd.Series(ins_b).groupby(pd.cut(run_b, [0, 1, 2, 4, 1000],
                                      labels=["1", "2", "3-4", "5+"]),
                               observed=True).agg(["mean", "size"]).round(2).to_dict("index"))
summary_b

# %%
w = slice(150, 330)
fig, ax = plt.subplots(figsize=(9, 2.6))
plot_imputation(obs_b.iloc[w], [c.iloc[w] for c in copies_b],
                true_values=truth_b.iloc[w], cols=["bond"], ax=[ax])
ax.plot(obs_b.index[w], ffill_b.iloc[w], color="0.5", lw=0.8, ls="--", label="forward fill")
ax.fill_between(obs_b.index[w], ax.get_ylim()[0], ax.get_ylim()[1], where=calm[w],
                color="0.9", zorder=0, label="calm regime")
ax.legend(loc="upper right", fontsize=7, ncol=6, frameon=False)
fig.tight_layout()

# %% [markdown]
# The 90% MI band covers `94.1%` of missing bond values in this simulation, so it is conservative overall. Its average width increases from `1.39` next to a trade to `2.35` at five days or more, although that last bin contains only eight cells.
#
# Forward-fill error grows from `0.54` to `1.20` with distance. VAR-EM has lower point error because it uses the observed benchmark, but it still reports one fitted value and no uncertainty.
#

# %% [markdown]
# ### 5.3 Sensor outages (block gaps)
#
# Two hourly temperature sensors share a daily cycle and part of the same weather disturbance. Sensor `a` has outages lasting 6–30 hours; neighbouring sensor `b` remains observed. A sine/cosine hour-of-day basis enters the imputation model through `exog`, analogous to using the C basis as an imputation predictor in nonstationary discovery.
#
# The expected shape is geometric: uncertainty should be lowest near the observed edges of an outage and highest near its middle.
#

# %% tags=["long-running"]
rng = np.random.default_rng(11)
T = 24 * 30
hour = np.arange(T) % 24
cycle = 4 * np.sin(2 * np.pi * (hour - 9) / 24)
weather = ar1(rng, T, 0.97, 0.5)
a = 15 + cycle + weather + 0.3 * rng.standard_normal(T)
b = 13 + 0.8 * cycle + 0.6 * weather + ar1(rng, T, 0.9, 0.4)
truth_c = pd.DataFrame({"a": a, "b": b}, index=pd.date_range("2026-03-01", periods=T, freq="h"))

obs_c = truth_c.copy()
t = 0
while True:  # outages: gaps of 6-30 h, about every 2-4 days
    t += int(rng.integers(36, 84))
    L = int(rng.integers(6, 31))
    if t + L >= T:
        break
    obs_c.iloc[t:t + L, 0] = np.nan
    t += L
print(f"sensor a missing: {obs_c['a'].isna().mean():.0%}")

exog = np.column_stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)])
copies_c = mi_impute(obs_c, m=M, seed=0, n_lags=2, exog=exog)
_, lo_c, hi_c = mi_bands(copies_c)

# band width by relative position inside each gap (0 = first hour, 1 = last)
gap = obs_c["a"].isna().to_numpy()
pos = np.full(T, np.nan)
start = None
for i in range(T + 1):
    g = i < T and gap[i]
    if g and start is None:
        start = i
    if not g and start is not None:
        n = i - start
        pos[start:i] = (np.arange(n) + 0.5) / n
        start = None
t_c = truth_c["a"].to_numpy()
inside_c = (t_c >= lo_c["a"].to_numpy()) & (t_c <= hi_c["a"].to_numpy())
tab_c = pd.DataFrame({
    "position in gap": pd.cut(pos, np.linspace(0, 1, 6)),
    "band width": (hi_c - lo_c)["a"].to_numpy(),
    "coverage": inside_c,
})[gap]
print(f"90% band coverage over all gaps: {inside_c[gap].mean():.3f}")
ins_c, run_c = inside_band(truth_c, obs_c, copies_c, "a")
print("coverage by gap length (hours):",
      pd.Series(ins_c).groupby(pd.cut(run_c, [5, 12, 20, 30]), observed=True)
      .agg(["mean", "size"]).round(2).to_dict("index"))
tab_c.groupby("position in gap", observed=True).mean().round(2)

# %%
w = slice(24 * 4, 24 * 12)
fig, ax = plt.subplots(figsize=(9, 2.6))
plot_imputation(obs_c.iloc[w], [c.iloc[w] for c in copies_c],
                true_values=truth_c.iloc[w], cols=["a"], ax=[ax])
fig.tight_layout()

# %% [markdown]
# Overall coverage is `93.2%`. Mean band width is `2.43` in the first fifth of a gap, peaks at `3.39` in the middle, and falls to `2.52` in the final fifth.
#
# Coverage by position ranges from `0.82` to `0.97`, but those bins are not independent: many cells come from the same outage. The 6–12 hour category contains only 19 cells from a single outage, so its `0.84` coverage should not be overinterpreted.
#

# %% [markdown]
# ### 5.4 Nonlinear system
#
# Now `x = tanh(2z) + noise` and `y = 0.6(z² - 1) + noise`, with 40% of `z` missing more often when observed `x` is high. The linear VAR cannot represent the U-shaped relationship between `y` and `z`, and the gaps concentrate in a difficult part of the covariate space.
#
# We compare the default VAR imputer with the experimental standalone spline imputer (`model="spline"`). Four series are used, each with `T=500` and `M=50` copies.
#

# %% tags=["long-running"]
from causalts.imputation import ExperimentalImputationWarning

rows, cells_d, example_d = [], [], {}
for rep in range(4):
    rng = np.random.default_rng([50, rep])
    T = 500
    z = ar1(rng, T)
    x = np.tanh(2 * z) + 0.5 * ar1(rng, T)
    y = 0.6 * (z**2 - 1) + 0.5 * ar1(rng, T)
    truth = pd.DataFrame({"x": x, "y": y, "z": z})
    obs = mask(rng, truth, "z", 0.4, "MAR")
    for model in ("var", "spline"):
        with warnings.catch_warnings():
            if rep:  # show the experimental warning once, not four times
                warnings.simplefilter("ignore", ExperimentalImputationWarning)
            copies = mi_impute(obs, m=M, seed=rep, n_lags=2, model=model)
        fill, lo, hi = mi_bands(copies)
        g = obs["z"].isna().to_numpy()
        rmse = float(np.sqrt(((fill["z"] - truth["z"]).to_numpy()[g] ** 2).mean()))
        ins, run = inside_band(truth, obs, copies, "z")
        cells_d += [(model, i, r) for i, r in zip(ins, run)]
        rows.append((model, ins.mean(),
                     float((hi - lo)["z"].to_numpy()[g].mean()), rmse))
        if rep == 0:
            example_d[model] = (truth, obs, copies)
cov_d = pd.DataFrame(rows, columns=["model", "coverage", "band width", "RMSE of mean fill"])
print(cov_d.groupby("model").mean().round(3))
by_len_d = pd.DataFrame(cells_d, columns=["model", "inside", "gap length"])
by_len_d["gap length"] = pd.cut(by_len_d["gap length"], [0, 1, 2, 4, 1000],
                                labels=["1", "2", "3-4", "5+"])
by_len_d.pivot_table(index="gap length", columns="model", values="inside",
                     aggfunc=["mean", "size"], observed=True).round(3)

# %%
fig, axes = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True)
w = slice(0, 150)
for ax, model in zip(axes, ("var", "spline")):
    truth, obs, copies = example_d[model]
    plot_imputation(obs.iloc[w], [c.iloc[w] for c in copies],
                    true_values=truth.iloc[w], cols=["z"], ax=[ax])
    ax.set_title(f'model="{model}"', fontsize=9, loc="left")
fig.tight_layout()

# %% [markdown]
# **Width is not calibration.** The linear VAR produces the wider band (`2.18` versus `1.51`) yet covers only `81.0%` of hidden values, compared with `91.7%` for the spline. Its mean fill is also less accurate: RMSE `0.94` versus `0.55`.
#
# The spline result is specific to this data-generating process. It does not establish safety under weak overlap, different tail shapes, or MNAR, and the spline model remains a standalone experimental imputer rather than a discovery option.
#

# %% [markdown]
# ### 5.5 Imputed copies in discovery
#
# Do not pass the mean returned by `mi_bands` into a discovery algorithm as though it were observed data. That creates a single deterministic completion and discards between-imputation uncertainty.
#
# ```python
# result = run_cdnots(
#     df=df_with_gaps,
#     indep_test=make_parcorr(),
#     num_lags=max_lag,
#     impute="mi",
#     impute_kwargs={"m": 10, "seed": 0},
# )
# ```
#
# The engine draws the copies, applies its own lag and C-node embedding to each one, evaluates every CI query across the copies, and pools the query-level result. `mi_bands` is for inspection and visualization; it is not a substitute for that workflow.
#

# %% [markdown]
# ## Checklist
#
# | Check | Why it matters |
# |---|---|
# | Report missingness by variable **and by gap length** | A 20% random mask and a 20% block outage can leave very different effective samples after lag embedding. |
# | Inspect query-level usable rows | Overall completeness can look adequate while a particular conditional-independence query falls below `min_samples`. |
# | Start with explicit `impute="pairwise_complete"` | It makes the intended semantics portable across discovery wrappers and invents no values. |
# | For MI, record `m`, `seed`, `n_lags`, `n_sweeps`, `ridge`, and pooling | The default 50 sweeps are a fixed burn-in; runtime convergence is not diagnosed. The resolved settings are stored in `result.impute_info`. |
# | Treat nonlinear MI as a sensitivity analysis | D2 and Licht–Rubin pooling are experimental, and neither compensates for an incompatible imputer or weak overlap. |
# | Inspect `result.untested_queries` | An untestable query keeps the adjacency; it is never silently interpreted as independence. |
# | For CDNOTS+, inspect `result.reduced_queries` (and `result.impute_info["ci_outcomes"]`) | These queries were answered on a smaller conditioning set. Only their independences are used; under MAR, deleting rows per test can hide separating sets and leave extra edges. |
# | Never collapse MI to a mean before discovery | A single fill hides the uncertainty that the pooled CI test is designed to carry. |
#

# %% [markdown]
# ## Reference
#
# **Per-test complete case — `impute="pairwise_complete"`.** For each CI query, rows are retained only where that query's `X`, `Y`, and every member of `Z` are observed. No values are invented, but one missing observation can invalidate several lagged rows. CDNOTS, CDNOTS+ and CEDAR also use this behavior for `impute=None`; the PCMCI wrappers raise on NaNs unless an explicit option is supplied. A query left with too few rows is never read as independence: CDNOTS keeps the edge, while CDNOTS+ first retests it on a smaller conditioning set (lagged nodes dropped one at a time: the cause's shifted parents first, the effect's parents last, weakest first by phase-1 strength; nodes at the effect's lag and C are kept). Only an independence on that set removes the edge; a dependence on it, or a query still untestable, keeps the edge and contributes an unknown collider vote (`result.untested_queries`, `result.reduced_queries`).
#
# **Multiple imputation — `impute="mi"`.** `causalts.imputation.mi_impute` draws `m` stochastic completions from a Bayesian VAR by data augmentation: each chain alternates a joint draw of the missing cells with a draw of the VAR parameters. Each copy then passes through the discovery algorithm's own lag/C-node embedding, and `causalts.ci_tests.MIPooledCIT` combines the copy-level CI results. The method assumes MAR and a credible imputation model; MNAR and weak-overlap extrapolation are not supported claims.
#
# Important MI settings live in `impute_kwargs`:
#
# - `m` (default 10) and `seed`;
# - `n_lags` (defaults to the discovery `max_lag`; a shorter order raises unless `allow_short_imputation_lag=True`);
# - `n_sweeps` (default 50, used as a fixed burn-in with no runtime convergence diagnostic);
# - `ridge` (default 1.0);
# - `pooling` (`"auto"`, `"d2"`, or `"licht_rubin"`, depending on the CI test).
#
# With `include_C=True`, the C basis enters the imputation model as a predictor. Complete data reproduce the non-imputed result. If any copy cannot evaluate a query, the query is marked untested and its adjacency is retained.
#
# For pooling, `ParCorr` uses Rubin/Fisher-z pooling. `GCM` and `PCM` pool residual-product moments and remain experimental. The nonlinear tests `KCI`, `SplitKCI`, `RCoT`, `CMIknn`, `RAFTCI`, `DFCIT`, and `WGCM` use experimental p-value pooling; unsupported tests raise `NotImplementedError`. In CEDAR, only the CI stages use the copies—lag selection still runs on the observed data—so CEDAR + MI is experimental.
#
# **VAR-EM — `impute="var_em"`.** Fits a VAR by EM and replaces every NaN with one fitted value. The fill carries no draw-to-draw uncertainty and is subsequently treated as observed.
#
# **Causal iterative — `impute="causal_iterative"`.** Starts from a VAR-EM fill, alternates CDNOTS discovery with ridge re-imputation from each variable's Markov blanket, and returns one deterministic completion. It is available only for CDNOTS/CDNOTS+ and is not recommended as a discovery default.
#
# ### Compatibility matrix
#
# | Algorithm | `None` / `"pairwise_complete"` | `"mi"` | `"var_em"` | `"causal_iterative"` |
# |---|---|---|---|---|
# | CDNOTS | yes | yes | yes | yes |
# | CDNOTS+ | yes | yes | yes | yes |
# | CEDAR | yes | yes, experimental | yes | raises `ValueError` |
# | `run_pcmci`, `run_pcmciplus` | `None` raises on NaN; explicit complete case works via Tigramite's `missing_flag` | yes for supported pooled tests | yes | raises `ValueError` |
# | GRACE | raises on NaNs | no | yes | falls back to VAR-EM with a warning |
# | REAP | raises on NaNs | no | yes | falls back to VAR-EM with a warning |
#
# > Missing-data handling is part of the statistical model, not a preprocessing footnote. Report it with the same care as the CI test, lag order, and significance threshold.
#
