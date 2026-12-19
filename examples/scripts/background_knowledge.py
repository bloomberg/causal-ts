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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/background_knowledge.ipynb)

# %% [markdown]
# # Background knowledge for causal discovery
#
# `CausalKnowledge` stores constraints that a supported discovery algorithm enforces
# when you pass it as `knowledge=`.
#
# | Constraint | API | Meaning |
# |---|---|---|
# | Exact edge | `forbid_edge(a, b, lags=k)` | `a(t-k) → b(t)` must be absent |
# | Exact edge | `require_edge(a, b, lags=k)` | `a(t-k) → b(t)` must be present |
# | Lag range | `require_edge(a, b, lags=range(...))` | at least one lag in the range must be present |
# | Ancestor path | `require_ancestor(a, b)` | a directed path from `a` to `b` must exist |
# | Ancestor path | `forbid_ancestor(a, b)` | no directed path from `a` to `b` may exist |
#
# The notebook covers:
#
# 1. Exact edges with CDNOTS+ (Examples 1–3)
# 2. Auditing a result with `check_knowledge` (Example 4)
# 3. Lag ranges (Examples 5–6)
# 4. Tiers, exogenous and sink variables (Example 7)
# 5. Ancestor constraints, advanced (Examples 8–9)
# 6. CEDAR (Example 10)
# 7. GRACE and REAP (Example 11)
# 8. When lag-0 knowledge removes an adjacency (Example 12)
#
# The GRACE comparison needs the `grace` extra (PyTorch and Lightning): `pip install "causalts[grace]"`; everything else runs on a plain install.

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts[grace,tigramite] @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
import importlib.util
import warnings

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# tqdm warns at import time when ipywidgets is not installed; ignore only that one
warnings.filterwarnings("ignore", message="IProgress not found")

from causalts import CausalKnowledge, run_cdnots_plus, run_cedar
from causalts.ci_tests import ParCorr
from causalts.plotting.compare import compare_graphs
from causalts.synthetic_data.synthetic_datasets import load_dataset
from causalts.utils import evaluate_graph

# GRACE (Part 7) needs the grace extra: PyTorch and Lightning
HAS_GRACE = all(importlib.util.find_spec(m) is not None
                for m in ("torch", "pytorch_lightning"))
if not HAS_GRACE:
    print("PyTorch or Lightning is not installed: Part 7 skips GRACE and runs "
          'REAP only (pip install "causalts[grace]" to run GRACE).')

# %% [markdown]
# ## Algorithm support
#
# The table below is generated from `causalts.knowledge_support.SUPPORTS`, the
# registry each algorithm checks before it runs. A constraint kind marked "no" raises
# `NotImplementedError`; Examples 10 and 11 show two such errors. In the table, a
# `quantifier="all"` range (Part 3) counts as fixed lags, and `tiers` / `exogenous` /
# `sink` (Part 4) count as forbidden edges.

# %%
from IPython.display import Markdown
from causalts.cdnots.ancestral import KIND_ANCESTOR, KIND_ANY_LAG, KIND_LAG_EDGE
from causalts.knowledge_support import SUPPORTS

groups = {
    "CEDAR": ["Cedar"],
    "CDNOTS / CDNOTS+": ["CDNOTS", "CDNOTS+"],
    "PCMCI / PCMCI+": ["PCMCI", "PCMCI+"],
    "LGES / TGES / GES": ["LGES / TGES / GES"],
    "GRACE / REAP": ["GRACE", "REAP"],
    "LPCMCI / J-PCMCI+ / RPCMCI": ["LPCMCI", "J-PCMCI+", "RPCMCI"],
}
cols = [
    ("Exact edge (incl. tiers / exogenous / sink)", KIND_LAG_EDGE),
    ('Lag range, `quantifier="any"`', KIND_ANY_LAG),
    ("Ancestor path", KIND_ANCESTOR),
]
rows = ["| Algorithm | " + " | ".join(c for c, _ in cols) + " |",
        "|---" * (len(cols) + 1) + "|"]
for label, names in groups.items():
    ok = [all(k in SUPPORTS[n] for n in names) for _, k in cols]
    rows.append(f"| {label} | " + " | ".join("yes" if o else "no" for o in ok) + " |")
Markdown("\n".join(rows))

# %% [markdown]
# ---
# ## Part 1. Exact edge constraints with CDNOTS+
#
# We use the six-variable `ex2` dataset (linear, T=500). The first run uses no
# knowledge. We use `alpha=0.05` (the default is 0.01) so the baseline makes a few
# mistakes for the knowledge to correct. F1 and SHD are computed from `result.cg_tig`, so they score oriented
# edges only; an unoriented adjacency (o-o) is listed and drawn, but not counted.

# %%
data = load_dataset("ex2", seed=42, T=500)
df, gt = data["df"], data["ground_truth"]
d, var_names, max_lag = df.shape[1], list(df.columns), gt.shape[2] - 1


def run_ex2(knowledge=None):
    "CDNOTS+ on ex2: the result, its oriented graph, its marks and its scores."
    res = run_cdnots_plus(
        df=df, indep_test=ParCorr(np.zeros((2, 2)), device="cpu"),
        num_lags=max_lag, include_C=False, alpha=0.05, lag_verify=True,
        verbose=False, show_progress=False, knowledge=knowledge,
    )
    g = res.cg_tig[:d, :d, :]  # oriented edges: what F1 and SHD score
    marks = res.to_marks()[:d, :d, :]  # full graph, incl. o-o: what the plots draw
    return res, g, marks, evaluate_graph(g, gt)


def scores(m):
    return (f"F1={m['F1']:.3f}, Precision={m['Precision']:.3f}, "
            f"TPR={m['TPR']:.3f}, SHD={m['SHD']}")


def edge_list(mask):
    return [f"{var_names[c]} -> {var_names[e]} at lag {l}" for c, e, l in np.argwhere(mask)]


res_base, g, mk_g, m = run_ex2()
fps = np.argwhere((g == 1) & (gt == 0))
fns = np.argwhere((g == 0) & (gt == 1))
print("Baseline:", scores(m))
print("False positives:", edge_list((g == 1) & (gt == 0)))
print("False negatives:", edge_list((g == 0) & (gt == 1)))
print("Unoriented (o-o, not scored):",
      [f"{var_names[a]} o-o {var_names[b]} at lag {l}"
       for a, b, l in np.argwhere(mk_g == "o-o") if l > 0 or a < b])

# %% [markdown]
# ### Example 1: forbid exact edges
#
# We forbid the three false positives of the baseline, each at its observed lag.

# %%
kn_forb = CausalKnowledge()
for c, e, l in fps:
    kn_forb.forbid_edge(var_names[c], var_names[e], lags=int(l))
print(kn_forb)

_, g2, mk_g2, m2 = run_ex2(kn_forb)
print("Forbidden:", scores(m2))

# %% [markdown]
# ### Example 2: require an exact edge
#
# The baseline misses X2(t-1) → X5(t). We require that edge at lag 1.

# %%
kn_req = CausalKnowledge()
for c, e, l in fns:
    kn_req.require_edge(var_names[c], var_names[e], lags=int(l))
print(kn_req)

_, g3, mk_g3, m3 = run_ex2(kn_req)
print("Required:", scores(m3))

# %% [markdown]
# ### Example 3: combine forbidden and required edges
#
# One `CausalKnowledge` object can hold both kinds. This run forbids the three
# baseline false positives and requires the missed X2(t-1) → X5(t).

# %%
kn_both = CausalKnowledge()
for c, e, l in fps:
    kn_both.forbid_edge(var_names[c], var_names[e], lags=int(l))
for c, e, l in fns:
    kn_both.require_edge(var_names[c], var_names[e], lags=int(l))

res_both, g4, mk_g4, m4 = run_ex2(kn_both)
print("Combined:", scores(m4))

# %% [markdown]
# #### One remaining false positive
#
# The combined run still reports X1(t-3) → X5(t). The cell below tests X1(t-3)
# against X5 by partial correlation with two conditioning sets: the true parents of
# X5 (p=0.034), and the true parents plus X5(t-2), the self-lag that the knowledge
# forbids (p=0.059). The edge is borderline at `alpha=0.05`. This is not a trace of
# the full CDNOTS+ search.

# %%
from scipy import stats

print("False positives in Combined:", edge_list((g4 == 1) & (gt == 0)))

vals, T_ = df.to_numpy(), len(df)
col = {n: i for i, n in enumerate(var_names)}


def lagged(name, lag):
    return vals[max_lag - lag:T_ - lag, col[name]]


def partial_p(x, y, cond):
    Z = np.column_stack([np.ones(len(y))] + [lagged(n, l) for n, l in cond])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return stats.pearsonr(rx, ry)[1]


x1_3, x5 = lagged("X1", 3), lagged("X5", 0)
true_parents = [("X5", 1), ("X4", 2), ("X2", 1)]
print(f"X1(t-3) vs X5 | true parents of X5:          p = {partial_p(x1_3, x5, true_parents):.3f}")
print(f"X1(t-3) vs X5 | true parents + X5(t-2):      p = "
      f"{partial_p(x1_3, x5, true_parents + [('X5', 2)]):.3f}")

# %% [markdown]
# ### Comparison
#
# The four panels share node positions. Each result is drawn against the true graph:
# green arrow = true positive, orange arrow = false positive, red dashed = false
# negative (missed). A line without an arrowhead is an unoriented adjacency (o-o),
# here X2 o-o X5 at lag 0; it is drawn but not scored. Numbers on the edges are lags;
# on some labels, ✓ marks a true lag and ✗ a false one.
#
# A constrained run can change edges beyond those named in the knowledge, because
# discovery is rerun with a different set of candidate edges; X1(t-3) → X5 in the
# combined run is one such change.

# %%
PLOT = dict(var_names=var_names, show_self_loops=True, undirected="adjacency",
            conflict="adjacency", node_label_size=11, node_size=0.2,
            arrow_linewidth=2.5, curved_radius=0.35, label_fontsize=9.5,
            show_legend=False)
LEGEND = [
    mpatches.Patch(color="green", label="True positive"),
    mpatches.Patch(color="orange", label="False positive (directed)"),
    mlines.Line2D([], [], color="red", linestyle="dashed", linewidth=2,
                  label="False negative"),
    mlines.Line2D([], [], color="orange", linewidth=3,
                  label="Unoriented adjacency (o-o; not scored)"),
]


def panel(ax, marks, name, m, pos=None, truth=None):
    "Draw one result against the true graph; return the node positions used."
    _, _, pos = compare_graphs(
        gt if truth is None else truth, marks, fig_ax=(ax.figure, ax),
        node_pos=pos, node_layout="auto", return_pos=True,
        title=f"{name}\nF1 {m['F1']:.3f} · SHD {m['SHD']}", **PLOT,
    )
    return pos


def add_legend(fig, bottom):
    fig.legend(handles=LEGEND, loc="lower center", ncol=4, fontsize=9.5,
               frameon=False)
    fig.tight_layout(rect=(0, bottom, 1, 1))


# %%
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
baseline_pos = panel(axes[0, 0], mk_g, "Baseline", m)
panel(axes[0, 1], mk_g2, "Forbidden", m2, pos=baseline_pos)
panel(axes[1, 0], mk_g3, "Required", m3, pos=baseline_pos)
panel(axes[1, 1], mk_g4, "Combined", m4, pos=baseline_pos)
add_legend(fig, bottom=0.04)
plt.show()

# %% [markdown]
# ---
# ## Part 2. Auditing a result with `check_knowledge`
#
# `result.check_knowledge(kn)` compares a finished result with a `CausalKnowledge`
# object. It works for every constraint kind, whether or not the algorithm enforced
# it, and it does not modify the result. Each constraint gets one status:
#
# | Status | Meaning |
# |---|---|
# | satisfied | the searched graph agrees with the constraint |
# | violated | the graph contradicts the constraint |
# | unresolved | the graph cannot decide it, e.g. the adjacency is o-o or only some of its lags were searched |
# | not_evaluated | none of its cells was searched |
#
# `check.ok` is True only when every constraint is satisfied. `check.no_violations` is
# True when none is violated, even if some are unresolved or not evaluated.
#
# ### Example 4: audit the knowledge given, then claims not given
#
# First, the combined result of Example 3 against the knowledge it was fitted with.

# %%
check_given = res_both.check_knowledge(kn_both)
print(check_given.summary())

# %% [markdown]
# All four constraints are satisfied, as expected: the run enforced them.
#
# The audit is more useful for claims the run was not given. Below are four claims
# about ex2. The first is wrong: X0 does drive X1 in the true graph.

# %%
claims = (
    CausalKnowledge()
    .forbid_edge("X0", "X1")             # "X0 never drives X1" (wrong)
    .forbid_edge("X5", "X2", lags=0)     # "X5 does not act on X2 at the same time"
    .exogenous("X0")                     # "nothing drives X0"
    .require_ancestor("X0", "X5")        # "X0 reaches X5 through some path"
)
check = res_both.check_knowledge(claims)
print(check.summary())
print("ok:", check.ok, "| no_violations:", check.no_violations)
print("True X0 -> X1 lags:", np.flatnonzero(gt[0, 1]).tolist())

# %% [markdown]
# The audit reports agreement or disagreement between a graph and a claim; it does
# not decide which one is right. Here `forbid_edge("X0", "X1")` is violated at lag 2,
# and the claim is the wrong part. `forbid_edge("X5", "X2", lags=0)` is unresolved,
# because X2 and X5 are an unoriented adjacency (o-o) at lag 0, so the result allows
# both directions. `exogenous("X0")` and `require_ancestor("X0", "X5")` are satisfied.
#
# With only unresolved entries, `no_violations` is True while `ok` stays False:

# %%
only_lag0 = res_both.check_knowledge(CausalKnowledge().forbid_edge("X5", "X2", lags=0))
print("ok:", only_lag0.ok, "| no_violations:", only_lag0.no_violations)

# %% [markdown]
# ---
# ## Part 3. Lag ranges
#
# Use a lag range when the direction is known but the lag is not:
#
# ```python
# # at least one lag in 1, 2, 3, 4 (quantifier="any", the default)
# CausalKnowledge().require_edge("X0", "X1", lags=range(1, 5))
#
# # every lag in 1, 2, 3, 4
# CausalKnowledge().require_edge("X0", "X1", lags=range(1, 5), quantifier="all")
# ```
#
# With `"any"`, the result keeps at least one lag of the range. If the data alone do
# not support the kept lag, it is listed in `result.knowledge_unsupported` and a
# warning is raised (Example 6).
#
# Part 3 uses a small simulated dataset instead of `ex2`: a 5-variable linear VAR
# (`simulate_weak`, below) with a weak X0 → X1 effect at lag 3 (coefficient 0.18,
# T=250), next to clearly detectable edges X1 → X2 and X3 → X4. We compare no prior, the `"any"`
# prior, the `"all"` prior and a wrong prior (`X3 → X1`, which does not exist) on
# CEDAR, CDNOTS+, PCMCI+ and LGES.

# %%
from causalts import run_pcmciplus
from causalts.lges import lges_discovery

LR_NAMES = ["X0", "X1", "X2", "X3", "X4"]
LR_LAG = 4


def simulate_weak(seed, T=250, coef=0.18):
    rng = np.random.default_rng(seed)
    x = np.zeros((T + 50, 5))
    e = rng.standard_normal((T + 50, 5))
    for t in range(4, T + 50):
        x[t, 0] = 0.5 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = 0.4 * x[t - 1, 1] + coef * x[t - 3, 0] + e[t, 1]  # weak, lag 3
        x[t, 2] = 0.4 * x[t - 1, 2] + 0.5 * x[t - 1, 1] + e[t, 2]
        x[t, 3] = 0.5 * x[t - 1, 3] + e[t, 3]
        x[t, 4] = 0.3 * x[t - 1, 4] + 0.4 * x[t - 2, 3] + e[t, 4]
    return pd.DataFrame(x[50:], columns=LR_NAMES)


def _ci():
    return ParCorr(np.zeros((2, 2)), device="cpu")


LR_ALGS = {
    "CEDAR": lambda df, k: run_cedar(df, _ci(), LR_LAG, knowledge=k),
    "CDNOTS+": lambda df, k: run_cdnots_plus(
        df, _ci(), num_lags=LR_LAG, include_C=False, knowledge=k, show_progress=False
    ),
    "PCMCI+": lambda df, k: run_pcmciplus(df, LR_LAG, knowledge=k),
    "LGES": lambda df, k: lges_discovery(df, LR_LAG, knowledge=k),
}
LR_ARMS = {
    "no prior": lambda: None,
    "any lag 1-4": lambda: CausalKnowledge().require_edge("X0", "X1", lags=range(1, 5)),
    "all lags 1-4": lambda: CausalKnowledge().require_edge(
        "X0", "X1", lags=range(1, 5), quantifier="all"
    ),
    "wrong X3->X1": lambda: CausalKnowledge().require_edge("X3", "X1", lags=range(1, 5)),
}


def lr_run(alg, df, arm):
    # Run one algorithm with one prior. Returns its (5, 5, lag+1) graph and whether
    # it warned that a kept required lag is not supported by the data (Example 6).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = LR_ALGS[alg](df, LR_ARMS[arm]())
    flagged = False
    for w in caught:
        if str(w.message).startswith("Required edge"):
            flagged = True
        else:  # pass any other warning through
            warnings.warn(w.message, w.category)
    G = out[0] if isinstance(out, tuple) else out.cg_tig
    return np.asarray(G)[:5, :5], flagged


def lags_of(G, c, e):
    return ", ".join(str(l) for l in np.flatnonzero(G[c, e])) or "-"


df_lr = simulate_weak(seed=0)
rows = []
for alg in LR_ALGS:
    for arm in LR_ARMS:
        G, _ = lr_run(alg, df_lr, arm)
        rows.append({"algorithm": alg, "prior": arm,
                     "X0->X1": lags_of(G, 0, 1), "X3->X1": lags_of(G, 3, 1)})
tab = pd.DataFrame(rows).set_index(["algorithm", "prior"])
seed0 = tab["X0->X1"].unstack("prior").reindex(list(LR_ALGS))
seed0 = seed0[["no prior", "any lag 1-4", "all lags 1-4"]]
seed0.columns = pd.MultiIndex.from_product([["X0->X1 lags (true lag 3)"], seed0.columns])
wrong_arm = tab.xs("wrong X3->X1", level="prior")
seed0[("wrong prior X3->X1", "X3->X1 lags")] = wrong_arm["X3->X1"]
seed0[("wrong prior X3->X1", "X0->X1 lags")] = wrong_arm["X0->X1"]
seed0

# %% [markdown]
# ### Example 5: one dataset (seed 0)
#
# The table lists the lags at which each algorithm reports X0 → X1 (true lag 3) and,
# for the wrong prior, the lags of X3 → X1. Without knowledge, CEDAR, CDNOTS+ and
# PCMCI+ miss the weak edge; with the `"any"` prior they report it at lag 3 only. The
# `"all"` prior keeps all four lags, three of them false. LGES finds lag 3 without
# knowledge but picks lag 4 with the `"any"` prior. The wrong prior adds X3 → X1 at
# lag 4 in all four algorithms.
#
# The next cell repeats this over 10 seeds. "flagged" is the share of runs that warn
# that a kept required lag is not supported by the data.

# %%
rows = []
for seed in range(10):
    df_s = simulate_weak(seed)
    for alg in LR_ALGS:
        for arm in LR_ARMS:
            G, flagged = lr_run(alg, df_s, arm)
            lags = np.flatnonzero(G[0, 1]).tolist()
            rows.append({"algorithm": alg, "prior": arm, "only lag 3": lags == [3],
                         "lags kept": len(lags), "X3->X1 kept": bool(G[3, 1].any()),
                         "flagged": flagged})
rate = pd.DataFrame(rows).groupby(["algorithm", "prior"], sort=False).mean()


def arm(name, column):
    return rate.xs(name, level="prior")[column]


pd.DataFrame({
    "only lag 3: no prior": arm("no prior", "only lag 3"),
    "only lag 3: any": arm("any lag 1-4", "only lag 3"),
    "only lag 3: all": arm("all lags 1-4", "only lag 3"),
    "lags kept: any": arm("any lag 1-4", "lags kept"),
    "lags kept: all": arm("all lags 1-4", "lags kept"),
    "flagged: any": arm("any lag 1-4", "flagged"),
    "wrong prior: X3->X1 kept": arm("wrong X3->X1", "X3->X1 kept"),
    "wrong prior: flagged": arm("wrong X3->X1", "flagged"),
}).round(2)

# %% [markdown]
# Over 10 seeds, the share of runs that report X0 → X1 at exactly lag 3 rises from 0.4
# without knowledge to 0.9 (CEDAR) or 0.8 (CDNOTS+, PCMCI+) with the `"any"` prior; for
# LGES it falls from 0.7 to 0.6. The `"any"` prior keeps about one lag, `"all"` always
# keeps four. The wrong prior X3 → X1 is kept and flagged in every run. The correct
# `"any"` prior is flagged in 6 of 10 runs (4 of 10 for LGES).
#
# ### Example 6: a wrong prior
#
# `result.knowledge_unsupported` lists each required edge whose kept lag the data alone
# do not support. Below, one CDNOTS+ run with both the wrong prior (X3 → X1) and the
# right one (X0 → X1), on the same generator at T=300 and at T=500.

# %%
kn_priors = (CausalKnowledge()
             .require_edge("X3", "X1", lags=range(1, 5))   # wrong
             .require_edge("X0", "X1", lags=range(1, 5)))  # right
runs = {}
for T in (300, 500):
    df_T = simulate_weak(seed=0, T=T)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_T = run_cdnots_plus(df_T, _ci(), num_lags=LR_LAG, include_C=False,
                                knowledge=kn_priors, show_progress=False)
    for w in caught:  # pass any warning other than the expected one through
        if not str(w.message).startswith("Required edge"):
            warnings.warn(w.message, w.category)
    runs[T] = (res_T, df_T)
    flagged = {(r["cause"], r["effect"]) for r in res_T.knowledge_unsupported}
    for pair, label in [(("X0", "X1"), "right"), (("X3", "X1"), "wrong")]:
        lags = np.flatnonzero(
            res_T.cg_tig[LR_NAMES.index(pair[0]), LR_NAMES.index(pair[1])]).tolist()
        print(f"T={T}, {label} prior {pair[0]} -> {pair[1]}: kept at lag {lags}, "
              f"{'listed' if pair in flagged else 'not listed'} in knowledge_unsupported")

# %% [markdown]
# #### The same check with the lead-lag profile
#
# `causalts.experimental.leadlag.lead_lag_profile` (experimental) asks, for each edge in a
# result, at which lag the cause best *predicts* the effect over sliding windows. A
# supported edge shows a clear lag; a forced one shows none. On a short record, pass a
# longer `window` than the default (here 150 steps).

# %%
from causalts.experimental.leadlag import lead_lag_profile

show = [("X0", "X1", "right prior"), ("X3", "X1", "wrong prior"), ("X1", "X2", "found edge")]
rows, profs = [], {}
for T, (res_T, df_T) in runs.items():
    profs[T] = lead_lag_profile(res_T, df_T, window=150)
    tab = profs[T].table.set_index(["cause", "effect"])
    for c, e, label in show:
        r = tab.loc[(c, e)]
        rows.append({"T": T, "edge": f"{c} -> {e} ({label})",
                     "best lag": int(r["best_predictive_lag"]),
                     "lag score": round(float(r["lag_score"]), 3),
                     "identified": round(float(r["identified_share"]), 2)})
print(pd.DataFrame(rows).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(11, 4.6), sharey=True)
for j, T in enumerate(runs):
    for i, (c, e, label) in enumerate(show[:2]):
        profs[T].plot_surface(c, e, ax=axes[i, j])
        axes[i, j].set_title(f"T={T}: {c} -> {e} ({label})")
plt.tight_layout()
plt.show()


# %% [markdown]
# **Reading the surfaces.** The shading shows which lag wins locally among the
# candidates (a relative weight that saturates), not how strong the evidence is, so a
# short, weak stretch can still look dark. The orange line marks where the profile
# commits to a lag. The strength is in the table: `lag score` at or below 0 means no
# predictive support, and `identified` is the share of time with a committed lag. The
# dark patch at lag 4 in the T=300 right-prior panel has lag score -0.008 and is never
# committed (identified 0.00).
#
# At T=300 both priors are listed in `knowledge_unsupported`, and the lead-lag profile
# finds no lag for either. At T=500 only the wrong prior is listed, and the right one gets
# lag 3 with positive support while the wrong one still gets none. On this dataset (seed 0),
# more data lets both tools tell the two priors apart; over seeds this varies (see the
# 10-seed rates above). `knowledge_unsupported` is a fit diagnostic, not a
# truth test: at T=300 the correct prior is listed because the data alone would not keep
# the edge yet.

# %% [markdown]
# ---
# ## Part 4. Tiers, exogenous and sink variables
#
# These shorthands create groups of forbidden edges:
#
# | API | Constraint |
# |---|---|
# | `exogenous("X0")` | no other variable causes X0 |
# | `sink("X5")` | X5 causes no other variable |
# | `tiers([[A], [B, C], [D]])` | no variable in a later tier causes one in an earlier tier |
#
# List tiers from upstream to downstream. Edges from earlier to later tiers stay
# optional, edges within one tier stay allowed, and variables left out of every tier
# are not constrained. Self-lags stay allowed.
#
# ### Example 7: tiers on ex2
#
# In ex2, X0 drives the system and X5 drives nothing, so we use
# `tiers([["X0"], ["X1", "X2", "X3", "X4"], ["X5"]])`. With a one-variable first and
# last tier, this equals `exogenous("X0")` + `sink("X5")`; the cell checks that and
# the explicit `forbid_edge` version.

# %%
def changed_edges(old, new):
    "Cells whose mark differs between two results (a lag-0 pair is listed once)."
    rows = []
    for a, b, l in np.argwhere(old != new):
        pair = (old[a, b, l], new[a, b, l])
        if l == 0 and "-->" not in pair and (a > b or "<--" in pair):
            continue
        rows.append({"edge": f"{var_names[a]} -> {var_names[b]}", "lag": int(l),
                     "before": pair[0] or "none", "after": pair[1] or "none",
                     "in true graph": bool(gt[a, b, l])})
    return pd.DataFrame(rows)


kn_tiers = CausalKnowledge().tiers([["X0"], ["X1", "X2", "X3", "X4"], ["X5"]])
print(kn_tiers)
res_tiers, g_tiers, mk_g_tiers, m_tiers = run_ex2(kn_tiers)
print(f"Baseline: F1={m['F1']:.3f}, SHD={m['SHD']}")
print(f"Tiers:    F1={m_tiers['F1']:.3f}, SHD={m_tiers['SHD']}")
print("edges into X0 from other variables:", int(g_tiers[1:, 0].sum()))
print("X0 self-lags kept at lags:", np.flatnonzero(g_tiers[0, 0]).tolist())

# the same constraints, written out with forbid_edge
explicit = CausalKnowledge()
order = [["X0"], ["X1", "X2", "X3", "X4"], ["X5"]]
for k, early in enumerate(order):
    for late in order[k + 1:]:
        for a in late:
            for b in early:
                explicit.forbid_edge(a, b)
print("same graph as explicit forbid_edge:",
      np.array_equal(run_ex2(explicit)[0].cg_tig, res_tiers.cg_tig))
print("same graph as exogenous('X0') + sink('X5'):",
      np.array_equal(run_ex2(CausalKnowledge().exogenous("X0").sink("X5"))[0].cg_tig,
                     res_tiers.cg_tig))
print("\nChanged edges vs baseline:")
print(changed_edges(mk_g, mk_g_tiers).to_string(index=False))

# %% [markdown]
# The one change: the lag-0 adjacency X2 o-o X5 is now X2 → X5, because the tiers
# forbid X5 → X2. The direction is right; the true edge is at lag 1, so it counts as a
# false positive.

# %% [markdown]
# ---
# ## Part 5. Ancestor constraints (advanced)
#
# An exact-edge constraint controls one direct edge. An ancestor constraint controls
# whether any directed path exists:
#
# ```python
# CausalKnowledge().require_ancestor("A", "D")
# CausalKnowledge().forbid_ancestor("A", "D")
# ```
#
# These constraints name neither a lag nor a path, so they can change several edges.
# Only CDNOTS and CDNOTS+ accept them (see the support table). Use an exact-edge
# constraint when the direct edge or its lag is known.
#
# ### Example 8: require an ancestor
#
# The baseline misses the true X2 → X5 edge at lag 1. `require_ancestor("X2", "X5")`
# requires a directed path from X2 to X5, without saying at which lag or whether it is
# direct.

# %%
kn_anc = CausalKnowledge().require_ancestor("X2", "X5")
print(kn_anc)
res_anc, g_anc, mk_g_anc, m_anc = run_ex2(kn_anc)
print("Required ancestor:", scores(m_anc))
print("check_knowledge:", res_anc.check_knowledge(kn_anc).summary().splitlines()[1].strip())

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5))
panel(axes[0], mk_g, "Baseline", m, pos=baseline_pos)
panel(axes[1], mk_g_anc, "Required ancestor", m_anc, pos=baseline_pos)
add_legend(fig, bottom=0.08)
plt.show()

print("True X2 -> X5 lags:", np.flatnonzero(gt[2, 5]).tolist())
print(changed_edges(mk_g, mk_g_anc).to_string(index=False))

# %% [markdown]
# The constraint is met by a new X2 → X5 edge at lag 2, while the true lag-1 edge is
# still missed. The baseline's lag-0 adjacency X2 o-o X5 is now X5 → X2: with
# X2(t-2) → X5(t) added, and X2(t-2) and X2(t) not adjacent, Meek's rule 1 orients
# X5(t) → X2(t). Both changes are false positives here.
#
# When the lag is known, `require_edge("X2", "X5", lags=1)` (Example 2) is more
# specific.

# %% [markdown]
# ### Example 9: forbid an ancestor
#
# `forbid_ancestor(A, D)` forbids every directed path from A to D, not only the direct
# edge. We apply it to the two cross-variable false positives of the baseline. The
# self-lag false positive X5(t-2) → X5(t) cannot be written as an ancestor relation
# between two variables, so it is left out.

# %%
forb_pairs = sorted({(var_names[c], var_names[e]) for c, e, l in fps if c != e})
kn_forb_anc = CausalKnowledge()
for cause, effect in forb_pairs:
    kn_forb_anc.forbid_ancestor(cause, effect)
print(kn_forb_anc)
res_forb, g_forb, mk_g_forb, m_forb = run_ex2(kn_forb_anc)
print("Forbidden ancestors:", scores(m_forb))
print("True cross-variable edges:",
      edge_list((gt == 1) & ~np.eye(d, dtype=bool)[:, :, None]))
print(changed_edges(mk_g, mk_g_forb).to_string(index=False))

# %% [markdown]
# Both claims are false in the true graph: X0 reaches X4 through X3, and X3 reaches
# X5 through X4. The run removes the two forbidden direct edges and also the true
# edges X3(t-1) → X4 and X4(t-2) → X5. Use `forbid_edge` when only the direct edge is
# impossible (Example 1).

# %% [markdown]
# ---
# ## Part 6. CEDAR
#
# CEDAR takes the same `CausalKnowledge` through `knowledge=`: exact edges and `"any"`
# lag ranges (Part 3), but not ancestor constraints. As in Part 1, the runs use `alpha_cond1=0.05`
# and `alpha_cond2=0.05` (the defaults are 0.01) so the baseline has mistakes to correct.
#
# ### Example 10: CEDAR with forbidden and required edges
#
# We forbid the cross-variable false positive of the CEDAR baseline and require its
# two missed edges. The self-lag false positives are left unchanged.

# %%
res_cedar = run_cedar(df=df, ci_test=_ci(), max_lag=max_lag,
                      alpha_cond1=0.05, alpha_cond2=0.05)
g_cedar = res_cedar.cg_tig[:d, :d, :]
mk_g_cedar = res_cedar.to_marks()[:d, :d, :]
m_cedar = evaluate_graph(g_cedar, gt)
fps_c = np.argwhere((g_cedar == 1) & (gt == 0))
fns_c = np.argwhere((g_cedar == 0) & (gt == 1))
print("CEDAR baseline:", scores(m_cedar))
print("False positives:", edge_list((g_cedar == 1) & (gt == 0)))
print("False negatives:", edge_list((g_cedar == 0) & (gt == 1)))

# %%
kn_cedar = CausalKnowledge()
for c, e, l in fps_c:
    if c != e:  # CEDAR models self-lags itself and refuses a forbidden self-lag
        kn_cedar.forbid_edge(var_names[c], var_names[e], lags=int(l))
for c, e, l in fns_c:
    kn_cedar.require_edge(var_names[c], var_names[e], lags=int(l))
print(kn_cedar)

res_cedar2 = run_cedar(df=df, ci_test=_ci(), max_lag=max_lag,
                       alpha_cond1=0.05, alpha_cond2=0.05, knowledge=kn_cedar)
g_cedar2 = res_cedar2.cg_tig[:d, :d, :]
mk_g_cedar2 = res_cedar2.to_marks()[:d, :d, :]
m_cedar2 = evaluate_graph(g_cedar2, gt)
print("CEDAR with knowledge:", scores(m_cedar2))

# %%
# CEDAR does not enforce ancestor constraints, so it refuses them before running
try:
    run_cedar(df, _ci(), max_lag, knowledge=CausalKnowledge().require_ancestor("X2", "X5"))
except NotImplementedError as err:
    print("NotImplementedError:", err)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5))
cedar_pos = panel(axes[0], mk_g_cedar, "CEDAR baseline", m_cedar)
panel(axes[1], mk_g_cedar2, "CEDAR with knowledge", m_cedar2, pos=cedar_pos)
add_legend(fig, bottom=0.08)
plt.show()

# %% [markdown]
# #### Auditing a result where lag 0 was not searched
#
# This CEDAR run did not search lag 0. The claims of Example 4, checked against the
# CEDAR baseline:

# %%
check_cedar = res_cedar.check_knowledge(claims)
print(check_cedar.summary())

# %% [markdown]
# `forbid_edge("X5", "X2", lags=0)` is not_evaluated: CEDAR never looked at lag 0, so
# the empty cell says nothing about the claim. `exogenous("X0")` covers every lag, so
# it is unresolved: no edge into X0 at the searched lags 1–3, unknown at lag 0.
# `check.ok` is False.

# %% [markdown]
# ---
# ## Part 7. GRACE and REAP
#
# GRACE (`run_grace`) and REAP (`run_reap`) accept edge constraints at fixed lags.
# These runs search lagged edges only.
#
# ### Example 11: forbid and require with GRACE and REAP
#
# We use a shorter ex2 series (T=200, seed 4), where each method has one false
# positive and one false negative. As in Part 1, we forbid the false
# positive, require the missed edge, then audit.

# %%
import logging
from causalts.grace import run_grace, run_reap

logging.getLogger("lightning_fabric.utilities.seed").setLevel(logging.WARNING)

data_g = load_dataset("ex2", seed=4, T=200)
df_g, gt_g = data_g["df"], data_g["ground_truth"]

# T=200 is below the T range of the default penalty's calibration, so each fit
# warns about it; ignore only that message, for this section (removed after it)
XCORR = "lambda_rule='xcorr' was calibrated"
warnings.filterwarnings("ignore", message=XCORR)

GR_ALGS = {
    "GRACE": lambda k: run_grace(df_g, max_lag, include_C=False, knowledge=k,
                                device="cpu", model_seed=0, verbose=False),
    "REAP": lambda k: run_reap(df_g, max_lag, include_C=False, knowledge=k,
                              verbose=False),
}
if not HAS_GRACE:
    del GR_ALGS["GRACE"]


def edges(mask):
    return [(var_names[c], var_names[e], int(l)) for c, e, l in np.argwhere(mask)]


gr_base = {}
for alg, run in GR_ALGS.items():
    g_est = (np.asarray(run(None).cg_tig)[:d, :d] != 0).astype(int)
    gr_base[alg] = g_est
    print(f"{alg}: F1={evaluate_graph(g_est, gt_g)['F1']:.3f}",
          "| FP:", edges((g_est == 1) & (gt_g == 0)),
          "| FN:", edges((g_est == 0) & (gt_g == 1)))

# %%
for alg, run in GR_ALGS.items():
    g_est = gr_base[alg]
    kn_g = CausalKnowledge()
    for c, e, l in edges((g_est == 1) & (gt_g == 0)):
        kn_g.forbid_edge(c, e, lags=l)
    for c, e, l in edges((g_est == 0) & (gt_g == 1)):
        kn_g.require_edge(c, e, lags=l)
    res_g = run(kn_g)
    g_kn = (np.asarray(res_g.cg_tig)[:d, :d] != 0).astype(int)
    print(f"{alg} with knowledge: F1={evaluate_graph(g_kn, gt_g)['F1']:.3f}",
          "| cells that changed:", edges(g_kn != g_est))
    print(res_g.check_knowledge(kn_g).summary(), "\n")

# %% [markdown]
# In each run the forbidden edge is gone, the required edge is present and no other
# cell changed; the audit reports both constraints satisfied. Because the knowledge
# comes from the ground truth, both runs reach F1 1.000.
#
# GRACE and REAP refuse a required lag-0 edge in a run that finds lagged edges only,
# and an `"any"` lag range:

# %%
refused = {
    "lag-0 require": CausalKnowledge().require_edge("X0", "X1", lags=0),
    "lag range": CausalKnowledge().require_edge("X0", "X1", lags=range(1, 4)),
}
for alg, run in GR_ALGS.items():
    for label, kn_bad in refused.items():
        try:
            run(kn_bad)
        except (ValueError, NotImplementedError) as err:
            print(f"{alg}, {label}: {type(err).__name__}: {err}")

# end of the GRACE / REAP section: drop the filter added above
warnings.filters[:] = [f for f in warnings.filters
                       if not (f[1] is not None and f[1].pattern == XCORR)]

# %% [markdown]
# ---
# ## Part 8. When lag-0 knowledge removes an adjacency
#
# A lag-0 forbid rules out one direction. If the reverse direction would close a
# directed cycle with required edges, CDNOTS+ removes the adjacency, records it in
# `result.knowledge_dropped` and warns.
#
# ### Example 12: a dropped lag-0 adjacency
#
# The generated data have same-time effects `A → B`, `B → D` and `A → D`. The
# knowledge requires `A → B` and `B → D` and forbids `A → D`; `D → A` would close the
# cycle `A → B → D → A`.

# %%
rng = np.random.default_rng(0)
T0 = 800
a = rng.standard_normal(T0)
b = 0.8 * a + rng.standard_normal(T0)
dd = 0.6 * a + 0.7 * b + rng.standard_normal(T0)
df0 = pd.DataFrame({"A": a, "B": b, "D": dd})

kn0 = (
    CausalKnowledge()
    .require_edge("A", "B", lags=0)
    .require_edge("B", "D", lags=0)
    .forbid_edge("A", "D", lags=0)
)


def lag0_marks(res):
    return pd.DataFrame(res.to_marks()[:, :, 0], index=df0.columns, columns=df0.columns)


res0_plain = run_cdnots_plus(df0, _ci(), num_lags=1, include_C=False,
                             show_progress=False, verbose=False)
print("Lag-0 marks without knowledge (row = cause):")
print(lag0_marks(res0_plain))

# %%
# record the expected warning and print it
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    res0 = run_cdnots_plus(df0, _ci(), num_lags=1, include_C=False,
                           show_progress=False, verbose=False, knowledge=kn0)
for w in caught:
    print(f"{w.category.__name__}: {w.message}\n")
print("Lag-0 marks with knowledge:")
print(lag0_marks(res0))
print("\nknowledge_dropped:", res0.knowledge_dropped)
print(res0.check_knowledge(kn0).summary())

# %% [markdown]
# Without knowledge, all three lag-0 pairs are o-o. With knowledge, the result has
# `A → B` and `B → D`, and the A–D adjacency is removed. The audit reports all three
# constraints satisfied, because the final graph obeys them.
#
# `knowledge_dropped` adds what the audit cannot show: the data kept an adjacency, but
# the knowledge left no allowed orientation for it. Here the forbid is the wrong part:
# D has a direct `0.6 * A` term.

# %% [markdown]
# ---
# ## Takeaways
#
# Create one `CausalKnowledge` object and pass it as `knowledge=`:
#
# ```python
# kn = (
#     CausalKnowledge()
#     .forbid_edge("X0", "X4", lags=1)
#     .require_edge("X2", "X5", lags=1)
#     .require_edge("X0", "X1", lags=[1, 2, 3])  # inside num_lags
# )
# result = run_cdnots_plus(df, indep_test, num_lags=max_lag, knowledge=kn)
# ```
#
# Use:
#
# - an exact lag when the direct edge and its lag are known;
# - an `"any"` lag range when the edge is known but its lag is not;
# - an ancestor constraint when only the existence of a directed path is known;
# - `tiers`, `exogenous` and `sink` for groups of forbidden edges.
#
# Inspect:
#
# ```python
# result.check_knowledge(kn)
# result.knowledge_unsupported
# result.knowledge_dropped
# ```
#
# The support table at the top shows which constraint kinds each algorithm accepts.
#
# The examples above build their knowledge from the ground truth, so that each one
# shows what a single API call does. In real use, knowledge comes from what you know
# about the domain, not from comparing a result with the true graph.
