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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/lead_lag_profile.ipynb)

# %% [markdown]
# # Lead-lag profiles: which lag does each edge use, and does it move?
#
# Discovery returns one lagged graph, `cg_tig[cause, effect, lag]`, which marks the lags
# (one or several) that link each cause to its effect for the whole record. Real couplings
# can move: a river's travel time shortens at high flow, and El Niño's effect on the
# Indian monsoon depends on the month. The experimental module
# `causalts.experimental.leadlag` takes the pairs discovery found and asks
#
# 1. at which lag the cause best predicts the effect (the **predictive lag**),
# 2. whether that lag moves over time, and
# 3. whether it depends on the season.
#
# The answers are **descriptive**: a predictive lag is not a physical or causal delay.
# The notebook walks through each output on synthetic and real data. The module is
# experimental, so names and outputs can still change.

# %% [markdown]
# **What you get per pair.**
#
# 1. **Best lag over the whole record** (`best_predictive_lag`, `lag_score`): the core
#    output, one lag per pair.
# 2. **Lag-score surface** (`plot_surface`): for every time and candidate lag, how well
#    that lag predicts in a sliding window. Read it first.
# 3. **Lag path** (`lag_paths`): which lag is in force at each time, followed step by step;
#    blank where no lag clearly wins.
# 4. **Instability score** (`instability=True`): a bootstrap check that the surface
#    changes over time.
# 5. **Phase table** (`phase_lag_table`): lags tied to the calendar.
#
# **How a window is scored.** The window is a run of consecutive time steps around each
# time point (about 10% of the record by default). Inside it, the effect is regressed on
# the cause at each candidate lag and compared with predicting it without the cause; the
# score is the improvement minus a penalty for model size, all in closed-form least
# squares. The path also scores each time step separately, so it can follow a lag
# that changes faster than the window.
#
# **Not causal.** Whether the edge exists comes from discovery; this module describes the
# edges discovery found. Discovery still shapes the result: it picks the edges, and by
# default the effect's other discovered parents are removed before scoring.

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
import io
import urllib.request
import warnings

warnings.filterwarnings("ignore", message="IProgress not found")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from causalts.cedar import run_cedar
from causalts.ci_tests import ParCorr
from causalts.experimental.leadlag import (
    GENERATORS,
    lag_instability,
    lead_lag_profile,
    phase_lag_table,
)
from causalts.plotting import (
    phase_links_from_table,
    plot_phase_links,
)

rng = np.random.default_rng(7)

# %% [markdown]
# ## 1. A system with one fixed and one moving lag
#
# Four series and two edges: `a -> b` with a **fixed** lag of 2, and `c -> d` with a lag
# that **drifts** from 1 to 4 over the record. The rest is AR(1) noise.

# %%
T = 3000
x = rng.normal(size=(T, 4))
for t in range(1, T):
    x[t, 0] += 0.5 * x[t - 1, 0]
    x[t, 2] += 0.5 * x[t - 1, 2]
true_lag_cd = np.rint(1 + 3 * np.arange(T) / (T - 1)).astype(int)
for t in range(6, T):
    x[t, 1] += 0.6 * x[t - 2, 0]
    x[t, 3] += 0.7 * x[t - true_lag_cd[t], 2]
df = pd.DataFrame(x, columns=["a", "b", "c", "d"])

res = run_cedar(df, ParCorr(np.ascontiguousarray(df.values)), max_lag=6)
g = np.asarray(res.cg_tig)
print("discovered (cause, effect, graph lag):",
      [(df.columns[i], df.columns[j], int(k)) for i, j, k in zip(*np.nonzero(g))
       if k > 0 and i != j])

# %% [markdown]
# Discovery finds both edges. For `c -> d`, whose true lag walks through 1, 2, 3 and 4,
# the summary graph shows which lags link the pair, not when each one is in force.

# %% [markdown]
# ## 2. Profile every discovered edge
#
# `result.lead_lag_profile()` works on any discovery result (Cedar, CDNOTS, GRACE/REAP).
# Only `max_lag` is set here, but the window, the lag range and prewhitening still shape
# the result. The default `evidence="auto"` scores every window and lag with a
# BIC-weighted average of a linear and a polynomial local model, so linear and nonlinear
# edges are both seen. Every profile has a lag path and `identified_share`, the fraction
# of time where one lag clearly wins; `instability=True` adds a bootstrap tail score for
# "the lag-score surface changes over time".

# %%
prof = res.lead_lag_profile(df, max_lag=6, instability=True, n_boot=99, seed=0)
prof.table.round(3)

# %% [markdown]
# - `graph_lags` is what discovery marked; `best_predictive_lag` is the lag with the most
#   predictive evidence over the whole record. For `c -> d` they differ.
# - `lag_score` is the average local evidence at that lag after a BIC penalty for the model
#   size; 0 or below means the model with the cause did not beat the one without.
# - `lag_alias`: a shift at which the cause resembles itself (for example half the period
#   of a periodic cause), so lag `k + lag_alias` can predict almost as well as lag `k`.
#   NaN when there is no such shift (section 7).
# - `lag_alias_acf`: the cause's autocorrelation at that shift. Shifts are reported from
#   about 0.2; the alias matters mostly from 0.5, where the profile warns.
# - `instability_per_n` (with `instability=True`): how much a lag that changes over time
#   improves on one constant lag, per sample. Near 0 means one constant lag explains the
#   record; larger values mean the predictive lag varies. It grows with the window, so
#   compare it only between runs with the same window.
# - `tail_probability` (with `instability=True`): the share of bootstrap series, simulated
#   with one constant lag (its strength may drift), that improve at least as much. An
#   upper-tail score under that fitted model, not a calibrated p-value: a small value
#   flags a lag surface that changes over time, not a proven change of delay (section 5).
# - `identified_share` near 0 means the lag is not identified anywhere: read nothing into
#   the path.

# %% [markdown]
# ## 3. The lag-score surface
#
# For each time and each candidate lag, `lag_evidence` gives the windowed predictive
# evidence. The color is each lag's relative weight against the other lags and "no
# dependence": dark where one lag clearly wins, mid-tone where lags tie, faded where
# nothing beats no dependence (`shading="evidence"` shows raw strength instead). The
# committed path is orange, the truth dashed. Read the heat map before the path: a dark
# ridge means the lag is identified, a faded or split band means it is not.

# %%
fig, ax = prof.plot_surface("c", "d", true=true_lag_cd, figsize=(10, 2.8))
ax.set_ylabel("lag")

# %% [markdown]
# ## 4. Weak coupling: when the data cannot pin down the lag
#
# The same drifting edge with a coupling of 0.15 instead of 0.7. Over the whole record the
# summary still selects a lag for this retained edge, but inside each window the evidence is spread over
# several lags.
# The surface shows this as a faded band, and the path abstains.

# %%
weak = rng.normal(size=T)
for t in range(1, T):
    weak[t] += 0.5 * weak[t - 1]
d_weak = rng.normal(size=T)
for t in range(6, T):
    d_weak[t] += 0.15 * weak[t - true_lag_cd[t]]
gw = np.zeros((2, 2, 7), dtype=int)
gw[0, 1, 2] = 1


class WeakGraph:  # any object with cg_tig and var_names works
    cg_tig, var_names = gw, ["c", "d"]


pw = lead_lag_profile(WeakGraph(), pd.DataFrame({"c": weak, "d": d_weak}), max_lag=6,
                      instability=True, n_boot=99, seed=0)
fig, ax = pw.plot_surface("c", "d", true=true_lag_cd, figsize=(10, 2.8))
ax.set_title("weak coupling (0.15): flat surface, the path mostly abstains")
ax.set_ylabel("lag")
print(pw.table[["best_predictive_lag", "tail_probability", "identified_share"]])

# %% [markdown]
# The path commits a stretch of one lag only where it beats every other lag and "no
# dependence" by a margin of 3 summed over the stretch, and also beats no dependence in its
# window; elsewhere it is blank. The whole-record lag remains available when the path
# abstains.

# %% [markdown]
# ## 5. A moving predictive lag with a fixed delay
#
# `changing_persistence` has a **fixed** structural lag of 3; only the effect's own AR
# coefficient switches between 0.1 and 0.9. A persistent effect smears the cause's imprint
# over later lags, so the best *predictive* lag can appear to move. The evidence kinds
# differ in what the model of the effect contains:
#
# - `"pearson"`: the lagged cause only, linear.
# - `"partial"`: the lagged cause plus the effect's own past lags, so it scores what the
#   cause adds beyond the effect's persistence.
# - `"auto"` (the `lead_lag_profile` default; `lag_instability` defaults to `"pearson"`,
#   so pass it explicitly there): a linear and a cubic-polynomial model of the lagged
#   cause, averaged with BIC weights, so nonlinear edges are seen too; like `"partial"`,
#   its bootstrap null keeps the effect's own past.

# %%
xc, yc, _ = GENERATORS["changing_persistence"].func(2000, 3)
pd.DataFrame([
    {"evidence": ev, "best_lag": r.best_lag, "tail_probability": r.tail_probability,
     "path_switches": int(np.count_nonzero(np.diff(r.lag_path)))}
    for ev in ("pearson", "partial", "auto")
    for r in [lag_instability(xc, yc, max_lag=6, n_boot=99, evidence=ev, seed=1)]
])


# %% [markdown]
# **Reading the table.** All three find the true lag of 3. Only `"pearson"` flags the lag
# as changing (`tail_probability` 0.04) although the delay is fixed: to a model without
# the effect's past, changing persistence looks like a moving lag. `"partial"` (1.00) and
# `"auto"` (0.79) do not flag it, but the `"auto"` path still switches twice, so judge
# stability by the instability score, not by the path alone.

# %% [markdown]
# ## 6. El Niño and the Indian monsoon: a lag set by the calendar month
#
# Monthly Niño-3.4 sea-surface temperature anomalies (NOAA PSL, HadISST) and all-India
# rainfall (IITM, via KNMI Climate Explorer), 1871-2016. Both are public and fetched here;
# see the IITM licence file referenced in the data header for terms of use. We remove the
# seasonal cycle (monthly anomalies) before any lag analysis.

# %%
def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read().decode()


def monthly_grid(txt):
    rows = []
    for ln in txt.splitlines():
        p = ln.split()
        if len(p) == 13 and p[0].isdigit():
            rows += [(int(p[0]), m + 1, float(v)) for m, v in enumerate(p[1:])]
    s = pd.DataFrame(rows, columns=["y", "m", "v"])
    s.index = pd.to_datetime(dict(year=s.y, month=s.m, day=1))
    return s["v"].where(s["v"] > -99)


try:
    nino = monthly_grid(fetch(
        "https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.data"))
    rain = monthly_grid(fetch("https://climexp.knmi.nl/data/pALLIN.dat"))
    clim = pd.concat({"nino34": nino, "rain": rain}, axis=1).dropna()
    anom = clim.groupby(clim.index.month).transform(lambda s: (s - s.mean()) / s.std())
    print(clim.index[0].date(), "to", clim.index[-1].date(), len(clim), "months")
except Exception as err:  # network or service outage
    anom = None
    print("fetch failed:", err)

# %% [markdown]
# **Phase-lag table.** The table has one cell for each El Niño month and lag: 12 months
# times lags 0 to 12, so 156 cells. A cell is the correlation, across the 146 years,
# between El Niño in that month and rainfall `lag` months later. For example, the cell
# (March, lag 3) correlates each year's March El Niño with that year's June rainfall.
#
# To tell real links from chance, the rainfall series is shifted by whole years and the
# table is recomputed for every shift. A whole-year shift breaks the pairing between the
# two series but keeps the calendar and each series' year-to-year persistence. `pvalue`
# compares a cell with its shifted versions; `pvalue_fwer` also accounts for having looked
# at all 156 cells, so a link that survives it is not just one lucky cell among many.
#
# The table below lists each El Niño month's strongest lag, and the figure draws the
# significant cells as links from El Niño months to rainfall months. Data and figure
# follow the El Niño case study of Cornanguer, Kaltenpoth and Vreeken, *Causal Discovery
# under Time-Varying Delays* (STRETCH, NeurIPS 2026).

# %%
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
if anom is not None:
    tab = phase_lag_table(anom["nino34"].to_numpy(), anom["rain"].to_numpy(),
                          period=12, max_lag=12, phase0=clim.index[0].month - 1,
                          n_perm=999, seed=0)
    links = phase_links_from_table(tab.corr, tab.pvalue_fwer, alpha=0.05)
    fig, ax = plot_phase_links(links, source_label="El Niño (month)",
                               target_label="Rainfall (month)", figsize=(8, 2.4))
    ax.set_title("El Niño -> all-India rainfall, links with family-wise p < 0.05")
    lag_ix = {int(v): i for i, v in enumerate(tab.lags)}
    display(pd.DataFrame(
        [(MONTHS[s], MONTHS[t], lag, round(r, 2), round(p, 3),
          round(tab.pvalue_fwer[s, lag_ix[lag]], 3))
         for s, t, lag, r, p in tab.best()],
        columns=["source", "target", "lag", "corr", "pvalue", "pvalue_fwer"]
    ).set_index("source").T)
    print(f"{tab.n_null} whole-year shifts; smallest attainable p = {1 / (tab.n_null + 1):.4f}")

# %% [markdown]
# The same links on the yearly cycle: with `layout="ring"` each arrow runs from an
# El Niño month (outer ring) to a rainfall month (inner ring) and turns clockwise by its
# lag, so the fan into June stands out. Color and width show `|corr|` relative to the
# strongest link (`scale="global"`).

# %%
if anom is not None:
    plot_phase_links(links, source_label="El Niño", target_label="Rainfall",
                     layout="ring", scale="global", cmap="viridis_r",
                     ring_label_weight="bold", figsize=(6, 5))

# %% [markdown]
# El Niño in any month from January to June shows up in **June** rainfall (lags 5 down to
# 0), and July to September in **September** rainfall: the association is tied to the
# monsoon season rather than to a fixed travel time. Correlations are negative (El Niño years are
# dry). Every January-June -> June and July-September -> September link survives the
# adjustment for all 156 cells (adjusted p 0.007-0.042; with 143 whole-year shifts the
# smallest possible p-value is about 0.007); the November and December links do not.
#
# The lag path from section 3 is not the tool here: it follows a lag that drifts slowly
# over time, and its windows span several years, so a lag that changes every month
# averages out. Use the phase-lag table for seasonal timing.

# %% [markdown]
# ## 7. Periodic causes: the lag is known only up to a shift
#
# The lag evidence is sign-blind (it uses R^2), so if the scored cause resembles itself
# after a shift `A` (positively or negatively), lag `k` and lag `k + A` fit almost equally
# well, and the reverse direction can score high at `A - k`. For a sinusoid of period 24
# the shift is 12 (half the period, where the autocorrelation is about -1). The profile
# reports `lag_alias` and `lag_alias_acf`, measured on what the evidence actually scores,
# and warns when the alias is strong (|acf| >= 0.5). Prewhitening (the default) removes
# most of a noisy oscillation from the linear term, so here the alias is weak under the
# defaults and strong without prewhitening.

# %%
tt = np.arange(4000)
cause = np.sin(2 * np.pi * tt / 24) + 0.5 * rng.normal(size=tt.size)
effect = np.r_[np.zeros(7), 0.8 * cause[:-7]] + rng.normal(size=tt.size)
gp = np.zeros((2, 2, 31), dtype=int)
gp[0, 1, 7] = 1


class Graph:  # any object with cg_tig and var_names works
    cg_tig, var_names = gp, ["cause", "effect"]


rows = []
for pw in (False, "auto"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t7 = lead_lag_profile(Graph(), pd.DataFrame({"cause": cause, "effect": effect}),
                              max_lag=30, prewhiten=pw).table
    warned = [str(m.message) for m in w if "up to a shift" in str(m.message)]
    rows.append({"prewhiten": pw, **t7.iloc[0][["best_predictive_lag", "lag_alias",
                 "lag_alias_acf"]].to_dict(), "warning": bool(warned)})
    if warned:
        print(warned[0])
pd.DataFrame(rows)

# %% [markdown]
# ## 8. Outliers and heavy tails
#
# Spikes in the effect can line up with large values of the cause by chance and make an
# unrelated pair look locally dependent. `robust=True` (experimental, off by default) replaces the cause by
# its normal scores and down-weights, window by window, samples that the model without the
# cause cannot explain (one-step Huber weights), so a spike loses influence and no lag is
# favoured by the weighting. Below, the cause
# has heavy tails, the effect has a 2% rate of large spikes, and there is **no** edge.

# %%
rng_o = np.random.default_rng(7)
n_o = 2000
x_o = rng_o.standard_t(2.5, size=n_o)
y_o = rng_o.normal(size=n_o)
spikes = rng_o.choice(n_o, size=n_o // 50, replace=False)
y_o[spikes] += rng_o.choice([-1, 1], size=spikes.size) * 15
go = np.zeros((2, 2, 7), dtype=int)
go[0, 1, 1] = 1


class NoEdge:  # discovery wrongly kept a lag-1 edge
    cg_tig, var_names = go, ["cause", "effect"]


rows = []
for rob in (False, True):
    po = lead_lag_profile(NoEdge(), pd.DataFrame({"cause": x_o, "effect": y_o}),
                          max_lag=6, robust=rob)
    rows.append({"robust": rob,
                 "committed share": po.table.iloc[0]["identified_share"]})
pd.DataFrame(rows)

# %% [markdown]
# Here the robust fit commits on fewer windows. It is off by default because it also
# down-weights samples a real edge explains, which costs some coverage on data without
# outliers ([validation](../api/leadlag_validation.md)).

# %% [markdown]
# ## 9. Takeaways
#
# | Question | Tool | Status |
# |---|---|---|
# | Which lag does this edge use? | `lead_lag_profile` (`best_predictive_lag`) | descriptive core |
# | Is the lag identified here? | lag-score surface (`lag_evidence`) | read it first |
# | Does the lag drift in time? | lag path, `lag_instability` | exploratory |
# | Does the lag depend on the season? | `phase_lag_table` + `plot_phase_links` | exploratory |
#
# - A flat lag surface means "not identified", whatever the path says (section 4).
# - An unstable surface can come from the target's own dynamics (section 5); the default
#   evidence largely absorbed the changing persistence in this generator, linear
#   `"pearson"` did not.
# - For lags set by the calendar, use the phase table (section 6).
# - With heavy tails or outliers, compare with the experimental `robust=True` (section 8).
# - Full reference: [lead-lag API page](../api/leadlag.md); validation results:
#   [validation](../api/leadlag_validation.md).
