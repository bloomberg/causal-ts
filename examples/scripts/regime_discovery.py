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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/regime_discovery.ipynb)

# %% [markdown]
# # Regime-Conditional Causal Discovery
#
# Many real-world systems exhibit **variable-lag causal relationships** — the propagation delay between variables changes depending on the system's operating regime. Examples:
#
# - **River networks**: flood season has fast propagation (short lags), dry season has slow propagation (long lags)
# - **Financial markets**: volatility regimes change lead-lag relationships between assets
# - **Climate systems**: teleconnection delays vary by season
#
# Standard causal discovery algorithms assume a fixed lag structure and struggle with these systems. The `causalts.regime` module addresses this by:
#
# 1. **Detecting regimes** via changepoint detection (PELT, Levene, KS, CUSUM, Ensemble, or HMM), or from quantiles, calendar seasons, rolling statistics or an explicit indicator column (`QuantileRegimeDetector`, `SeasonalRegimeDetector`, `ChangePointRegimeDetector`, `ColumnRegimeDetector`)
# 2. **Running discovery per regime** with regime-appropriate `max_lag`
# 3. **Aggregating** per-regime graphs into a summary
#
# This notebook demonstrates the approach on synthetic data with known regime-dependent lags. A mean-shift example walks through the workflow with PELT; then six changepoint detectors (eight configurations, counting two CUSUM targets and HMM with a fixed or automatic number of regimes) are compared on three further types of regime change (variance shift, shape shift, gradual drift). §10 applies the approach to the Elbe river benchmark.

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts[tigramite] @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip" hmmlearn

# %%
import logging
import warnings
warnings.filterwarnings('ignore')
# hmmlearn reports "Model is not converging" through logging when an EM step
# lowers the log-likelihood slightly (a numerical-precision effect). The fit
# still returns a segmentation, which the F1 tables below evaluate, so the
# message is silenced here.
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

# %% [markdown]
# ## 1. Synthetic Data: Chain Graph with Regime-Dependent Lags
#
# We generate a 4-variable chain: **A → B → C → D**, where the causal lag depends on the regime:
#
# - **Regime 1** (t < 500): high activity, fast propagation — lag = 1
# - **Regime 2** (t ≥ 500): low activity, slow propagation — lag = 3
#
# The intercept also shifts between regimes (50 vs 10), so the average level of the four series drops from about 100 to about 19, mimicking flood/dry conditions.

# %%
T_total = 1000
BURNIN_ORIG = 200
T_raw = T_total + BURNIN_ORIG
d = 4
names = ['A', 'B', 'C', 'D']

data_raw = np.zeros((T_raw, d))
for t in range(3, T_raw):
    if t < 500 + BURNIN_ORIG:
        # Regime 1: high mean, lag=1
        data_raw[t, 0] = 50 + 0.4*data_raw[t-1, 0] + 5*np.random.randn()
        data_raw[t, 1] = 50 + 0.6*data_raw[t-1, 0] + 3*np.random.randn()
        data_raw[t, 2] = 50 + 0.6*data_raw[t-1, 1] + 3*np.random.randn()
        data_raw[t, 3] = 50 + 0.6*data_raw[t-1, 2] + 3*np.random.randn()
    else:
        # Regime 2: low mean, lag=3
        data_raw[t, 0] = 10 + 0.4*data_raw[t-1, 0] + 2*np.random.randn()
        data_raw[t, 1] = 10 + 0.5*data_raw[t-3, 0] + 2*np.random.randn()
        data_raw[t, 2] = 10 + 0.5*data_raw[t-3, 1] + 2*np.random.randn()
        data_raw[t, 3] = 10 + 0.5*data_raw[t-3, 2] + 2*np.random.randn()

# Discard burn-in
data = data_raw[BURNIN_ORIG:]
T = len(data)

df = pd.DataFrame(data, columns=names)

# Ground truth: A->B, B->C, C->D
gt = np.zeros((d, d), dtype=np.int8)
gt[0, 1] = gt[1, 2] = gt[2, 3] = 1

print(f"T={T} (after discarding {BURNIN_ORIG} burn-in samples), d={d}, true edges={int(gt.sum())}")
print(f"Regime 1 (t<500): A->B->C->D at lag 1, mean level {data[:500].mean():.1f}")
print(f"Regime 2 (t>=500): A->B->C->D at lag 3, mean level {data[500:].mean():.1f}")

# %%
fig, ax = plt.subplots(figsize=(12, 3))
for i, name in enumerate(names):
    ax.plot(data[:, i], alpha=0.7, label=name)
ax.axvline(500, color='red', linestyle='--', label='Regime change')
ax.set_xlabel('Time')
ax.set_ylabel('Value')
ax.legend(loc='upper right')
ax.set_title('Synthetic regime-switching time series')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Baseline: CEDAR with Fixed max_lag
#
# Running CEDAR on the full data with a single `max_lag` — it cannot capture both regimes simultaneously.

# %%
from causalts.cedar import run_cedar
from causalts.ci_tests import ParCorr

def evaluate(est, gt):
    est = est.copy()
    np.fill_diagonal(est, 0)
    tp = int(((est == 1) & (gt == 1)).sum())
    fp = int(((est == 1) & (gt == 0)).sum())
    fn = int(((est == 0) & (gt == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "Prec": prec, "Rec": rec, "F1": f1}

print("Baseline CEDAR (fixed max_lag, full data):")
print(f"{'max_lag':>8} {'TP':>4} {'FP':>4} {'FN':>4} {'Prec':>6} {'Rec':>6} {'F1':>6}")
for ml in [1, 2, 3, 4, 5]:
    ci = ParCorr(np.ascontiguousarray(df.values))
    result = run_cedar(df=df, ci_test=ci, max_lag=ml,
                       alpha_cond1=0.01, alpha_cond2=0.01,
                       lag_method='dcor', prune=True, verbose=False)
    est = result.cg_tig[:d, :d, 1:].any(axis=2).astype(np.int8)
    np.fill_diagonal(est, 0)
    m = evaluate(est, gt)
    print(f"{ml:>8} {m['TP']:>4} {m['FP']:>4} {m['FN']:>4} {m['Prec']:>6.3f} {m['Rec']:>6.3f} {m['F1']:>6.3f}")

# %% [markdown]
# No single `max_lag` fits both regimes. With `max_lag=1` CEDAR finds the three chain edges plus two false positives (F1 0.75); every longer `max_lag` adds more false positives (F1 0.40–0.46).
#
# ## 3. PELT Regime Detection
#
# PELT finds changepoints in the signal's mean level, directly giving us regime boundaries.

# %%
from causalts.regime import PeltRegimeDetector

detector = PeltRegimeDetector(n_regimes=2, min_size=100, pen=5000, signal='mean')
segments = detector.detect_segments(df)

print(f"PELT found {len(segments)} segments:")
for seg in segments:
    seg_mean = data[seg.start_idx:seg.end_idx].mean()
    print(f"  t=[{seg.start_idx}, {seg.end_idx}) — regime {seg.regime}, "
          f"mean={seg_mean:.1f}, length={seg.end_idx - seg.start_idx}")

# %% [markdown]
# PELT correctly identifies the regime boundary at t=500.
#
# ## 4. Regime-Conditional Discovery with CEDAR
#
# Now we run CEDAR **per regime** with appropriate `max_lag` for each:
# - High-flow regime: `max_lag=2` (short lags)
# - Low-flow regime: `max_lag=4` (longer lags)

# %%
from causalts.regime import run_regime_discovery, RegimeConfig, RegimeParams

def cedar_fn(sub_df, max_lag=3, alpha=0.01, **kw):
    dat = np.ascontiguousarray(sub_df.values)
    ci = ParCorr(dat)
    return run_cedar(df=sub_df, ci_test=ci, max_lag=max_lag,
                     alpha_cond1=alpha, alpha_cond2=alpha,
                     lag_method='dcor', prune=True, verbose=False)

config = RegimeConfig(
    n_regimes=2,
    regime_params=[
        RegimeParams(max_lag=4, alpha=0.01),  # low-flow (slow, long lags)
        RegimeParams(max_lag=2, alpha=0.01),  # high-flow (fast, short lags)
    ],
    aggregation='or',
    segment_threshold=0.3,
    regime_names=['low-flow', 'high-flow'],
)

result_cedar = run_regime_discovery(df, discovery_fn=cedar_fn, config=config, detector=detector)

est = result_cedar.cg_tig[:d, :d, 1:].any(axis=2).astype(np.int8)
np.fill_diagonal(est, 0)
m = evaluate(est, gt)
print(f"PELT + CEDAR: TP={m['TP']} FP={m['FP']} FN={m['FN']} "
      f"Prec={m['Prec']:.3f} Rec={m['Rec']:.3f} F1={m['F1']:.3f}")
print()
print("Per-regime edges:")
for r, g in result_cedar.regime_graphs.items():
    edges = [(names[i], names[j], tau)
             for i in range(d) for j in range(d) for tau in range(g.shape[2])
             if g[i, j, tau] and i != j]
    print(f"  {result_cedar.regime_names[r]}: {edges}")

# %% [markdown]
# ## 5. Regime-Conditional Discovery with CDNOTS+
#
# We can plug in any discovery algorithm. Let's also try CDNOTS+ (constraint-based with MCI pruning).

# %%
from causalts.cdnots.phase3_utils import run_cdnots_plus

def cdnots_plus_fn(sub_df, max_lag=3, alpha=0.01, **kw):
    dat = np.ascontiguousarray(sub_df.values)
    ci = ParCorr(dat)
    return run_cdnots_plus(df=sub_df, indep_test=ci, num_lags=max_lag,
                           alpha=alpha, include_C=False, verbose=False)

result_cdnots = run_regime_discovery(df, discovery_fn=cdnots_plus_fn, config=config, detector=detector)

est2 = result_cdnots.cg_tig[:d, :d, 1:].any(axis=2).astype(np.int8)
np.fill_diagonal(est2, 0)
m2 = evaluate(est2, gt)
print(f"PELT + CDNOTS+: TP={m2['TP']} FP={m2['FP']} FN={m2['FN']} "
      f"Prec={m2['Prec']:.3f} Rec={m2['Rec']:.3f} F1={m2['F1']:.3f}")
print()
print("Per-regime edges:")
for r, g in result_cdnots.regime_graphs.items():
    edges = [(names[i], names[j], tau)
             for i in range(d) for j in range(d) for tau in range(g.shape[2])
             if g[i, j, tau] and i != j]
    print(f"  {result_cdnots.regime_names[r]}: {edges}")

# %% [markdown]
# ## 6. Comparison with RPCMCI (tigramite)
#
# RPCMCI (Saggioro et al., Chaos 2020) is an iterative method that **learns** regimes from prediction residuals. Unlike our PELT approach which detects regimes from the signal level, RPCMCI can discover structural regime changes even when marginal distributions don't shift. However, it requires `tigramite` + `ortools` and is significantly slower.
#
# Let's compare on this data where the mean shift makes regimes observable.

# %%
from causalts.tigramite_discovery import run_rpcmci

try:
    G_rpcmci, info_rpcmci = run_rpcmci(
        df, tau_max=4, num_regimes=2,
        max_transitions=50,
        pc_alpha=0.2, alpha_level=0.01,
        tau_min=1, n_jobs=1, max_anneal=10,
        seed=42, verbosity=0,
    )

    est3 = G_rpcmci[:d, :d, 1:].any(axis=2).astype(np.int8)
    np.fill_diagonal(est3, 0)
    m3 = evaluate(est3, gt)
    print(f"RPCMCI: TP={m3['TP']} FP={m3['FP']} FN={m3['FN']} "
          f"Prec={m3['Prec']:.3f} Rec={m3['Rec']:.3f} F1={m3['F1']:.3f}")
    print(f"  Error-free annealings: {info_rpcmci['error_free_annealings']}")

    labels = info_rpcmci['regime_labels']
    match_a = ((labels[:500] == 0).sum() + (labels[500:] == 1).sum()) / T
    match_b = ((labels[:500] == 1).sum() + (labels[500:] == 0).sum()) / T
    print(f"  Regime assignment accuracy: {max(match_a, match_b)*100:.1f}%")
    print()
    print("Per-regime edges:")
    for r, g in info_rpcmci['regime_graphs'].items():
        edges = [(names[i], names[j], tau)
                 for i in range(d) for j in range(d) for tau in range(g.shape[2])
                 if g[i, j, tau] and i != j]
        n_samples = (labels == r).sum()
        print(f"  Regime {r} ({n_samples} samples): {edges}")
except Exception as e:
    print(f"RPCMCI failed: {e}")
    m3 = {"TP": 0, "FP": 0, "FN": 3, "Prec": 0, "Rec": 0, "F1": 0}

# %% [markdown]
# ## 7. Results Comparison

# %%
print(f"{'Method':<25} {'TP':>3} {'FP':>3} {'FN':>3} {'Prec':>6} {'Rec':>6} {'F1':>6}")
print("-" * 60)

# Best baseline
ci = ParCorr(np.ascontiguousarray(df.values))
res_bl = run_cedar(df=df, ci_test=ci, max_lag=4,
                   alpha_cond1=0.01, alpha_cond2=0.01,
                   lag_method='dcor', prune=True, verbose=False)
est_bl = res_bl.cg_tig[:d, :d, 1:].any(axis=2).astype(np.int8)
np.fill_diagonal(est_bl, 0)
m_bl = evaluate(est_bl, gt)
print(f"{'Baseline CEDAR (lag=4)':<25} {m_bl['TP']:>3} {m_bl['FP']:>3} {m_bl['FN']:>3} "
      f"{m_bl['Prec']:>6.3f} {m_bl['Rec']:>6.3f} {m_bl['F1']:>6.3f}")
print(f"{'PELT + CEDAR':<25} {m['TP']:>3} {m['FP']:>3} {m['FN']:>3} "
      f"{m['Prec']:>6.3f} {m['Rec']:>6.3f} {m['F1']:>6.3f}")
print(f"{'PELT + CDNOTS+':<25} {m2['TP']:>3} {m2['FP']:>3} {m2['FN']:>3} "
      f"{m2['Prec']:>6.3f} {m2['Rec']:>6.3f} {m2['F1']:>6.3f}")
print(f"{'RPCMCI (tigramite)':<25} {m3['TP']:>3} {m3['FP']:>3} {m3['FN']:>3} "
      f"{m3['Prec']:>6.3f} {m3['Rec']:>6.3f} {m3['F1']:>6.3f}")

# %% [markdown]
# The PELT approach works perfectly for this mean-shift case — both CEDAR and CDNOTS+ recover the true graph with F1=1.0 per regime. RPCMCI struggles with regime assignment accuracy. Next, we explore how different types of regime changes require different detection methods.

# %% [markdown]
# ## 8. Changepoint Detector Comparison
#
# PELT with L2 cost detects **mean-level shifts** — perfect for the example above. But real-world regime changes can also manifest as:
#
# - **Variance/volatility shifts** — mean stays constant, noise amplitude changes
# - **Distribution shape shifts** — same mean and variance, but different tail behavior
# - **Gradual drift** — slow trend rather than abrupt jump
#
# The `causalts.regime` module provides several changepoint detectors, each sensitive to different types of change:
#
# | Detector | Approach | Detects |
# |----------|----------|---------|
# | `PeltRegimeDetector` | L2 cost (optimal segmentation) | Mean shifts |
# | `LeveneRegimeDetector` | Levene's test (binary segmentation) | Variance shifts |
# | `KSRegimeDetector` | Kolmogorov-Smirnov (binary segmentation) | Any distributional change |
# | `CusumRegimeDetector` | CUSUM control chart | Mean and/or variance drift |
# | `EnsembleRegimeDetector` | PELT on rolling stats (mean, variance, slope) | Multiple change types |
# | `HMMRegimeDetector` | Gaussian HMM (multivariate) | All types; learns regimes jointly |
#
# We test all detectors on three synthetic datasets, each with a different type of regime change.

# %% [markdown]
# ### 8.1 Variance Shift
#
# Same chain graph **A → B → C → D**, but now the regime change is mainly a **variance shift** — the intercept stays at 30 throughout, but noise amplitude quadruples in regime 2. Levene, HMM and `PeltRegimeDetector(signal="volatility")` target this kind of change. The coupling coefficient also changes (0.6 → 0.5), which lowers the levels of B, C and D by a few units, so PELT with the default `signal="mean"` still has a small mean shift to work with.

# %%
# Variance-shift data: same intercept, different noise amplitude per regime
# Generate with burn-in to avoid transient from zero initialization
BURNIN = 200
T_v_raw = 1000 + BURNIN
d_v = 4
names_v = ['A', 'B', 'C', 'D']

data_v_raw = np.zeros((T_v_raw, d_v))
for t in range(3, T_v_raw):
    if t < 500 + BURNIN:
        # Regime 1: low noise, lag=1
        data_v_raw[t, 0] = 30 + 0.4*data_v_raw[t-1, 0] + 2*np.random.randn()
        data_v_raw[t, 1] = 30 + 0.6*data_v_raw[t-1, 0] + 2*np.random.randn()
        data_v_raw[t, 2] = 30 + 0.6*data_v_raw[t-1, 1] + 2*np.random.randn()
        data_v_raw[t, 3] = 30 + 0.6*data_v_raw[t-1, 2] + 2*np.random.randn()
    else:
        # Regime 2: high noise, lag=3
        data_v_raw[t, 0] = 30 + 0.4*data_v_raw[t-1, 0] + 8*np.random.randn()
        data_v_raw[t, 1] = 30 + 0.5*data_v_raw[t-3, 0] + 8*np.random.randn()
        data_v_raw[t, 2] = 30 + 0.5*data_v_raw[t-3, 1] + 8*np.random.randn()
        data_v_raw[t, 3] = 30 + 0.5*data_v_raw[t-3, 2] + 8*np.random.randn()

# Discard burn-in
data_v = data_v_raw[BURNIN:]
T_v = len(data_v)
df_v = pd.DataFrame(data_v, columns=names_v)

# Ground truth: same chain
gt_v = np.zeros((d_v, d_v), dtype=np.int8)
gt_v[0, 1] = gt_v[1, 2] = gt_v[2, 3] = 1

fig, ax = plt.subplots(figsize=(12, 3))
for i, name in enumerate(names_v):
    ax.plot(data_v[:, i], alpha=0.7, label=name, linewidth=0.5)
ax.axvline(500, color='red', linestyle='--', label='Regime change')
ax.set_xlabel('Time'); ax.set_ylabel('Value')
ax.legend(loc='upper right')
ax.set_title('Variance-shift regime change (intercept 30, noise 2→8, burn-in discarded)')
plt.tight_layout()
plt.show()

print(f"T={T_v} (after discarding {BURNIN} burn-in samples)")
print(f"Regime 1 std: {data_v[:500].std(axis=0).mean():.1f}")
print(f"Regime 2 std: {data_v[500:].std(axis=0).mean():.1f}")

# %%
# Test all detectors on the variance-shift data
from causalts.regime import (
    PeltRegimeDetector, LeveneRegimeDetector, KSRegimeDetector,
    CusumRegimeDetector, EnsembleRegimeDetector, HMMRegimeDetector,
)

detectors_v = {
    "PELT": PeltRegimeDetector(n_regimes=2, min_size=50, pen=500, signal='mean'),
    "Levene": LeveneRegimeDetector(n_regimes=2, alpha=0.01, min_segment=30, step=5),
    "KS": KSRegimeDetector(n_regimes=2, alpha=0.01, min_segment=30, step=5),
    "CUSUM (var)": CusumRegimeDetector(n_regimes=2, target='variance', min_segment=30),
    "CUSUM (mean)": CusumRegimeDetector(n_regimes=2, target='mean', min_segment=30),
    "Ensemble": EnsembleRegimeDetector(n_regimes=2, window=100, pen=200, min_segment=50),
    "HMM": HMMRegimeDetector(n_regimes=2, min_segment=30),
    "HMM (auto)": HMMRegimeDetector(n_regimes='auto', max_regimes=5, min_segment=30),
}

regime_colors_2 = {0: '#2196F3', 1: '#F44336', 2: '#4CAF50', 3: '#FF9800'}
signal_v = df_v.mean(axis=1)

n_det = len(detectors_v)
n_cols = 2
n_rows = (n_det + n_cols - 1) // n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 2.5 * n_rows), sharex=True)
axes_flat = axes.flatten()

for idx, (det_name, det) in enumerate(detectors_v.items()):
    ax = axes_flat[idx]
    labels = det.assign(df_v)
    cps = np.where(np.diff(labels) != 0)[0] + 1
    for regime in sorted(np.unique(labels)):
        mask = labels == regime
        ax.scatter(np.arange(T_v)[mask], signal_v.values[mask],
                   c=regime_colors_2.get(regime, '#999'), s=0.5, alpha=0.6,
                   label=f'R{regime} (n={mask.sum()})')
    for cp in cps:
        ax.axvline(cp, color='black', linewidth=2, alpha=0.7)
    ax.axvline(500, color='red', linestyle='--', linewidth=2, alpha=0.8, label='True CP')
    ax.set_title(f'{det_name}  ({len(cps)} CPs)', fontweight='bold', fontsize=10)
    ax.legend(loc='upper right', fontsize=7, markerscale=8, ncol=2)

for idx in range(n_det, len(axes_flat)):
    axes_flat[idx].set_visible(False)

fig.suptitle('Variance-Shift Data — Detector Comparison', fontsize=13, y=1.01)
fig.tight_layout()
plt.show()

# %%
# Run regime-conditional CEDAR with each detector on variance-shift data
config_v = RegimeConfig(
    n_regimes=2,
    regime_params=[
        RegimeParams(max_lag=4, alpha=0.01),
        RegimeParams(max_lag=2, alpha=0.01),
    ],
    aggregation='or',
    segment_threshold=0.3,
    regime_names=['low-noise', 'high-noise'],
)

def cedar_fn_v(sub_df, max_lag=3, alpha=0.01, **kw):
    dat = np.ascontiguousarray(sub_df.values)
    ci = ParCorr(dat)
    return run_cedar(df=sub_df, ci_test=ci, max_lag=max_lag,
                     alpha_cond1=alpha, alpha_cond2=alpha,
                     lag_method='dcor', prune=True, verbose=False)

# Baseline (no regime detection)
ci_bl_v = ParCorr(np.ascontiguousarray(df_v.values))
res_bl_v = run_cedar(df=df_v, ci_test=ci_bl_v, max_lag=4,
                     alpha_cond1=0.01, alpha_cond2=0.01,
                     lag_method='dcor', prune=True, verbose=False)
est_bl_v = res_bl_v.cg_tig[:d_v, :d_v, 1:].any(axis=2).astype(np.int8)
np.fill_diagonal(est_bl_v, 0)
m_bl_v = evaluate(est_bl_v, gt_v)

print(f"{'Method':<25} {'TP':>3} {'FP':>3} {'FN':>3} {'Prec':>6} {'Rec':>6} {'F1':>6}")
print("-" * 60)
print(f"{'Baseline CEDAR':<25} {m_bl_v['TP']:>3} {m_bl_v['FP']:>3} {m_bl_v['FN']:>3} "
      f"{m_bl_v['Prec']:>6.3f} {m_bl_v['Rec']:>6.3f} {m_bl_v['F1']:>6.3f}")

for det_name, det in detectors_v.items():
    try:
        res = run_regime_discovery(df_v, discovery_fn=cedar_fn_v,
                                   config=config_v, detector=det, verbose=False)
        est = res.cg_tig[:d_v, :d_v, 1:].any(axis=2).astype(np.int8)
        np.fill_diagonal(est, 0)
        m = evaluate(est, gt_v)
        print(f"{det_name + ' + CEDAR':<25} {m['TP']:>3} {m['FP']:>3} {m['FN']:>3} "
              f"{m['Prec']:>6.3f} {m['Rec']:>6.3f} {m['F1']:>6.3f}")
    except Exception as e:
        print(f"{det_name + ' + CEDAR':<25} ERROR: {e}")

# %% [markdown]
# ### 8.2 Distribution Shape Shift
#
# The regime change is a **distribution shape shift** — the noise switches from Gaussian (sd 3) to Laplace with about the same standard deviation, so the tails get heavier while the scale stays similar. KS (which compares full CDFs), HMM (which learns full covariance), and Ensemble (via its kurtosis feature) are designed to pick this up. As in §8.1, the coupling coefficient also drops from 0.6 to 0.5, which lowers the levels of B, C and D by 5–10 units; mean-based detectors (PELT, CUSUM on the mean) can use that shift. The table below shows how each detector actually fares.

# %%
# Shape-shift data: Gaussian -> Laplace noise (same intercept, similar scale)
# Generate with burn-in to reach stationarity before regime change
T_s_raw = 1000 + BURNIN
d_s = 4
names_s = ['A', 'B', 'C', 'D']

data_s_raw = np.zeros((T_s_raw, d_s))
for t in range(3, T_s_raw):
    if t < 500 + BURNIN:
        # Regime 1: Gaussian noise, lag=1
        noise = np.random.randn(d_s) * 3
        data_s_raw[t, 0] = 30 + 0.4*data_s_raw[t-1, 0] + noise[0]
        data_s_raw[t, 1] = 30 + 0.6*data_s_raw[t-1, 0] + noise[1]
        data_s_raw[t, 2] = 30 + 0.6*data_s_raw[t-1, 1] + noise[2]
        data_s_raw[t, 3] = 30 + 0.6*data_s_raw[t-1, 2] + noise[3]
    else:
        # Regime 2: Laplace noise (heavier tails), lag=3
        noise = np.random.laplace(0, 2.1, d_s)
        data_s_raw[t, 0] = 30 + 0.4*data_s_raw[t-1, 0] + noise[0]
        data_s_raw[t, 1] = 30 + 0.5*data_s_raw[t-3, 0] + noise[1]
        data_s_raw[t, 2] = 30 + 0.5*data_s_raw[t-3, 1] + noise[2]
        data_s_raw[t, 3] = 30 + 0.5*data_s_raw[t-3, 2] + noise[3]

# Discard burn-in
data_s = data_s_raw[BURNIN:]
T_s = len(data_s)
df_s = pd.DataFrame(data_s, columns=names_s)
gt_s = gt_v.copy()

fig, axes = plt.subplots(1, 2, figsize=(14, 3))
# Centre each variable within its regime before pooling, so the histogram and
# kurtosis reflect the noise shape rather than the different levels of A-D.
r1 = data_s[:500] - data_s[:500].mean(axis=0)
r2 = data_s[500:] - data_s[500:].mean(axis=0)
axes[0].hist(r1.ravel(), bins=50, alpha=0.6, density=True, label='Regime 1 (Gaussian)')
axes[0].hist(r2.ravel(), bins=50, alpha=0.6, density=True, label='Regime 2 (Laplace)')
axes[0].legend()
axes[0].set_title('Distribution comparison (each variable centred)')

axes[1].plot(data_s[:, 0], alpha=0.7, linewidth=0.5)
axes[1].axvline(500, color='red', linestyle='--')
axes[1].set_title('Variable A (hard to see the change visually)')
axes[1].set_xlabel('Time')

fig.suptitle('Shape-shift: Gaussian → Laplace (burn-in discarded)', fontsize=12)
fig.tight_layout()
plt.show()

from scipy.stats import kurtosis
print(f"T={T_s} (after discarding {BURNIN} burn-in samples)")
# Excess kurtosis per variable, averaged. Laplace noise has excess kurtosis 3;
# the autoregressive filtering mixes several noise terms, which pulls the
# observed value towards 0, but regime 2 stays clearly heavier-tailed.
print(f"Regime 1 excess kurtosis (mean over A-D): {kurtosis(r1, axis=0).mean():.2f} (Gaussian ≈ 0)")
print(f"Regime 2 excess kurtosis (mean over A-D): {kurtosis(r2, axis=0).mean():.2f} (Laplace noise = 3)")

# %%
# Test all detectors on shape-shift data + regime-conditional CEDAR
detectors_s = {
    "PELT": PeltRegimeDetector(n_regimes=2, min_size=50, pen=500, signal='mean'),
    "Levene": LeveneRegimeDetector(n_regimes=2, alpha=0.05, min_segment=30, step=5),
    "KS": KSRegimeDetector(n_regimes=2, alpha=0.05, min_segment=30, step=5),
    "CUSUM (var)": CusumRegimeDetector(n_regimes=2, target='variance', min_segment=30),
    "CUSUM (mean)": CusumRegimeDetector(n_regimes=2, target='mean', min_segment=30),
    "Ensemble": EnsembleRegimeDetector(n_regimes=2, features=('mean', 'variance', 'slope', 'kurtosis'),
                                       window=100, pen=200, min_segment=50),
    "HMM": HMMRegimeDetector(n_regimes=2, min_segment=30),
    "HMM (auto)": HMMRegimeDetector(n_regimes='auto', max_regimes=5, min_segment=30),
}

signal_s = df_s.mean(axis=1)
n_det = len(detectors_s)
n_cols = 2
n_rows = (n_det + n_cols - 1) // n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 2.5 * n_rows), sharex=True)
axes_flat = axes.flatten()

for idx, (det_name, det) in enumerate(detectors_s.items()):
    ax = axes_flat[idx]
    labels = det.assign(df_s)
    cps = np.where(np.diff(labels) != 0)[0] + 1
    for regime in sorted(np.unique(labels)):
        mask = labels == regime
        ax.scatter(np.arange(T_s)[mask], signal_s.values[mask],
                   c=regime_colors_2.get(regime, '#999'), s=0.5, alpha=0.6,
                   label=f'R{regime} (n={mask.sum()})')
    for cp in cps:
        ax.axvline(cp, color='black', linewidth=2, alpha=0.7)
    ax.axvline(500, color='red', linestyle='--', linewidth=2, alpha=0.8, label='True CP')
    ax.set_title(f'{det_name}  ({len(cps)} CPs)', fontweight='bold', fontsize=10)
    ax.legend(loc='upper right', fontsize=7, markerscale=8, ncol=2)

for idx in range(n_det, len(axes_flat)):
    axes_flat[idx].set_visible(False)

fig.suptitle('Shape-Shift Data — Detector Comparison', fontsize=13, y=1.01)
fig.tight_layout()
plt.show()

# CEDAR comparison
config_s = RegimeConfig(
    n_regimes=2,
    regime_params=[
        RegimeParams(max_lag=4, alpha=0.01),
        RegimeParams(max_lag=2, alpha=0.01),
    ],
    aggregation='or', segment_threshold=0.3,
    regime_names=['gaussian', 'laplace'],
)

ci_bl_s = ParCorr(np.ascontiguousarray(df_s.values))
res_bl_s = run_cedar(df=df_s, ci_test=ci_bl_s, max_lag=4,
                     alpha_cond1=0.01, alpha_cond2=0.01,
                     lag_method='dcor', prune=True, verbose=False)
est_bl_s = res_bl_s.cg_tig[:d_s, :d_s, 1:].any(axis=2).astype(np.int8)
np.fill_diagonal(est_bl_s, 0)
m_bl_s = evaluate(est_bl_s, gt_s)

print(f"\n{'Method':<25} {'TP':>3} {'FP':>3} {'FN':>3} {'Prec':>6} {'Rec':>6} {'F1':>6}")
print("-" * 60)
print(f"{'Baseline CEDAR':<25} {m_bl_s['TP']:>3} {m_bl_s['FP']:>3} {m_bl_s['FN']:>3} "
      f"{m_bl_s['Prec']:>6.3f} {m_bl_s['Rec']:>6.3f} {m_bl_s['F1']:>6.3f}")

for det_name, det in detectors_s.items():
    try:
        res = run_regime_discovery(df_s, discovery_fn=cedar_fn_v,
                                   config=config_s, detector=det, verbose=False)
        est = res.cg_tig[:d_s, :d_s, 1:].any(axis=2).astype(np.int8)
        np.fill_diagonal(est, 0)
        m = evaluate(est, gt_s)
        print(f"{det_name + ' + CEDAR':<25} {m['TP']:>3} {m['FP']:>3} {m['FN']:>3} "
              f"{m['Prec']:>6.3f} {m['Rec']:>6.3f} {m['F1']:>6.3f}")
    except Exception as e:
        print(f"{det_name + ' + CEDAR':<25} ERROR: {e}")

# %% [markdown]
# ### 8.3 Gradual Drift
#
# A **linear trend** in the mean, then stabilization. This is challenging because there's no abrupt changepoint — the system drifts continuously. Most detectors split in the **middle** of the drift rather than finding where it **ends**. The HMM (multivariate) and Ensemble (via rolling slope) are designed to handle this.

# %%
# Gradual drift data: linear trend then stabilization
# Generate with burn-in at the initial mean level before drift begins
T_d_raw = 1000 + BURNIN
d_d = 4
names_d = ['A', 'B', 'C', 'D']

data_d_raw = np.zeros((T_d_raw, d_d))
for t in range(3, T_d_raw):
    if t < BURNIN:
        # Burn-in at base=10 with lag=1
        base = 10
        lag = 1
        coef = 0.6
    elif t < 700 + BURNIN:
        # Mean drifts from 10 to 50
        base = 10 + 40 * ((t - BURNIN) / 700)
        lag = 1
        coef = 0.6
    else:
        base = 50
        lag = 3
        coef = 0.5

    data_d_raw[t, 0] = base + 0.3*data_d_raw[t-1, 0] + 3*np.random.randn()
    data_d_raw[t, 1] = base + coef*data_d_raw[t-lag, 0] + 3*np.random.randn()
    data_d_raw[t, 2] = base + coef*data_d_raw[t-lag, 1] + 3*np.random.randn()
    data_d_raw[t, 3] = base + coef*data_d_raw[t-lag, 2] + 3*np.random.randn()

# Discard burn-in
data_d = data_d_raw[BURNIN:]
T_d = len(data_d)
df_d = pd.DataFrame(data_d, columns=names_d)
gt_d = gt_v.copy()

fig, ax = plt.subplots(figsize=(12, 3))
for i, name in enumerate(names_d):
    ax.plot(data_d[:, i], alpha=0.7, label=name, linewidth=0.5)
ax.axvline(700, color='red', linestyle='--', label='Drift ends (t=700)')
ax.set_xlabel('Time'); ax.set_ylabel('Value')
ax.legend(loc='upper left')
ax.set_title('Gradual drift: mean 10→50 over [0,700), then stable (burn-in discarded)')
plt.tight_layout()
plt.show()

print(f"T={T_d} (after discarding {BURNIN} burn-in samples)")

# %%
# Test all detectors on gradual drift data
detectors_d = {
    "PELT": PeltRegimeDetector(n_regimes=2, min_size=50, pen=500, signal='mean'),
    "Levene": LeveneRegimeDetector(n_regimes=2, alpha=0.01, min_segment=30, step=5),
    "KS": KSRegimeDetector(n_regimes=2, alpha=0.01, min_segment=30, step=5),
    "CUSUM (mean)": CusumRegimeDetector(n_regimes=2, target='mean', min_segment=30),
    "CUSUM (both)": CusumRegimeDetector(n_regimes=2, target='both', min_segment=30),
    "Ensemble": EnsembleRegimeDetector(n_regimes=2, window=100, pen=200, min_segment=50),
    "HMM": HMMRegimeDetector(n_regimes=2, min_segment=30),
    "HMM (auto)": HMMRegimeDetector(n_regimes='auto', max_regimes=5, min_segment=30),
}

signal_d = df_d.mean(axis=1)
n_det = len(detectors_d)
n_cols = 2
n_rows = (n_det + n_cols - 1) // n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 2.5 * n_rows), sharex=True)
axes_flat = axes.flatten()

for idx, (det_name, det) in enumerate(detectors_d.items()):
    ax = axes_flat[idx]
    labels = det.assign(df_d)
    cps = np.where(np.diff(labels) != 0)[0] + 1
    for regime in sorted(np.unique(labels)):
        mask = labels == regime
        ax.scatter(np.arange(T_d)[mask], signal_d.values[mask],
                   c=regime_colors_2.get(regime, '#999'), s=0.5, alpha=0.6,
                   label=f'R{regime} (n={mask.sum()})')
    for cp in cps:
        ax.axvline(cp, color='black', linewidth=2, alpha=0.7)
    ax.axvline(700, color='red', linestyle='--', linewidth=2, alpha=0.8, label='True CP')
    ax.set_title(f'{det_name}  ({len(cps)} CPs)', fontweight='bold', fontsize=10)
    ax.legend(loc='upper left', fontsize=7, markerscale=8, ncol=2)

for idx in range(n_det, len(axes_flat)):
    axes_flat[idx].set_visible(False)

fig.suptitle('Gradual Drift Data — Detector Comparison', fontsize=13, y=1.01)
fig.tight_layout()
plt.show()

# CEDAR comparison
config_d = RegimeConfig(
    n_regimes=2,
    regime_params=[
        RegimeParams(max_lag=4, alpha=0.01),
        RegimeParams(max_lag=2, alpha=0.01),
    ],
    aggregation='or', segment_threshold=0.3,
    regime_names=['drifting', 'stable'],
)

ci_bl_d = ParCorr(np.ascontiguousarray(df_d.values))
res_bl_d = run_cedar(df=df_d, ci_test=ci_bl_d, max_lag=4,
                     alpha_cond1=0.01, alpha_cond2=0.01,
                     lag_method='dcor', prune=True, verbose=False)
est_bl_d = res_bl_d.cg_tig[:d_d, :d_d, 1:].any(axis=2).astype(np.int8)
np.fill_diagonal(est_bl_d, 0)
m_bl_d = evaluate(est_bl_d, gt_d)

print(f"\n{'Method':<25} {'TP':>3} {'FP':>3} {'FN':>3} {'Prec':>6} {'Rec':>6} {'F1':>6}")
print("-" * 60)
print(f"{'Baseline CEDAR':<25} {m_bl_d['TP']:>3} {m_bl_d['FP']:>3} {m_bl_d['FN']:>3} "
      f"{m_bl_d['Prec']:>6.3f} {m_bl_d['Rec']:>6.3f} {m_bl_d['F1']:>6.3f}")

for det_name, det in detectors_d.items():
    try:
        res = run_regime_discovery(df_d, discovery_fn=cedar_fn_v,
                                   config=config_d, detector=det, verbose=False)
        est = res.cg_tig[:d_d, :d_d, 1:].any(axis=2).astype(np.int8)
        np.fill_diagonal(est, 0)
        m = evaluate(est, gt_d)
        print(f"{det_name + ' + CEDAR':<25} {m['TP']:>3} {m['FP']:>3} {m['FN']:>3} "
              f"{m['Prec']:>6.3f} {m['Rec']:>6.3f} {m['F1']:>6.3f}")
    except Exception as e:
        print(f"{det_name + ' + CEDAR':<25} ERROR: {e}")

# %% [markdown]
# ## 9. Summary: Which Detector for Which Regime Change?
#
# | Regime change type | Best detector | Why |
# |----|----|----|
# | **Mean shift**  | `PeltRegimeDetector` | Optimal L2 segmentation, finds exact changepoints |
# | **Variance/volatility shift** | `LeveneRegimeDetector` or `HMMRegimeDetector` | Levene targets variance directly; HMM learns full covariance |
# | **Distribution shape change** | `KSRegimeDetector` or `HMMRegimeDetector` | KS compares full CDFs; HMM catches multivariate structure |
# | **Gradual drift** | `HMMRegimeDetector` or `EnsembleRegimeDetector` | HMM (multivariate) finds drift-end exactly; Ensemble detects via rolling slope |
# | **Unknown / mixed** | `HMMRegimeDetector(n_regimes="auto")` | BIC selects the number of regimes automatically |
#
# | Method | Approach | Strengths | Limitations |
# |--------|----------|-----------|-------------|
# | **PELT** | L2 optimal segmentation | Fast, exact | Only mean shifts |
# | **Levene** | Variance binary segmentation | Targets volatility directly | Misses mean/shape changes |
# | **KS** | Distribution binary segmentation | Non-parametric, general | Can over-segment |
# | **CUSUM** | Cumulative sum control chart | Detects sustained drifts | Threshold-sensitive |
# | **Ensemble** | PELT on rolling stats | Multi-type | Window size tuning |
# | **HMM** | Gaussian Hidden Markov Model | Most versatile, multivariate, auto k | Requires `hmmlearn` |
# | **RPCMCI** | Iterative regime learning | Latent structural changes | Very slow, `ortools` |
#
# **Practical guidance:**
# - **Start with PELT** — fast, works best when regimes have different signal levels
# - **HMM is the most versatile** — works well on all change types, uses multivariate structure, can auto-select k. Requires `hmmlearn` (`pip install hmmlearn`)
# - **Levene** for financial/volatility data where mean stays constant
# - **KS** as a non-parametric fallback when you don't know the change type
# - **Ensemble** when you want a dependency-free detector that handles multiple change types

# %% [markdown]
# ## 10. Real-World: Elbe River Network
#
# The Elbe River benchmark (12 stations, chain graph with 11 true edges) is a natural candidate for regime-dependent lags: the travel time of water between gauges depends on discharge, so flow regimes can change the lag structure.
#
# Here we segment the flow level with PELT (`signal="mean"`, three regimes) and run discovery per regime with a regime-specific `max_lag`. PELT on the mean is used because flow regimes are level changes; the other detectors are not compared on this dataset.
#
# The data are the CausalRivers files downloaded by [`elbe_river.ipynb`](elbe_river.ipynb), read from `CAUSALRIVERS_DIR` (default `/tmp/causalrivers`). The preprocessing differs from that notebook: here flow is averaged over 3-hour intervals and kept in levels (PELT needs the level signal), gaps are filled by linear interpolation, and only data before 2023 is used, whereas `elbe_river.ipynb` uses differenced 6-hour volumes with MAD clipping and GRACE. The scores of the two notebooks are therefore not directly comparable.

# %%
import os
import pickle
from pathlib import Path

DATA_DIR = Path(os.environ.get("CAUSALRIVERS_DIR", "/tmp/causalrivers")) / "product"
if not DATA_DIR.exists():
    print("CausalRivers data not found. Run examples/elbe_river.ipynb first to download.")
else:
    # Load Elbe main branch (12 stations)
    ELBE_STATIONS = [166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177]
    # The river graph is a pickle, which can execute code when loaded: only use
    # the file from the official CausalRivers release.
    with open(DATA_DIR / "rivers_east_germany.p", "rb") as fh:
        full_G = pickle.load(fh)
    ts_raw = pd.read_csv(DATA_DIR / "rivers_ts_east_germany.csv", index_col=0, parse_dates=True)
    ts_res = ts_raw.resample("3h").mean()
    avail = [n for n in ELBE_STATIONS if str(n) in ts_res.columns]
    df_elbe = ts_res[ts_res.index < "2023-01-01"][[str(n) for n in avail]]

    # Ground truth
    basin = sorted(avail)
    d_elbe = len(basin)
    G_basin = full_G.subgraph(basin).copy()
    node_idx = {n: i for i, n in enumerate(basin)}
    gt_elbe = np.zeros((d_elbe, d_elbe), dtype=np.int8)
    for u, v in G_basin.edges():
        if u in node_idx and v in node_idx:
            gt_elbe[node_idx[u], node_idx[v]] = 1
    df_elbe.columns = list(range(d_elbe))
    var_names_elbe = [f"S{n}" for n in basin]

    print(f"Elbe: d={d_elbe} stations, T={len(df_elbe)}, true edges={int(gt_elbe.sum())}")
    print(f"Missing: {df_elbe.isna().sum().sum()}/{df_elbe.size} ({100*df_elbe.isna().sum().sum()/df_elbe.size:.1f}%)")

# %%
import warnings
warnings.filterwarnings("ignore")

if DATA_DIR.exists():
    # Interpolate for discovery (CI tests need complete data)
    df_elbe_clean = df_elbe.interpolate().ffill().bfill()

    def cedar_elbe(sub_df, max_lag=5, alpha=0.01, **kw):
        dat = np.ascontiguousarray(sub_df.values)
        ci = ParCorr(dat)
        return run_cedar(df=sub_df, ci_test=ci, max_lag=max_lag,
                         alpha_cond1=alpha, alpha_cond2=alpha,
                         lag_method='dcor', prune=True,
                         lag_filter='ar_relative', lag_filter_frac=0.97,
                         verbose=False)

    def cdnots_plus_elbe(sub_df, max_lag=5, alpha=0.01, **kw):
        dat = np.ascontiguousarray(sub_df.values)
        ci = ParCorr(dat)
        return run_cdnots_plus(df=sub_df, indep_test=ci, num_lags=max_lag,
                               alpha=alpha, include_C=False, verbose=False)

    # PELT on raw data (flood peaks define regimes — don't smooth them)
    det_elbe = PeltRegimeDetector(n_regimes=3, min_size=300, pen=5000, signal='mean')
    config_elbe = RegimeConfig(
        n_regimes=3,
        regime_params=[
            RegimeParams(max_lag=8, alpha=0.01),   # low-flow
            RegimeParams(max_lag=5, alpha=0.01),   # normal
            RegimeParams(max_lag=3, alpha=0.01),   # high-flow
        ],
        aggregation='or',
        segment_threshold=0.25,
        regime_names=['low-flow', 'normal', 'high-flow'],
    )

    # Use raw df for PELT segmentation (preserves regime signal)
    segments_elbe = det_elbe.detect_segments(df_elbe_clean)
    regime_colors = {0: '#2196F3', 1: '#4CAF50', 2: '#F44336'}
    regime_labels_map = {0: 'low-flow', 1: 'normal', 2: 'high-flow'}

    # Visualize with dates on x-axis
    dates = ts_res[ts_res.index < "2023-01-01"].index[:len(df_elbe_clean)]
    fig, ax = plt.subplots(figsize=(14, 3))
    station_col = 0
    ax.plot(dates, df_elbe_clean.iloc[:, station_col].values,
            color='black', linewidth=0.5, alpha=0.8)
    for seg in segments_elbe:
        ax.axvspan(dates[seg.start_idx], dates[min(seg.end_idx - 1, len(dates) - 1)],
                   alpha=0.15, color=regime_colors[seg.regime])
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=regime_colors[r], alpha=0.3, label=regime_labels_map[r])
                      for r in sorted(regime_colors)]
    ax.legend(handles=legend_patches, loc='upper right')
    ax.set_xlabel('Date')
    ax.set_ylabel('Discharge')
    ax.set_title(f'Station {var_names_elbe[station_col]} — PELT regime segmentation')
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()

    # Baseline CEDAR (single run on full interpolated data)
    ci_bl = ParCorr(np.ascontiguousarray(df_elbe_clean.values))
    res_bl = run_cedar(df=df_elbe_clean, ci_test=ci_bl, max_lag=5,
                       alpha_cond1=0.01, alpha_cond2=0.01,
                       lag_method='dcor', prune=True, verbose=False)
    est_bl = res_bl.cg_tig[:d_elbe, :d_elbe, 1:].any(axis=2).astype(np.int8)
    np.fill_diagonal(est_bl, 0)
    m_bl = evaluate(est_bl, gt_elbe)

    # PELT + CEDAR
    res_cedar_elbe = run_regime_discovery(df_elbe_clean, discovery_fn=cedar_elbe,
                                          config=config_elbe, detector=det_elbe)
    est_ce = res_cedar_elbe.cg_tig[:d_elbe, :d_elbe, 1:].any(axis=2).astype(np.int8)
    np.fill_diagonal(est_ce, 0)
    m_ce = evaluate(est_ce, gt_elbe)

    # PELT + CDNOTS+
    res_cdnots_elbe = run_regime_discovery(df_elbe_clean, discovery_fn=cdnots_plus_elbe,
                                           config=config_elbe, detector=det_elbe)
    est_cd = res_cdnots_elbe.cg_tig[:d_elbe, :d_elbe, 1:].any(axis=2).astype(np.int8)
    np.fill_diagonal(est_cd, 0)
    m_cd = evaluate(est_cd, gt_elbe)

    print(f"{'Method':<25} {'TP':>3} {'FP':>3} {'FN':>3} {'Prec':>6} {'Rec':>6} {'F1':>6}")
    print("-" * 60)
    print(f"{'Baseline CEDAR':<25} {m_bl['TP']:>3} {m_bl['FP']:>3} {m_bl['FN']:>3} "
          f"{m_bl['Prec']:>6.3f} {m_bl['Rec']:>6.3f} {m_bl['F1']:>6.3f}")
    print(f"{'PELT + CEDAR':<25} {m_ce['TP']:>3} {m_ce['FP']:>3} {m_ce['FN']:>3} "
          f"{m_ce['Prec']:>6.3f} {m_ce['Rec']:>6.3f} {m_ce['F1']:>6.3f}")
    print(f"{'PELT + CDNOTS+':<25} {m_cd['TP']:>3} {m_cd['FP']:>3} {m_cd['FN']:>3} "
          f"{m_cd['Prec']:>6.3f} {m_cd['Rec']:>6.3f} {m_cd['F1']:>6.3f}")
    print()
    print("Per-regime (CEDAR):")
    for r, g in res_cedar_elbe.regime_graphs.items():
        g2d = g[:d_elbe, :d_elbe, 1:].any(axis=2).astype(np.int8)
        np.fill_diagonal(g2d, 0)
        mr = evaluate(g2d, gt_elbe)
        print(f"  {res_cedar_elbe.regime_names[r]}: TP={mr['TP']} FP={mr['FP']} F1={mr['F1']:.3f}")

# %% [markdown]
# On this preprocessing, a single CEDAR run on the full series recovers only 2 of the 11 river reaches (F1 0.11). Splitting the series into PELT flow regimes and running discovery per regime raises F1 to 0.75 with CEDAR and 0.80 with CDNOTS+. Per regime, the low-flow segments give the cleanest CEDAR graph (8 true edges, 1 false positive), while the high-flow regime has the most false positives.
