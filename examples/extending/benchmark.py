# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Benchmark the custom CI test and algorithm against built-ins.

Every method runs on the same synthetic datasets and seeds, and is scored
against the known graph with ``evaluate_graph``. See docs/extending.md.

    python benchmark.py --datasets ex1 ex2 --seeds 0 1 2 --out results.csv
"""

import argparse
import time

import my_algorithm  # noqa: F401  registers "past-ci"
import my_ci_test  # noqa: F401  registers "rank-parcorr"
import numpy as np
import pandas as pd
from scipy import stats

from causalts import discover_df
from causalts.synthetic_data.synthetic_datasets import load_dataset
from causalts.utils import evaluate_graph

# One significance level for every method that takes one: algorithms' own
# defaults differ (CEDAR's is 0.01), and a stricter alpha trades recall for
# precision, so comparing at different levels compares operating points.
ALPHA = 0.05

# (label, algorithm, CI test, extra discover_df arguments). Score-based
# built-ins take no CI test or alpha. discover_df does not forward ``alpha`` to
# a plugin, so past-ci runs at its own default, alpha=0.05 (= ALPHA); to change
# it, call causalts.algorithms.run_algorithm(..., alpha=...) instead.
METHODS = [
    ("past-ci + rank-parcorr", "past-ci", "rank-parcorr", {}),
    ("past-ci + parcorr", "past-ci", "parcorr", {}),
    ("cdnots + rank-parcorr", "cdnots", "rank-parcorr", {"alpha": ALPHA}),
    ("cdnots + parcorr", "cdnots", "parcorr", {"alpha": ALPHA}),
    ("cedar + parcorr", "cedar", "parcorr", {"alpha": ALPHA}),
    ("lasso-var", "lasso-var", None, {}),
]


def lagged_correlation(df, max_lag, alpha=ALPHA):
    """Trivial baseline: keep X_i(t-lag) -> X_j(t) when |corr| is significant."""
    values = df.to_numpy(dtype=float)
    T, d = values.shape
    graph = np.zeros((d, d, max_lag + 1), dtype=np.int8)
    for lag in range(1, max_lag + 1):
        past, now = values[: T - lag], values[lag:]
        corr = np.corrcoef(past, now, rowvar=False)[:d, d:]  # [cause, effect]
        threshold = stats.norm.ppf(1 - alpha / 2) / np.sqrt(T - lag)
        graph[:, :, lag] = np.abs(corr) > threshold
    return graph


def run(datasets, seeds, T):
    rows = []
    warmed_up = set()
    for name in datasets:
        for seed in seeds:
            data = load_dataset(name, seed=seed, T=T)
            df, truth, max_lag = data["df"], data["ground_truth"], data["max_lag"]
            # Score the observed variables only: a nonstationary dataset's truth
            # can add a C node, and some built-ins append one to their estimate.
            # True C edges are not scored (`causal-ts evaluate` counts them as
            # missed), so compare these numbers only with each other.
            d = df.shape[1]
            truth = truth[:d, :d, : max_lag + 1]
            runs = [("lagged-corr baseline", lambda: lagged_correlation(df, max_lag))]
            for label, algorithm, ci_test, kwargs in METHODS:

                def fit(algorithm=algorithm, ci_test=ci_test, kwargs=kwargs):
                    res = discover_df(
                        df,
                        algorithm=algorithm,
                        ci_test=ci_test,
                        max_lag=max_lag,
                        **kwargs,
                    )
                    return res.cg_tig

                runs.append((label, fit))
            for label, fit in runs:
                if label not in warmed_up:
                    # One untimed run first, so lazy imports, JIT compilation and
                    # device probing are not counted in the first timed run.
                    fit()
                    warmed_up.add(label)
                start = time.perf_counter()
                graph = fit()
                seconds = time.perf_counter() - start
                m = evaluate_graph(graph[:d, :d, : max_lag + 1], truth)
                rows.append(
                    {
                        "dataset": name,
                        "seed": seed,
                        "method": label,
                        "precision": m["Precision"],
                        "recall": m["TPR"],
                        "F1": m["F1"],
                        "SHD": m["SHD"],
                        "seconds": seconds,
                    }
                )
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=["ex1", "ex2"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--T", type=int, default=300, help="series length")
    parser.add_argument("--out", help="optional CSV of per-run scores")
    args = parser.parse_args(argv)

    results = run(args.datasets, args.seeds, args.T)
    if args.out:
        results.to_csv(args.out, index=False)
    # Mean and spread across seeds (std is NaN with a single seed).
    groups = results.groupby(["dataset", "method"], sort=False)
    summary = groups[["precision", "recall", "F1", "SHD"]].agg(["mean", "std"])
    summary["seconds", "mean"] = groups["seconds"].mean()
    print(summary.round(3).to_string())
    return results


if __name__ == "__main__":
    main()
