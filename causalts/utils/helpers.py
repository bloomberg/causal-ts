# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import sys

import numpy as np
import pandas as pd

_NULLABLE_NUMERIC = (
    pd.Float32Dtype,
    pd.Float64Dtype,
    pd.Int8Dtype,
    pd.Int16Dtype,
    pd.Int32Dtype,
    pd.Int64Dtype,
    pd.UInt8Dtype,
    pd.UInt16Dtype,
    pd.UInt32Dtype,
    pd.UInt64Dtype,
)


def normalize_nullable_numeric(df):
    """Return ``df`` with pandas nullable numeric columns as ``float64``.

    ``Float64``, ``Int64``, ``UInt32`` and the other nullable numeric dtypes
    turn a frame into an ``object`` array holding ``pd.NA``, which NumPy cannot
    read. As ``float64`` with ``pd.NA`` as ``NaN`` they are ordinary numeric
    columns. Only these dtypes are converted: other extension dtypes (sparse,
    pyarrow-backed, ...) and all other columns, the index and the labels are
    kept. ``df`` itself is not modified, and anything that is not a DataFrame
    is returned unchanged.
    """
    if not isinstance(df, pd.DataFrame):
        return df
    cols = [i for i, dt in enumerate(df.dtypes) if isinstance(dt, _NULLABLE_NUMERIC)]
    if not cols:
        return df
    df = df.copy()
    for i in cols:
        df.isetitem(i, df.iloc[:, i].astype("float64"))
    return df


def evaluate_graph(
    G_est: np.ndarray,
    G_true: np.ndarray,
    exclude_self_loops: bool = False,
    search_domain_mask=None,
) -> dict:
    """Compare estimated graph to ground truth.

    Both inputs: [cause, effect, lag] with lag 0..max_lag.
    Self-loops at lag 0 are always excluded from evaluation.

    Parameters
    ----------
    G_est : ndarray, shape (d, d, max_lag+1)
        Estimated graph.
    G_true : ndarray, shape (d, d, max_lag+1)
        Ground truth graph.
    exclude_self_loops : bool, optional
        If *True*, exclude self-loops (autodependencies) at **all** lags from
        per-lag metrics, making them directly comparable with pair-level
        metrics. Default *False* (only lag-0 self-loops excluded).
    search_domain_mask : ndarray of bool, optional
        Score only these cells (same shape as the graphs), e.g. a result's
        ``search_domain_mask``: cells excluded by ``allowed_lags`` or other
        knowledge are left out of every count (pair-level metrics included).
        The default scores the full axis, where a true edge at an excluded
        lag counts as a miss; report both views, since the restricted one
        alone makes a wrong prior look perfect.

    Returns
    -------
    dict
        Dict with TPR, FPR, Precision, F1, SHD, the ``*_pair`` lag-collapsed
        variants, and three lag-resolved groups (see Notes).

    Notes
    -----
    Three additional groups are reported unconditionally, each with ``TP``,
    ``FP``, ``FN``, ``TPR``, ``Precision``, ``F1`` and ``SHD``:

    ``*_lag0``
        Lag 0 only, scored directed -- both ``(i, j)`` and ``(j, i)``.
    ``*_lag0_adj``
        Lag 0 only, scored as **adjacency**: both graphs are symmetrised and
        each pair is counted once from the upper triangle. This is the right
        metric for CPDAG-valued output, where an unoriented edge is a claim
        about adjacency rather than direction.
    ``*_lagpos``
        Lags >= 1 only, scored directed. Time order orients these, so no
        unoriented edge can occur and the choice above is irrelevant here.

    ``SHD`` is **invariant** to how an unoriented edge is rendered: a true
    ``X -> Y`` returned symmetric costs 1 TP + 1 FP, dropped costs 1 FN, and
    both give ``SHD = 1``. The choice moves F1 only, in opposite directions,
    which is why directed F1 is the wrong single number for a CPDAG. Prefer
    ``F1_lag0_adj`` at lag 0, ``F1_lagpos`` at lag >= 1, and ``SHD`` as the
    headline scalar.

    Raw counts are exposed in every group because pooling across datasets
    requires micro-averaging -- summing TP/FP/FN first and dividing once. A
    mean of per-dataset F1 silently swallows false positives on any dataset
    that has no true edges in the slice, where every method scores 0.
    """
    for name, arr in (("G_est", G_est), ("G_true", G_true)):
        if getattr(arr, "dtype", None) is not None and arr.dtype.kind in "USO":
            raise TypeError(
                f"{name} is a string array ({arr.dtype}), which cannot be "
                "scored. This looks like the lossless edge-mark rendering "
                "from result.to_marks(); pass result.to_binary(...) instead."
            )
    graphs = {"G_est": np.asarray(G_est), "G_true": np.asarray(G_true)}
    for name, arr in graphs.items():
        # Casting straight to int8 truncates scores in (0, 1) to "no edge"
        # and wraps integers >= 256, so non-binary input is rejected instead.
        if not np.isin(arr, (0, 1)).all():
            raise ValueError(
                f"{name} must be a binary graph (0/1 or bool entries). "
                "Threshold scores first, e.g. "
                "temporal_bootstrap(...)['persistence'] >= 0.6."
            )
    G_est = (graphs["G_est"] != 0).astype(np.int8)
    G_true = (graphs["G_true"] != 0).astype(np.int8)
    if G_est.shape != G_true.shape:
        raise ValueError(f"Shape mismatch: {G_est.shape} vs {G_true.shape}")
    domain = None
    if search_domain_mask is not None:
        domain = np.asarray(search_domain_mask, dtype=bool)
        if domain.shape != G_est.shape:
            raise ValueError(
                f"search_domain_mask has shape {domain.shape}, the graphs "
                f"{G_est.shape}"
            )
        # out-of-domain cells count nowhere, the pair metrics included
        G_est = G_est * domain
        G_true = G_true * domain

    d = G_est.shape[0]
    # Build mask excluding self-loops
    mask = np.ones(G_est.shape, dtype=bool) if domain is None else domain.copy()
    if exclude_self_loops:
        for i in range(d):
            mask[i, i, :] = False
    else:
        for i in range(d):
            mask[i, i, 0] = False

    est_flat = G_est[mask].astype(bool)
    true_flat = G_true[mask].astype(bool)

    tp = int(np.sum(est_flat & true_flat))
    fp = int(np.sum(est_flat & ~true_flat))
    fn = int(np.sum(~est_flat & true_flat))
    tn = int(np.sum(~est_flat & ~true_flat))

    tpr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    precision_val = tp / max(tp + fp, 1)
    recall = tpr
    f1 = 2 * precision_val * recall / max(precision_val + recall, 1e-12)
    shd = fp + fn  # Structural Hamming Distance

    # Pair-level metrics (collapse lags): did we get the (cause→effect) link?
    d = G_est.shape[0]
    est_pair = G_est.any(axis=2).astype(bool)
    true_pair = G_true.any(axis=2).astype(bool)
    pair_mask = np.ones((d, d), dtype=bool)
    np.fill_diagonal(pair_mask, False)
    if domain is not None:
        pair_mask &= domain.any(axis=2)  # a pair with no searched lag counts nowhere
    ep = est_pair[pair_mask]
    tp_p = true_pair[pair_mask]
    pair_tp = int(np.sum(ep & tp_p))
    pair_fp = int(np.sum(ep & ~tp_p))
    pair_fn = int(np.sum(~ep & tp_p))
    pair_tn = int(np.sum(~ep & ~tp_p))
    shd_pair = pair_fp + pair_fn
    tpr_pair = pair_tp / max(pair_tp + pair_fn, 1)
    fpr_pair = pair_fp / max(pair_fp + pair_tn, 1)
    prec_pair = pair_tp / max(pair_tp + pair_fp, 1)
    rec_pair = tpr_pair
    f1_pair = 2 * prec_pair * rec_pair / max(prec_pair + rec_pair, 1e-12)

    out = {
        "TPR": tpr,
        "FPR": fpr,
        "Precision": precision_val,
        "F1": f1,
        "SHD": shd,
        "SHD_pair": shd_pair,
        "F1_pair": f1_pair,
        "TPR_pair": tpr_pair,
        "FPR_pair": fpr_pair,
        "Precision_pair": prec_pair,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }
    out.update(_lag_resolved_metrics(G_est, G_true, mask))
    return out


def _counts_to_metrics(tp: int, fp: int, fn: int, suffix: str) -> dict:
    """Derive TPR / Precision / F1 / SHD from raw counts, keyed by suffix."""
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    return {
        f"TP_{suffix}": tp,
        f"FP_{suffix}": fp,
        f"FN_{suffix}": fn,
        f"TPR_{suffix}": rec,
        f"Precision_{suffix}": prec,
        f"F1_{suffix}": 2 * prec * rec / max(prec + rec, 1e-12),
        f"SHD_{suffix}": fp + fn,
    }


def _lag_resolved_metrics(G_est, G_true, mask) -> dict:
    """Lag-0 directed, lag-0 adjacency, and lag>=1 directed metric groups.

    ``mask`` is the self-loop exclusion mask already built by the caller, so
    these groups honour ``exclude_self_loops`` exactly as the pooled metrics
    do.
    """
    d = G_est.shape[0]
    est = G_est.astype(bool)
    true = G_true.astype(bool)

    # --- lag 0, directed -------------------------------------------------
    m0 = mask[:, :, 0]
    e0, t0 = est[:, :, 0] & m0, true[:, :, 0] & m0
    out = _counts_to_metrics(
        int(np.sum(e0 & t0)), int(np.sum(e0 & ~t0)), int(np.sum(~e0 & t0)), "lag0"
    )

    # --- lag 0, adjacency ------------------------------------------------
    # Symmetrise BOTH graphs and count each pair once. Symmetrising only the
    # estimate would turn a correctly found X -> Y into 1 TP + 1 FP.
    iu = np.triu_indices(d, 1)
    ea = (e0 | e0.T)[iu]
    ta = (t0 | t0.T)[iu]
    out.update(
        _counts_to_metrics(
            int(np.sum(ea & ta)),
            int(np.sum(ea & ~ta)),
            int(np.sum(~ea & ta)),
            "lag0_adj",
        )
    )

    # --- lags >= 1, directed ---------------------------------------------
    if G_est.shape[2] > 1:
        mp = mask[:, :, 1:]
        ep, tp_ = est[:, :, 1:] & mp, true[:, :, 1:] & mp
        counts = (
            int(np.sum(ep & tp_)),
            int(np.sum(ep & ~tp_)),
            int(np.sum(~ep & tp_)),
        )
    else:
        counts = (0, 0, 0)
    out.update(_counts_to_metrics(*counts, "lagpos"))
    return out


def precision(s_true, s1):
    """Calculate the precision metric.

    The ratio of the intersection of two sets to the size of the second set.

    Precision is defined as ``len(s_true & s1) / len(s1)``.

    Parameters
    ----------
    s_true : iterable
        The ground truth set or list of elements.
    s1 : iterable
        The predicted set or list of elements.

    Returns
    -------
    float
        The precision value. Returns 0 if the second set is empty.
    """
    s = set(s_true).intersection(s1)
    if len(s1) > 0:
        return len(s) / len(s1)
    else:
        return 0


def recall(s_true, s1):
    """Calculate the recall metric.

    Measures the proportion of relevant items (from ``s_true``) that are
    present in the predicted set (``s1``).

    Parameters
    ----------
    s_true : iterable
        The ground truth set of relevant items.
    s1 : iterable
        The predicted set of items.

    Returns
    -------
    float
        The recall value, calculated as the size of the intersection of
        ``s_true`` and ``s1`` divided by the size of ``s_true``. Returns
        ``np.nan`` if ``s_true`` is empty, as recall is undefined in that
        case.
    """
    s = set(s_true).intersection(s1)
    if len(s_true) > 0:
        return len(s) / len(s_true)
    else:
        return np.nan


def precision_recall(s1, s2):
    """Calculate the precision and recall between two sets.

    Parameters
    ----------
    s1 : set
        The ground-truth set.
    s2 : set
        The predicted set.

    Returns
    -------
    tuple
        A tuple containing precision and recall values.

        - precision (float): The ratio of the intersection of ``s1``
          and ``s2`` to the size of ``s2``.
        - recall (float): The ratio of the intersection of ``s1`` and
          ``s2`` to the size of ``s1``.

    Notes
    -----
    This function assumes the existence of ``precision`` and ``recall``
    functions that compute the respective metrics based on the provided
    sets.
    """
    return precision(s1, s2), recall(s1, s2)


def shd_2d(s1, s2, double_for_anticausal=True):
    """Compute the Structural Hamming Distance (SHD) between two adjacency matrices.

    SHD is a metric used to compare graphs by their adjacency matrices. It
    calculates the number of edges that are either missing or incorrectly
    present in the target graph. For directed graphs, an edge in the wrong
    direction counts as two mistakes: one for the incorrect direction and one
    for the missing correct direction. The ``double_for_anticausal`` parameter
    determines whether to count such mistakes as double.

    Parameters
    ----------
    s1 : np.ndarray
        The first binary adjacency matrix.
    s2 : np.ndarray
        The second binary adjacency matrix to compare against.
    double_for_anticausal : bool, optional
        If True, counts mistakes for edges in the wrong direction as
        double. If False, treats them as single mistakes. Default True.

    Returns
    -------
    int
        The Structural Hamming Distance between the two adjacency matrices.
    """
    diff = _entry_mismatch(s1, s2)
    if double_for_anticausal:
        return int(np.count_nonzero(diff))
    else:
        return _shd_undirected_pairs(diff)


def _entry_mismatch(s1, s2):
    """Boolean mask of entries where two graphs differ.

    Compares with ``!=`` rather than subtracting, so bool and unsigned input
    work. Shapes must match exactly; mismatched shapes (including
    broadcastable ones) raise ``ValueError``.
    """
    s1, s2 = np.asarray(s1), np.asarray(s2)
    if s1.shape != s2.shape:
        raise ValueError(f"Shape mismatch: {s1.shape} vs {s2.shape}")
    return s1 != s2


def _shd_undirected_pairs(diff):
    """Count a square difference matrix with each unordered pair at most once.

    An off-diagonal pair (i, j) counts once whether one or both of ``[i, j]``
    and ``[j, i]`` differ; a diagonal entry (self-loop) has no mirror and
    counts once on its own.
    """
    diff = np.asarray(diff) != 0
    pairs = np.triu(diff | diff.T, k=1).sum()
    return int(pairs + np.trace(diff))


def shd_3d(s1, s2, double_for_anticausal=True):
    """Compute the Structural Hamming Distance (SHD) between two 3D adjacency matrices.

    SHD is a metric used to compare graphs by their adjacency matrices. It
    calculates the number of edges that are either missing or incorrectly
    present in the target graph. For directed graphs, SHD can count two
    mistakes for an edge: one for the edge being in the wrong direction and
    another for the edge missing in the correct direction. The
    ``double_for_anticausal`` parameter determines whether to account for
    this double counting.

    Parameters
    ----------
    s1 : numpy.ndarray
        A 3D binary adjacency matrix representing the first graph.
    s2 : numpy.ndarray
        A 3D binary adjacency matrix representing the second graph.
    double_for_anticausal : bool
        If True, counts both mistakes for edges in the wrong direction.
        If False, a contemporaneous (lag-0) pair counts once however its two
        directions differ; lagged links, which have no reverse direction, each
        count once.

    Returns
    -------
    int
        The Structural Hamming Distance between the two graphs.
    """

    diff = _entry_mismatch(s1, s2)
    if double_for_anticausal:
        return int(np.count_nonzero(diff))
    else:
        # Only lag 0 has a reverse direction: at lag >= 1, [i, j, tau] and
        # [j, i, tau] are different links and each counts on its own.
        if diff.shape[2] == 0:
            return 0
        lag0 = _shd_undirected_pairs(diff[:, :, 0])
        return int(lag0 + np.count_nonzero(diff[:, :, 1:]))


def precision_recall_3d(g_true_3d, g_est_3d):
    """Calculate precision and recall for 3D graphs.

    This function computes the precision and recall metrics for comparing
    two 3D graphs, ``g_true_3d`` (ground truth) and ``g_est_3d`` (estimated
    graph). It assumes the graphs are represented as 3D numpy arrays.

    Parameters
    ----------
    g_true_3d : numpy.ndarray
        Ground truth 3D graph represented as a numpy array. The array
        should have shape (N, N, T), where N is the number of nodes and
        T is the number of time steps.
    g_est_3d : numpy.ndarray
        Estimated 3D graph represented as a numpy array. The array should
        have the same shape as ``g_true_3d``.

    Returns
    -------
    tuple
        A tuple containing:

        - precision (float): The ratio of correctly identified links to
          the total number of links in the estimated graph.
        - recall (float): The ratio of correctly identified links to the
          total number of links in the ground truth graph.

    Notes
    -----
    Nonzero entries count as links, so bool and integer graphs give the same
    result. The function works on a copy of ``g_true_3d`` with the diagonal
    of the second layer (index 1) set to zero, so self-links from t-1 to t
    are ignored; the input is not modified. A graph with only lag 0 has no
    such layer and is used as is. Precision is calculated as ``nTP / nDisc``, where
    ``nTP`` is the number of true positives (correct links) and ``nDisc``
    is the total number of links in the estimated graph. Recall is
    calculated as ``nTP / L``, where ``L`` is the total number of links
    in the ground truth graph. A small value (1e-12) is added to ``nDisc``
    to avoid division by zero, so precision is 0.0 for an empty estimate.
    If the ground truth has no links once lag-1 self-loops are removed,
    recall is defined as 0.0 with no warning, matching ``evaluate_graph``.
    This differs from ``recall``, which returns ``np.nan`` for an empty set.
    """
    # Exclude lag-1 self-loops (autoregression) from ground truth so CEDAR,
    # which never discovers Xi(t-1)→Xi(t) by design, is not penalised for them.
    # Compare as booleans: with bool input ``g_est_3d + g_true_3d`` is a
    # logical OR and never equals 2, so every link was missed.
    g_true_3d = np.asarray(g_true_3d) != 0
    g_est_3d = np.asarray(g_est_3d) != 0
    if g_true_3d.shape != g_est_3d.shape:
        raise ValueError(f"Shape mismatch: {g_true_3d.shape} vs {g_est_3d.shape}")
    if g_true_3d.shape[2] > 1:
        np.fill_diagonal(g_true_3d[:, :, 1], False)
    nTP = np.sum(g_est_3d & g_true_3d)  # correct link
    L = g_true_3d.sum()  # number of links
    nDisc = g_est_3d.sum()
    nDisc = nDisc + 1e-12 if nDisc == 0 else nDisc
    recall = nTP / L if L > 0 else 0.0
    return nTP / nDisc, recall  # precision, recall


# Logging formatter supporting colorized output
class LogFormatter(logging.Formatter):
    """Logging formatter with optional ANSI color output."""

    COLOR_CODES = {
        logging.CRITICAL: "\033[1;35m",  # bright/bold magenta
        logging.ERROR: "\033[1;31m",  # bright/bold red
        logging.WARNING: "\033[1;33m",  # bright/bold yellow
        logging.INFO: "\033[0;37m",  # white / light gray
        logging.DEBUG: "\033[1;30m",  # bright/bold black / dark gray
    }

    RESET_CODE = "\033[0m"

    def __init__(self, color, *args, **kwargs):
        super(LogFormatter, self).__init__(*args, **kwargs)
        self.color = color

    def format(self, record, *args, **kwargs):
        if self.color and record.levelno in self.COLOR_CODES:
            record.color_on = self.COLOR_CODES[record.levelno]
            record.color_off = self.RESET_CODE
        else:
            record.color_on = ""
            record.color_off = ""
        return super(LogFormatter, self).format(record, *args, **kwargs)


def set_up_logging(
    logger_name,
    console_log_output,
    console_log_level,
    console_log_color,
    logfile_file,
    logfile_log_level,
    logfile_log_color,
    log_line_template,
    mode="a",
):
    # Usage example for setting up logging:
    # set_up_logging(
    #     logger_name="my_logger",
    #     console_log_output="stdout",
    #     console_log_level="warning",
    #     console_log_color=True,
    #     logfile_file="script.log",
    #     logfile_log_level="debug",
    #     logfile_log_color=False,
    #     log_line_template=(
    #         "%(color_on)s[%(created)d] [%(threadName)s] [%(levelname)-8s] "
    #         "%(message)s%(color_off)s"
    #     )
    # )
    # Create logger
    # For simplicity, we use the root logger, i.e., call 'logging.getLogger()'
    # without a name argument. This way, we can use module methods for logging
    # throughout the script. Alternatively, export the logger using:
    # 'global logger; logger = logging.getLogger("<name>")'
    logging.root.handlers = []  # KILL ALL LOGGERS
    logger = logging.getLogger(logger_name)

    # Set global log level to 'debug' (required for handler levels to work)
    logger.setLevel(logging.DEBUG)

    # Create console handler
    console_log_output = console_log_output.lower()
    if console_log_output == "stdout":
        console_log_output = sys.stdout
    elif console_log_output == "stderr":
        console_log_output = sys.stderr
    else:
        print(f"Failed to set console output: invalid output: '{console_log_output}'")
        return False
    console_handler = logging.StreamHandler(console_log_output)

    # Set console log level
    try:
        console_handler.setLevel(
            console_log_level.upper()
        )  # only accepts uppercase level names
    except ValueError:
        print(f"Failed to set console log level: invalid level: '{console_log_level}'")
        return False

    # Create and set formatter, add console handler to logger
    console_formatter = LogFormatter(fmt=log_line_template, color=console_log_color)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # Create log file handler
    try:
        logfile_handler = logging.FileHandler(logfile_file, mode=mode)
    except Exception as exception:
        print(f"Failed to set up log file: {exception}")
        logger.removeHandler(console_handler)
        return False

    # Set log file log level
    try:
        logfile_handler.setLevel(
            logfile_log_level.upper()
        )  # only accepts uppercase level names
    except ValueError:
        print(f"Failed to set log file log level: invalid level: '{logfile_log_level}'")
        logfile_handler.close()
        logger.removeHandler(console_handler)
        return False

    # Create and set formatter, add log file handler to logger
    logfile_formatter = LogFormatter(fmt=log_line_template, color=logfile_log_color)
    logfile_handler.setFormatter(logfile_formatter)
    logger.addHandler(logfile_handler)

    # Success
    return logger


def pair_auroc(score_3d, gt_3d, exclude_self_loops=True):
    """Threshold-free pair-level AUROC of an edge-score matrix vs ground truth.

    This is the metric neural SDE structure learners (e.g. SCOTCH, Wang et al.
    ICLR 2024) report, so it lets a constraint-based CI-test-in-a-pipeline result
    be compared head-to-head with them. For a constraint-based method, pass a
    continuous edge score where **higher = more likely a true edge** -- e.g.
    ``1 - pvalue_matrix`` from ``run_cdnots_plus`` (``res.pvalue_matrix``).
    That is a heuristic score, most comparable when every cell comes from the
    same CI procedure and cutoff (CDNOTS+ lag-refinement cells hold their
    latest refinement p-value instead).

    Both inputs are ``(cause, effect, lag)``. Lags are collapsed to a summary
    graph via the max over lags (an edge exists at *any* lag), matching how these
    benchmarks score the summary adjacency. Self-loops are excluded by default.

    Parameters
    ----------
    score_3d : np.ndarray, shape (d, d, max_lag+1)
        Continuous edge scores, higher = more confident an edge exists.
    gt_3d : np.ndarray, shape (d, d, max_lag+1)
        Binary ground-truth graph.
    exclude_self_loops : bool, optional
        Exclude the diagonal (auto-dependencies) from the AUROC. Default True.

    Returns
    -------
    float or None
        Pair-level AUROC, or ``None`` when ground truth has only one class among
        the scored pairs (AUROC undefined).
    """
    from sklearn.metrics import roc_auc_score

    score = np.nan_to_num(np.asarray(score_3d, dtype=float), nan=0.0)
    gt = np.asarray(gt_3d)
    if score.ndim < 3 or gt.ndim < 3 or score.shape[:2] != gt.shape[:2]:
        raise ValueError(
            f"score_3d and gt_3d must both be (d, d, max_lag+1) over the same "
            f"variables, got shapes {score.shape} and {gt.shape}"
        )
    d = gt.shape[0]

    score_pairs = score.max(axis=2)
    gt_pairs = (gt.max(axis=2) > 0).astype(np.int8)

    if exclude_self_loops:
        mask = ~np.eye(d, dtype=bool)
    else:
        mask = np.ones((d, d), dtype=bool)

    y_true = gt_pairs[mask].ravel()
    y_score = score_pairs[mask].ravel()

    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return None
    return float(roc_auc_score(y_true, y_score))
