"""
This file has been modified by Mohammad Fesanghary on July 28 2025.
Original Package: causal-learn 1.9.0
Original License: MIT License
"""

# SPDX-License-Identifier: MIT

import contextlib
import functools
import numbers
import threading
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._warnings import external_stacklevel
from ..ci_tests._backend import get_backend
from ..ci_tests.abstain import last_outcome
from ..ci_tests.kci import apply_H, rbf_kernel_gpu
from ..utils._embedding import build_lagged_array
from ..utils.helpers import normalize_nullable_numeric
from ._graph_copy import copy_graph
from .ancestral import (
    count_c_cols,
    merge_allowed_lags,
    refuse_slot_indexed,
    reject_lag_list,
)
from .context_condition import (
    C_CONDITION_MODES,
    C_GATE_ALPHA,
    ContextConditionedTest,
    trend_gate,
)
from .meek import completes_forbidden_path, meek, reaches
from .result import CdnotsResult
from .skeleton_discovery import (
    c_lag_cnst,
    initialize_graph,
    lag_verification_pass,
    mci_skeleton,
    release_sepsets,
    skeleton_cnst,
    skeleton_discovery,
    skeleton_discovery_pervar,
)
from .trace import own_record, snapshot, trace_stage
from .uc_sepset import uc_sepset, validate_majority_gamma, validate_priority

_C_PRESETS = {
    "linear": lambda T: np.arange(T, dtype=float).reshape(-1, 1),
    "linear+sin": lambda T: np.column_stack(
        [np.arange(T, dtype=float), np.sin(2 * np.pi * np.arange(T) / T)]
    ),
    "linear+exp": lambda T: np.column_stack(
        [np.arange(T, dtype=float), np.exp(np.arange(T, dtype=float) / T) - 1]
    ),
    "linear+quad": lambda T: np.column_stack(
        [np.arange(T, dtype=float), np.arange(T, dtype=float) ** 2 / T]
    ),
    "step": lambda T: (np.arange(T) >= T // 2).astype(float).reshape(-1, 1),
    "step+linear": lambda T: np.column_stack(
        [(np.arange(T) >= T // 2).astype(float), np.arange(T, dtype=float)]
    ),
}

_C_PRESET_LABELS = {
    "linear": ["C_lin"],
    "step": ["C_step"],
    "step+linear": ["C_step", "C_lin"],
    "linear+sin": ["C_lin", "C_sin"],
    "linear+exp": ["C_lin", "C_exp"],
    "linear+quad": ["C_lin", "C_quad"],
}


def _check_c_array_length(n_rows: int, T: int) -> None:
    """Raise when a custom ``c_array`` does not have one row per row of the data.

    It is aligned by position, so a short array would leave NaN C values in
    the last rows and a long one would add rows of NaN data.
    """
    if n_rows != T:
        raise ValueError(
            f"c_array has {n_rows} rows but df has {T}; it must have one row "
            "per row of df"
        )


def make_c_array(T: int, preset: str = "linear") -> np.ndarray:
    """Build a C nonstationarity indicator array for use with run_cdnots.

    Parameters
    ----------
    T : int
        Length of the time series.
    preset : str
        One of ``'linear'``, ``'linear+sin'``, ``'linear+exp'``, ``'linear+quad'``,
        ``'step'``, ``'step+linear'``.

    Returns
    -------
    np.ndarray
        Array of shape ``(T, k)``, where ``k`` depends on the preset.
    """
    if preset not in _C_PRESETS:
        raise ValueError(
            f"Unknown preset '{preset}'. Options: {list(_C_PRESETS.keys())}"
        )
    return _C_PRESETS[preset](T)


#: Fewest embedded rows a CI test can use: a correlation needs at least three.
_MIN_EMBEDDED_ROWS = 3


def _check_embedded_rows(data, lags, block_id):
    """Refuse an embedding that left too few rows to test anything.

    With ``block_id`` every run loses its first ``2 * max_lag`` rows, so short
    runs can leave nothing at all -- after which CDNOTS failed with a singular
    matrix and CDNOTS+ returned every lagged edge, having tested none.
    """
    n = len(data)
    if n >= _MIN_EMBEDDED_ROWS:
        return
    where = (
        "each block's first 2 * max_lag rows are dropped"
        if block_id is not None
        else "the first 2 * max_lag rows are dropped"
    )
    raise ValueError(
        f"the lag embedding left {n} usable row(s) once {where} "
        f"(max_lag={max(lags) if lags else 0}); at least "
        f"{_MIN_EMBEDDED_ROWS} are needed. Use longer runs or lower num_lags."
    )


def _check_embedded_contexts(data, lags, n_cols, num_c_cols, block_id=None):
    """Refuse a context column the lag embedding left constant or redundant.

    The pre-embedding check sees every row; with ``block_id`` the embedding
    then drops the first ``2 * max_lag`` rows of each run, so an indicator
    whose only nonzero rows sit in short runs can come out all zero -- and
    surface later as an opaque ``LinAlgError`` in the CI test.
    """
    if not num_c_cols or 0 not in lags or not len(data):
        return
    base = list(lags).index(0) * n_cols
    c = data[:, base + n_cols - num_c_cols : base + n_cols]
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = np.nanstd(np.asarray(c, dtype=float), axis=0)
    dead = np.where(~(sd >= 1e-12))[0]
    if len(dead):
        if block_id is None:
            where = (
                "the frame's first 2 * max_lag rows are dropped for the lag "
                "embedding: the rows where they vary all sit there. Drop those "
                "columns, or lower num_lags."
            )
        else:
            where = (
                "each block's first 2 * max_lag rows are dropped for the lag "
                "embedding: the rows where they vary all sit in runs that "
                "short. Drop those blocks or columns, or lower num_lags."
            )
        raise ValueError(f"context column(s) {dead.tolist()} are constant once {where}")
    # And linearly dependent columns (an exact duplicate, say): the CI tests
    # invert their covariance, so they either fail on a singular matrix or
    # condition each duplicate on the other. Judged on the rows where the
    # columns involved are all finite, since a block without a context frame
    # contributes NaN rows.
    c = np.asarray(c, dtype=float)
    kept, dependent = [], []
    for i in range(c.shape[1]):
        cols = kept + [i]
        rows = np.isfinite(c[:, cols]).all(axis=1)
        if rows.sum() <= len(cols):
            kept.append(i)
            continue
        design = np.hstack([np.ones((int(rows.sum()), 1)), c[rows][:, cols]])
        if np.linalg.matrix_rank(design) == len(cols) + 1:
            kept.append(i)
        else:
            dependent.append(i)
    if dependent:
        raise ValueError(
            f"context column(s) {dependent} are linear combinations of the "
            f"other context columns (and the intercept) on the rows the lag "
            f"embedding keeps; drop them."
        )


def _allowed_of(knowledge):
    """``knowledge``'s ``allowed_lags`` (None without one)."""
    get = getattr(knowledge, "get_allowed_lags", None)
    return get() if get is not None else None


def _build_result(
    cg_obj,
    cg_tig,
    pvalue_matrix,
    pvals,
    df_orig,
    var_names_orig,
    include_C,
    lv_stats,
    num_lags,
    alpha,
    priority,
    stable,
    num_c_cols=1,
    c_node_names=None,
    undirected_policy="bidirected",
    block_id=None,
    knowledge_plan=None,
    background_knowledge=None,
):
    """Package discovery outputs into a CdnotsResult, replacing method-patching.

    ``pvalue_matrix`` is NaN outside the result's ``search_domain_mask``,
    which includes the cells ``background_knowledge`` (the causal-learn
    knowledge the skeleton used, raw or compiled) forbade."""
    result = CdnotsResult(
        graph=cg_obj,
        cg_tig=cg_tig,
        pvalue_matrix=pvalue_matrix,
        pvals=pvals if pvals is not None else [],
        var_names=var_names_orig,
        num_lags=num_lags,
        include_C=include_C,
        alpha=alpha,
        priority=priority,
        stable=stable,
        lag_verify_stats=lv_stats,
        df=df_orig,
        num_c_cols=num_c_cols,
        c_node_names=c_node_names,
        undirected_policy=undirected_policy,
    )
    # Where discovery kept the seams; the post-hoc methods warn on it.
    result.block_id = block_id
    result.knowledge_plan = knowledge_plan
    result.background_knowledge_forbidden = background_knowledge_forbidden_cells(
        background_knowledge, np.shape(cg_tig)
    )
    return result._mask_pvalues_outside_domain()


def background_knowledge_forbidden_cells(background_knowledge, shape):
    """The ``cg_tig`` cells ``(cause, effect, lag)`` a causal-learn
    BackgroundKnowledge rules out, as the skeleton reads it: a lagged cell
    when both directions of its lag-0-anchored pair (``cause`` at slot
    ``lag``, ``effect`` at slot 0) are forbidden (the skeleton keeps a pair
    otherwise), a lag-0 cell when its direction is forbidden. Raw knowledge
    given as ``background_knowledge=`` is honoured by the skeleton but has no
    :class:`~.ancestral.ConstraintPlan`, so this is how it reaches
    ``search_domain_mask``. An empty frozenset without knowledge or for a
    shape that is not ``(n, n, L + 1)``."""
    if background_knowledge is None or len(shape) != 3 or shape[0] != shape[1]:
        return frozenset()
    from causallearn.graph.GraphNode import GraphNode

    n, n_lags = shape[0], shape[2]
    nodes = {}

    def node(idx):
        if idx not in nodes:
            nodes[idx] = GraphNode(f"X{idx}")
        return nodes[idx]

    forbidden = background_knowledge.is_forbidden
    cells = set()
    for lag in range(n_lags):
        for i in range(n):
            cause = node(i + lag * n)
            for j in range(n):
                if lag == 0 and i == j:
                    continue
                effect = node(j)
                if forbidden(cause, effect) and (lag == 0 or forbidden(effect, cause)):
                    cells.add((i, j, lag))
    return frozenset(cells)


# Phase three scores every candidate edge (both directions) against the same C,
# so the C-only part of the statistic -- the C kernel and the T x T
# pseudo-inverse of (K_C + lambda I) -- is the same in every call. Keep the last
# one (keyed on the backend, the resolved device -- with its CUDA index --, dtype
# and the exact C values) instead of rebuilding it per candidate; the values are
# computed exactly as before. Caching is on only while ``phase_three`` runs, and
# the cache is emptied on every exit, so a direct ``infer_nonsta_dir`` call
# behaves as before and leaves nothing behind.
# The state is per thread, so fits run concurrently in threads neither share
# (and evict) one entry nor race on the depth counter.
_C_TERMS = threading.local()  # .depth (> 0 while phase three runs), .cache


def _c_state():
    """This thread's C-terms state (created on first use)."""
    st = _C_TERMS
    if not hasattr(st, "depth"):
        st.depth = 0
        st.cache = {}
    return st


@contextlib.contextmanager
def _caching_c_terms():
    """Cache the C terms inside the block; empty the cache when it exits
    (return or raise), so its T x T arrays (possibly on a GPU) do not outlive
    the call. Nesting-safe, and per thread."""
    st = _c_state()
    st.depth += 1
    try:
        yield
    finally:
        st.depth -= 1
        if st.depth == 0:
            st.cache.clear()


def _clears_c_terms(fn):
    """Run ``fn`` with C-terms caching on (see ``_caching_c_terms``)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _caching_c_terms():
            return fn(*args, **kwargs)

    return wrapper


def _c_terms(be, tensor_C, c_values, device, fdt, lambd):
    """``(ktt, invK2)`` for this C, from the one-entry cache when it matches.

    Outside ``_caching_c_terms`` (e.g. a direct ``infer_nonsta_dir`` call) the
    terms are computed and not stored."""
    st = _c_state()
    if not st.depth:
        return _build_c_terms(be, tensor_C, device, fdt, lambd)
    # The float32 values are what tensor_C holds (and all the kernel sees).
    c32 = np.ascontiguousarray(c_values, dtype=np.float32)
    # The device tensor_C is on, e.g. "cuda:1" (the caller's "cuda" is an alias
    # for whichever GPU is current).
    on = str(be.device_of(tensor_C))
    key = (be.name, on, str(fdt), lambd, c32.shape, c32.tobytes())
    hit = st.cache.get(key)
    if hit is not None:
        return hit
    ktt, invK2 = _build_c_terms(be, tensor_C, device, fdt, lambd)
    st.cache.clear()
    st.cache[key] = (ktt, invK2)
    return ktt, invK2


def _build_c_terms(be, tensor_C, device, fdt, lambd):
    """The C kernel and pinv(K_C + lambda I), computed fresh."""
    xp = be.xp
    T = tensor_C.shape[0]
    eye = xp.eye(T, dtype=fdt, device=device)
    ktt = xp.astype(rbf_kernel_gpu(tensor_C, 1), xp.float32)
    invK2 = be.pinv_hermitian_safe(ktt + lambd * eye)
    return ktt, invK2


# Like torch, give a silent inf/NaN on degenerate input (a constant column, an
# empty median) instead of NumPy divide/invalid warnings: phase 3 calls this once
# per candidate edge and skips NaN scores; ``-W error`` must not turn them into
# exceptions. No effect on the torch backend.
@np.errstate(divide="ignore", invalid="ignore")
def infer_nonsta_dir(X, Y, c_indx, width="empirical", backend=None):
    """Estimate the test statistic to decide the orientation (equation 16 in cd-nod paper).

    Parameters
    ----------
    X : array-like
        1D or 2D array or DataFrame.
    Y : array-like
        1D or 2D array or DataFrame.
    c_indx : array-like
        Time index.
    width : str
        Kernel width.
    backend : str, optional
        ``"torch"``, ``"numpy"`` or ``None``/``"auto"`` (torch on CUDA when
        available, else NumPy). On torch the statistic runs on CUDA when
        available, as before.

    Returns
    -------
    float
        Test statistic.
    """
    if backend is None or backend == "auto":
        # CUDA when available, as before; otherwise NumPy, like a CI test's
        # "auto" on the CPU.
        from ..ci_tests._device import (
            _cuda_available,
            _torch_broken,
            _warn_broken_torch,
        )

        if _torch_broken():  # say once why CUDA is not used
            _warn_broken_torch()
        backend = "torch" if _cuda_available() else "numpy"
    be = get_backend(backend)
    xp = be.xp

    T, d = X.shape

    device = "cpu"
    if be.name == "torch" and be.torch.cuda.is_available():
        device = "cuda"
    tensor_X = be.asarray(np.array(X.values), dtype=xp.float32, device=device)
    tensor_Y = be.asarray(np.array(Y.values), dtype=xp.float32, device=device)
    c_indx = c_indx.tail(X.shape[0])
    c_values = np.array(c_indx.values)
    tensor_C = be.asarray(c_values, dtype=xp.float32, device=device)
    fdt = be.default_float()  # torch.eye / torch.ones used the default dtype

    def _centred_std(t):
        t = t - xp.mean(t, axis=0)
        return t, xp.std(t, axis=0, correction=1)

    def _standardize(t, std, ndim):
        if ndim != 1:
            return t @ be.diag(1 / std)
        return xp.reshape(t / std, (-1, 1))

    # normalize
    tensor_X, std_X = _centred_std(tensor_X)
    tensor_Y, std_Y = _centred_std(tensor_Y)
    # A constant column has nothing to standardise: the kernels would be all
    # NaN, which the CPU solvers pass through to a NaN statistic but CUDA's
    # eigensolver rejects (LinAlgError). NaN here on every backend; phase three
    # then abstains.
    if be.item(xp.any(std_X == 0)) or be.item(xp.any(std_Y == 0)):
        return float("nan")
    # A constant C (every column) carries no time information: the distances
    # the medians are taken over are zero in exact arithmetic, but float32
    # rounding can leave tiny positive ones (on some BLAS builds), giving a
    # meaningless finite score. NaN, so phase three abstains.
    c_rows = xp.reshape(tensor_C, (T, -1))
    if be.item(xp.all(xp.max(c_rows, axis=0) == xp.min(c_rows, axis=0))):
        return float("nan")
    tensor_X = _standardize(tensor_X, std_X, X.ndim)
    tensor_Y = _standardize(tensor_Y, std_Y, Y.ndim)

    def _sq_dist(M):
        if be.name == "numpy":
            # d_i + d_j - 2 M by broadcasting: the same values as the matmul form
            # below (diag @ ones only adds exact zeros) without two O(T^3) products
            d = xp.linalg.diagonal(M)
            return (d[:, None] + d[None, :]) - 2 * M
        diag = be.diag(xp.linalg.diagonal(M))
        ones = xp.ones(M.shape, dtype=fdt, device=device)
        return (diag @ ones) + (ones @ diag) - 2 * M

    def _median_lower_tri(D):
        dists = xp.reshape(xp.tril(D, k=-1), (-1,))
        return be.median_lower(dists[dists > 0])

    eye = xp.eye(T, dtype=fdt, device=device)
    lambd = 2  # may need training
    kyy = rbf_kernel_gpu(tensor_Y, width)

    # P(Y|X)
    kxx = rbf_kernel_gpu(tensor_X, width)
    ktt, invK2 = _c_terms(be, tensor_C, c_values, device, fdt, lambd)

    invK = be.pinv_hermitian_safe(kxx * ktt + lambd * eye)  # symmetric matrix
    kxx3 = kxx**3
    prod_invK = invK @ kyy @ invK
    Ml = (1 / T**2) * ktt * (kxx3 * prod_invK) * ktt  # linear kernel
    D = _sq_dist(Ml)  # square distance
    sigma2_square = _median_lower_tri(D)  # Gaussian kernel
    Mg = xp.exp(-D / sigma2_square / 2)

    # P(X)
    Ml2 = ktt @ invK2 @ kxx @ invK2 @ ktt  # linear kernel
    D2 = _sq_dist(Ml2)
    sigma2_square2 = _median_lower_tri(D2)
    Mg2 = xp.exp(-D2 / sigma2_square2 / 2)

    Mg = apply_H(Mg)
    Mg2 = apply_H(Mg2)
    summ = be.item(xp.sum(Mg.T * Mg2))
    testStat = (1 / T**2) * summ

    return testStat


def _ci_test_name(indep_test):
    """Class name of the CI test, through the wrappers discovery adds."""
    # _base first: ContextConditionedTest keeps its test there and forwards
    # other attribute lookups to it.
    for attr in ("_base", "inner", "inner_cit", "base", "_inner"):
        inner = getattr(indep_test, attr, None)
        if inner is not None and not isinstance(inner, (str, int, float)):
            return _ci_test_name(inner)
    return type(indep_test).__name__


def _knowledge_decisions(cg, earlier=None):
    """Take the skeleton's ``knowledge_decisions`` record off ``cg`` (merged
    with an ``earlier`` phase's) for ``explain_meta``: window keys of the pairs
    knowledge removed untested (``"forbidden"``) or kept untested
    (``"required"``)."""
    rec = cg.__dict__.pop("knowledge_decisions", None) or {}
    earlier = earlier or {}
    return {
        k: frozenset(rec.get(k, ())) | frozenset(earlier.get(k, ()))
        for k in ("required", "forbidden")
    }


def _phase3_backend(indep_test):
    """The orientation score follows a backend the CI test was given explicitly
    (so a ``backend="numpy"`` test runs CDNOTS without torch); otherwise
    (no backend, or ``"auto"``) ``None``: torch on CUDA when available, else
    NumPy. A default ParCorr on a GPU machine is NumPy, but the score still
    gets CUDA."""
    test = indep_test
    # StratifiedCIT (also behind AbstainingCIT, which delegates attributes):
    # the innermost test decides; the wrapper's backend_name only mirrors it.
    while getattr(test, "inner_cit", None) is not None:
        test = test.inner_cit
    if getattr(test, "_backend_auto", False):
        return None
    return getattr(test, "backend_name", None)


def _orient(graph, x, y):
    """Write x -> y into a causal-learn endpoint matrix."""
    graph[x, y] = -1
    graph[y, x] = 1


def _can_orient(cg, x, y, background_knowledge, forbidden_ancestor_pairs):
    """Whether phase three may orient the undirected edge x - y as x -> y.

    Not if y already reaches x (a directed cycle), background knowledge
    forbids x -> y or requires y -> x, or a forbidden ancestor pair (a, d)
    would get a directed path a ->...-> x -> y ->...-> d.
    """
    if not cg.is_undirected(x, y):
        return False  # already oriented (or bidirected): leave it alone
    graph = cg.G.graph
    if reaches(graph, y, x):
        return False
    if background_knowledge is not None:
        nodes = cg.G.nodes
        if background_knowledge.is_forbidden(
            nodes[x], nodes[y]
        ) or background_knowledge.is_required(nodes[y], nodes[x]):
            return False
    return not completes_forbidden_path(graph, x, y, forbidden_ancestor_pairs)


@_clears_c_terms
def phase_three(
    g,
    data,
    c_indx=None,
    num_lags=0,
    width="empirical",
    include_C=True,
    num_c_cols=1,
    orient_margin=0.0,
    background_knowledge=None,
    forbidden_ancestor_pairs=None,
    backend=None,
):
    """Estimate the adjacency matrix of phase 3, contemporaneous dependency.

    Parameters
    ----------
    g : CausalGraph
        Graph obtained from phase 2.
    data : array-like
        Time series dataset (with C).
    c_indx : array-like, optional
        Time index for nonstationarity. If None, extracted from data.
    num_lags : int
        Number of max lags.
    width : str
        Kernel width.
    include_C : bool
        Whether time index variable C is included.
    num_c_cols : int
        Number of C columns (nonstationarity indicators). Default 1.
    orient_margin : float
        Confidence gate on the sink search, in [0, 1). The loop below picks
        the next sink as ``argmin`` over candidate scores and commits *all*
        of that node's undirected neighbours to point into it. With the
        default ``0.0`` it always commits, however close the scores are, so
        no contemporaneous edge is ever left unresolved. When positive, the
        search stops as soon as the best score is not separated from the
        runner-up by at least this *relative* margin, leaving the remaining
        contemporaneous edges undirected -- the analogue of PCMCI+ abstaining
        on an ambiguous link. Callers that convert with
        ``undirected="drop"`` then drop them.
    background_knowledge, forbidden_ancestor_pairs : optional
        The constraints the earlier Meek call used. Phase three never orients
        an edge against them, nor one that would close a directed cycle, and
        passes them to its final Meek call.
    backend : str, optional
        Array backend of the kernel orientation score (:func:`infer_nonsta_dir`):
        ``"torch"``, ``"numpy"`` or ``None`` (torch on CUDA when available, else
        NumPy).

    Returns
    -------
    CausalGraph
        Adjacency matrix after phase 3.
    """

    def _meek(cg):
        return meek(
            cg=cg,
            background_knowledge=background_knowledge,
            num_lags=num_lags,
            forbidden_ancestor_pairs=forbidden_ancestor_pairs,
        )

    if not include_C:
        # No C variable — skip nonstationarity-based orientation, just apply Meek
        g0 = copy_graph(g)
        g0.c_node_info = {"ran": False}
        return _meek(g0)

    no_of_var = g.G.num_vars
    assert no_of_var % (num_lags + 1) == 0
    no_of_inst_var = no_of_var // (num_lags + 1)

    # c_start: first C column index within a lag slice (lag-0)
    c_start = no_of_inst_var - num_c_cols

    if c_indx is None:
        c_indx = pd.DataFrame(data[:, c_start:no_of_inst_var])

    n = no_of_inst_var  # noqa: F841
    # Find non-C nodes that have an undirected edge with ANY C column at lag 0
    Vns_set = set()
    for c_idx in range(c_start, no_of_inst_var):
        new = np.where(
            (g.G.graph[c_idx, :c_start] == -1) & (g.G.graph[:c_start, c_idx] == 1)
        )[0].tolist()
        Vns_set.update(new)
    Vns = list(Vns_set)

    Vns_un = []  # nodes with nonstationary causal modules and undirected edges

    for i in range(len(Vns)):
        if (
            len(
                np.where(
                    (g.G.graph[Vns[i], :c_start] == -1)
                    & (g.G.graph[:c_start, Vns[i]] == -1)
                )[0].tolist()
            )
            != 0
        ):  # nonstationary undirected nodes
            Vns_un.append(Vns[i])
    Vns = Vns_un
    gns = copy_graph(g)
    # What the step decided, read by explain_edge.
    c_orient = own_record(gns, "c_node_orient")
    c_info = gns.c_node_info = {"ran": True, "candidates": list(Vns), "stopped": None}
    conflicts = getattr(g, "conflict_edges", set())
    forb_pairs = forbidden_ancestor_pairs or ()

    def _orient_copies(c, sink):
        # direction stability over diagonal; _can_orient also requires the
        # shifted edge to exist
        for ll in range(1, num_lags + 1):
            cx, cy = c + ll * no_of_inst_var, sink + ll * no_of_inst_var
            if _can_orient(gns, cx, cy, background_knowledge, forb_pairs):
                _orient(gns.G.graph, cx, cy)

    data = pd.DataFrame(data)
    # A continuous context is NaN on blocks that carry no context frame. The
    # CI tests drop those rows; the kernel score cannot (one NaN row makes
    # every score NaN), so score on the rows where every column is finite.
    if len(c_indx) == len(data):
        finite = np.isfinite(data.to_numpy(dtype=float)).all(axis=1) & np.isfinite(
            c_indx.to_numpy(dtype=float)
        ).all(axis=1)
        if not finite.all():
            data = data.loc[finite].reset_index(drop=True)
            c_indx = c_indx.loc[finite].reset_index(drop=True)
    while len(Vns) > 1:
        score = []
        hypo_eff = []
        hypo_cau = []

        for i in range(len(Vns)):
            hypo_eff.append(Vns[i])

            idx1 = np.where(
                (gns.G.graph[Vns[i], :c_start] == -1)
                & (gns.G.graph[:c_start, Vns[i]] == -1)
            )[
                0
            ].tolist()  # undirected (lag-0 only, non-C)
            idx2 = np.where(
                (gns.G.graph[:c_start, Vns[i]] == -1)
                & (gns.G.graph[Vns[i], :c_start] == 1)
            )[
                0
            ].tolist()  # directed (lag-0 only, non-C)
            hypo_cau.append(sorted(idx1 + idx2))

            sc = infer_nonsta_dir(
                data.iloc[:, hypo_cau[i]],
                data.iloc[:, hypo_eff[i]],
                c_indx,
                width,
                backend=backend,
            )
            score.append(sc)

        _s = np.asarray(score, dtype=float)
        if not np.isfinite(_s).all():
            # A non-finite score (e.g. from missing values) gives no ordering:
            # argmin would return the first NaN, a guessed sink. Abstain.
            c_info.update(stopped="nonfinite", left=list(Vns))
            break
        idd = int(np.argmin(_s))
        _rest = np.sort(_s)
        _runner = float(_rest[1]) if _rest.size > 1 else None

        if orient_margin > 0.0:
            if _s.size > 1:
                _finite = np.sort(_s[np.isfinite(_s)])
                if _finite.size < 2:
                    c_info.update(stopped="nonfinite", left=list(Vns))
                    break
                best, runner_up = _finite[0], _finite[1]
                scale = max(abs(best), abs(runner_up), 1e-300)
                if (runner_up - best) / scale < orient_margin:
                    # The next sink is not identifiable at the requested
                    # confidence. Stop rather than commit: continuing would
                    # compound this guess into every later orientation.
                    c_info.update(
                        stopped="margin",
                        left=list(Vns),
                        best=float(best),
                        runner_up=float(runner_up),
                        orient_margin=float(orient_margin),
                    )
                    break

        sink = Vns[idd]
        # Edges Meek found conflicting (R1 implied both directions) stay
        # undirected; they still count as candidate causes in the score.
        # Causes are taken in index order. Without forbidden ancestor pairs
        # the result does not depend on it (each edge points into the sink,
        # so no orientation can enable or block another); with them, as in
        # Meek, the first admissible orientations win.
        causes = [c for c in hypo_cau[idd] if (c, sink) not in conflicts]
        for c in causes:
            if not gns.is_fully_directed(c, sink):
                if not _can_orient(gns, c, sink, background_knowledge, forb_pairs):
                    continue
                _orient(gns.G.graph, c, sink)
                c_orient[(c, sink)] = {
                    "score": float(_s[idd]),
                    "runner_up": _runner,
                    "n_candidates": len(Vns),
                }
            _orient_copies(c, sink)

        Vns = [i for i in Vns if i != sink]
    # The candidates never chosen as a sink (the last one, when the loop ran out).
    c_info.setdefault("left", list(Vns))

    # The loop stops before the last candidate (or early, at the margin), so
    # those never get their lag copies above. Copy the directions they
    # already have; nothing new is oriented here.
    for v in Vns:
        for c in range(c_start):
            if gns.is_fully_directed(c, v):
                _orient_copies(c, v)

    return _meek(gns)


def build_pvalue_matrix(pvals, num_vars, max_lag, aggregation="max", num_observed=None):
    """Build a ``(num_vars, num_vars, max_lag+1)`` p-value matrix from skeleton pvals.

    Parameters
    ----------
    pvals : list of tuples
        ``(effect_node, cause_node, condition_set, pval)`` as returned by
        ``cdnots_discovery(..., return_pvals=True)``.
        Node indices follow the CDNOTS expanded layout:
        ``node = var + lag * num_vars``.
    num_vars : int
        Number of original (lag-0) variables, including any C-node columns.
    max_lag : int
        Maximum lag.
    aggregation : {"max", "min"}, optional
        How to combine the p-values of the several conditioning sets tested
        for the same link.

        - ``"max"`` (default): the largest raw p-value, the weakest observed
          evidence against conditional independence. When the tests share
          one cutoff (plain CDNOTS), it is also the test closest to removing
          the link: the skeleton search keeps a link only if every test it
          got rejects independence, so for a link that passed every test
          this value is at most ``alpha``, and how close it is to ``alpha``
          shows how narrowly it survived. For a link the skeleton removed it
          is at least the p-value of the set that separated it. With
          different cutoffs per phase (CDNOTS+ with ``alpha_mci != alpha``)
          it is still a raw-evidence score but not a margin to either cutoff.
        - The graph is not ``pvalue_matrix <= alpha``. A CDNOTS+ link that
          passed every phase-1 and MCI test is at most
          ``max(alpha, alpha_mci)``. Exceptions: the copy a
          ``require_edge(..., quantifier="any")`` group keeps may have failed
          a skeleton or MCI test, so its value has no such bound; required
          links are never tested (``NaN``); and some links below the cutoff
          are removed after the skeleton, by ``lag_verify``, orientation or
          ancestral cleanup (CDNOTS and CDNOTS+), or by CDNOTS+'s MCI phase
          when ``alpha_mci < alpha``.
        - ``"min"``: the smallest p-value, often from a marginal or small
          conditioning set: the strongest observed evidence against
          conditional independence among the sets tested. It helps explain a
          removed link (a dependence that a conditioning set later explained
          away), but it is close to zero for almost every kept link.

        Either value is the maximum or minimum over the sets *actually
        tested*, which the search chooses from the data, so it is evidence,
        not a calibrated p-value for the link.
    num_observed : int or None, optional
        Number of observed variables, which come first; the remaining
        ``num_vars - num_observed`` columns are C nodes. A lag-0 adjacency
        between two observed variables is tested in either direction, so
        its records are aggregated over both and the result is written to
        both ``M[i, j, 0]`` and ``M[j, i, 0]`` (also when only one direction
        was tested). Lag-0 cells involving a C node are not mirrored.
        ``None`` (default) treats every variable as observed.

    Returns
    -------
    M : numpy.ndarray
        P-value matrix of shape ``(num_vars, num_vars, max_lag + 1)``.  ``M[i, j, tau]`` is the aggregated p-value for
        the test of edge *i(t-tau) → j(t)* (same convention as the
        causal graph arrays); lag-0 cells between observed variables are
        symmetric.  Untested entries are ``NaN``.
    """
    if aggregation not in ("max", "min"):
        raise ValueError(f"aggregation must be 'max' or 'min', got {aggregation!r}")
    n_obs = num_vars if num_observed is None else int(num_observed)
    if not 0 <= n_obs <= num_vars:
        raise ValueError(
            f"num_observed must be between 0 and num_vars={num_vars}, "
            f"got {num_observed!r}"
        )
    M = np.full((num_vars, num_vars, max_lag + 1), np.nan, dtype=float)
    agg_fn = np.fmax if aggregation == "max" else np.fmin

    # De-duplicate while preserving order
    pvals = list(dict.fromkeys(pvals))

    for eff_node, cause_node, _cond_set, p in pvals:
        p = float(p)
        e_var = int(eff_node) % num_vars
        e_lag = int(eff_node) // num_vars
        c_var = int(cause_node) % num_vars
        c_lag = int(cause_node) // num_vars

        # Only keep effects at lag 0 (current time)
        if e_lag != 0:
            continue
        if not (0 <= c_lag <= max_lag):
            continue

        # Store as M[cause_var, effect_var, lag] to match graph convention:
        # M[i, j, tau] = p-value for edge i(t-tau) → j(t)
        if np.isnan(M[c_var, e_var, c_lag]):
            M[c_var, e_var, c_lag] = p
        else:
            M[c_var, e_var, c_lag] = agg_fn(M[c_var, e_var, c_lag], p)

    # A lag-0 adjacency is one link whichever direction a test was recorded
    # in: combine both directions (fmax/fmin ignore a NaN side).
    obs = M[:n_obs, :n_obs, 0]
    M[:n_obs, :n_obs, 0] = agg_fn(obs, obs.T)

    return M


def _detect_discrete_cols(df, T):
    """Heuristically identify discrete columns in df before lag-embedding.

    A column is considered discrete if:
      1. All non-NaN values equal their integer-rounded value (integer-valued), AND
      2. Number of unique values < min(20, sqrt(T))  (low cardinality)

    Returns list of column names that appear discrete.
    """
    threshold = min(20, int(T**0.5))
    discrete = []
    for col in df.columns:
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        try:
            integer_valued = np.allclose(vals, vals.round(0), atol=1e-9)
        except TypeError:  # text (or other non-numeric) values
            raise TypeError(
                f"column {col!r} has dtype {df[col].dtype}, not a numeric "
                "dtype; causal discovery needs numeric columns: convert numbers "
                "stored as objects with .astype(float), encode text (e.g. "
                "pd.factorize or one-hot dummies), or drop the column"
            ) from None
        if not integer_valued:
            continue
        if vals.nunique() <= threshold:
            discrete.append(col)
    return discrete


def _set_discrete_indices(indep_test, embedded_disc):
    """Point an index-based discrete-aware CI test at embedded columns."""
    indep_test.discrete_cols = embedded_disc
    if hasattr(indep_test, "_disc_set"):
        indep_test._disc_set = set(embedded_disc)
    if hasattr(indep_test, "_disc_global"):
        indep_test._disc_global = set(embedded_disc)


def _c_nodes(cg, num_lags, include_C, num_c_cols):
    """Lag-0 indices of the C columns (the last ``num_c_cols`` of a slice)."""
    if not include_C:
        return ()
    n_inst = cg.G.num_vars // (num_lags + 1)
    return tuple(range(n_inst - num_c_cols, n_inst))


def _deep_lags(lags):
    """Slice lags of the deep array that MCI and the collider step read.

    A lagged node is conditioned on its parents shifted by its lag, so the CI
    test needs every sum of two window lags. The window's own lags come
    first, so the deep array's first columns are exactly the window ``data``
    (and, its deepest lag being ``2 * max(lags)``, the same rows dropped).
    Contiguous lags give ``range(2 * num_lags + 1)``.
    """
    sums = {a + b for a in lags for b in lags}
    return list(lags) + sorted(sums - set(lags))


def _deep_array(df, lags, block_id=None):
    """``(deep_lags, data_ext)``: ``df`` embedded at :func:`_deep_lags`, never
    spanning a ``block_id`` boundary."""
    ext_lags = _deep_lags(lags)
    data_ext = build_lagged_array(df, ext_lags, 2 * max(lags), block_id=block_id)
    return ext_lags, data_ext


def _majority_collider_step(
    cg,
    indep_test,
    df,
    data,
    lags,
    num_lags,
    discrete_cols,
    lagged_parents,
    data_ext=None,
    block_id=None,
    **uc_kwargs,
):
    """Run the CDNOTS+ (PCMCI+-style) majority-rule collider step.

    A lagged endpoint is conditioned on its parents shifted by its lag, so
    the CI test reads the deep embedding of ``df`` (which already holds any C
    columns) from :func:`_deep_array` for this step, as MCI does.
    ``indep_test.data`` and its discrete-column indices are restored
    afterwards, also on error.
    """
    from ..ci_tests.stratified_cit import compute_discrete_indices

    use_ext = num_lags > 0
    swap_disc = use_ext and bool(discrete_cols) and hasattr(indep_test, "discrete_cols")
    old_disc = list(indep_test.discrete_cols) if swap_disc else None
    has_lags = hasattr(indep_test, "set_lag_structure")
    ext_lags = _deep_lags(lags) if use_ext else lags
    try:
        if use_ext:
            if data_ext is None:
                _, data_ext = _deep_array(df, lags, block_id=block_id)
            indep_test.data = data_ext
            if has_lags:
                # e.g. residual-score tests size their CV embargo from it.
                indep_test.set_lag_structure(n_vars=df.shape[1], lags=ext_lags)
            if swap_disc:
                # df already includes the C columns, hence include_C=False.
                _set_discrete_indices(
                    indep_test,
                    compute_discrete_indices(
                        discrete_cols, df, ext_lags, include_C=False
                    ),
                )
        return uc_sepset(
            cg,
            num_lags=num_lags,
            contemp_collider_rule="majority",
            ci_test=indep_test,
            lagged_parents=lagged_parents,
            no_of_var_ext=data_ext.shape[1] if use_ext else data.shape[1],
            majority_mode="mci",
            **uc_kwargs,
        )
    finally:
        indep_test.data = data
        if use_ext and has_lags:
            indep_test.set_lag_structure(n_vars=df.shape[1], lags=lags)
        if swap_disc:
            _set_discrete_indices(indep_test, old_disc)


#: Refinement / re-orientation passes before giving up on a fixed point.
_REFINE_PASSES = 5


def _lag_refine_step(
    cg,
    indep_test,
    df,
    data,
    lags,
    num_lags,
    discrete_cols,
    include_C,
    num_c_cols,
    background_knowledge,
    forbidden_ancestor_pairs,
    knowledge,
    var_names,
    addback_alpha,
    veto_alpha,
    skip=(),
    tested=None,
    block_id=None,
    abstaining=False,
    abstainer=None,
):
    """Run :func:`~.lag_refine.refine_lagged` on the deep embedding of ``df``.

    ``cg`` (an oriented graph) is modified in place and the changes returned.
    Swaps ``indep_test.data`` (and discrete indices) like
    :func:`_majority_collider_step` and restores them afterwards, also on
    error. With ``abstaining`` (data with gaps, or ``impute="mi"``) rows are
    not pre-counted on the observed array: the test's own sample rule decides,
    a query with too few rows is retested on a reduced set
    (:class:`~causalts.ci_tests.abstain.ReducingCIT`; only its independence
    counts, as a veto), and one it still abstains on is skipped (no change).
    ``abstainer`` (the run's
    :class:`~causalts.ci_tests.abstain.AbstainingCIT`) tags its audit log with
    the ``"addback"`` / ``"veto"`` steps.
    """
    from ..ci_tests.stratified_cit import compute_discrete_indices
    from .lag_refine import refine_lagged

    swap_disc = bool(discrete_cols) and hasattr(indep_test, "discrete_cols")
    old_disc = list(indep_test.discrete_cols) if swap_disc else None
    has_lags = hasattr(indep_test, "set_lag_structure")
    ext_lags, data_ext = _deep_array(df, lags, block_id=block_id)
    complete = ~np.isnan(np.asarray(data_ext, dtype=float))
    min_rows = getattr(indep_test, "_min_samples", 30)
    nodes = cg.G.nodes
    bk = background_knowledge
    n_inst = data.shape[1] // (num_lags + 1)

    def enough_rows(cols):
        if abstaining:
            return True
        # cols = [X, Y] + Z, so len(cols) + 1 == |Z| + 3. Count on the set the
        # test will see: a c_condition proxy adds the C columns to Z.
        if isinstance(indep_test, ContextConditionedTest):
            cols = cols[:2] + indep_test.extend(cols[0], cols[1], cols[2:])
        return int(complete[:, cols].all(axis=1).sum()) >= max(min_rows, len(cols) + 1)

    groups = []
    if knowledge is not None:
        for ancestor, desc in getattr(knowledge, "_required_ancestors", ()):
            if ancestor in var_names and desc in var_names:
                d = var_names.index(desc)
                a = var_names.index(ancestor)
                group = [(a + s * n_inst, d) for s in range(num_lags + 1)]
                groups.append([(x, y) for x, y in group if x != y])
    try:
        indep_test.data = data_ext
        if has_lags:
            indep_test.set_lag_structure(n_vars=df.shape[1], lags=ext_lags)
        if swap_disc:
            # df already includes the C columns, hence include_C=False.
            _set_discrete_indices(
                indep_test,
                compute_discrete_indices(discrete_cols, df, ext_lags, include_C=False),
            )
        return refine_lagged(
            cg,
            indep_test,
            num_lags,
            c_start=n_inst - num_c_cols if include_C else n_inst,
            alpha_add=addback_alpha,
            alpha_veto=veto_alpha,
            is_forbidden=lambda x, y: bk is not None
            and bk.is_forbidden(nodes[x], nodes[y]),
            is_required=lambda x, y: bk is not None
            and bk.is_required(nodes[x], nodes[y]),
            forbidden_ancestor_pairs=forbidden_ancestor_pairs or (),
            required_ancestor_groups=groups,
            enough_rows=enough_rows,
            skip=skip,
            tested=tested,
            outcome=lambda: last_outcome(indep_test),
            set_step=(
                (lambda step, a: None)
                if abstainer is None
                else (lambda step, a: abstainer.set_context(step, a))
            ),
        )
    finally:
        indep_test.data = data
        if has_lags:
            indep_test.set_lag_structure(n_vars=df.shape[1], lags=lags)
        if swap_disc:
            _set_discrete_indices(indep_test, old_disc)


def _is_discrete_aware(indep_test):
    """Return True if the CI test natively handles discrete columns.

    A test class can declare that with ``handles_discrete = True``.
    """
    from ..ci_tests.cmiknn_mixed import CMIknnMixed
    from ..ci_tests.stratified_cit import StratifiedCIT

    return isinstance(indep_test, (StratifiedCIT, CMIknnMixed)) or bool(
        getattr(indep_test, "handles_discrete", False)
    )


#: ``impute_kwargs`` accepted by ``impute="mi"`` and their defaults.
_MI_DEFAULTS = {
    "m": 10,
    "seed": 0,
    "n_lags": None,
    "n_sweeps": 50,
    "ridge": 1.0,
    "allow_short_imputation_lag": False,
    "pooling": "auto",
}


def _mi_imputer_kwargs(mi_kw):
    """The :func:`~causalts.imputation.mi_impute` subset of ``mi_kw``."""
    return {k: v for k, v in mi_kw.items() if k != "pooling"}


def _mi_check(test, impute_kwargs):
    """Raise before imputing if ``test`` cannot be pooled with the chosen rule."""
    from ..ci_tests.mi_pooled import resolve_mi_pool

    return resolve_mi_pool(test, (impute_kwargs or {}).get("pooling", "auto"))


def _mi_settings(impute_kwargs, max_lag):
    """Resolved ``mi_impute`` keyword arguments from ``impute_kwargs``.

    ``n_lags`` (the VAR order of the imputation model) defaults to the
    algorithm's maximum tested lag exactly, so ``max_lag=0`` gives a VAR(0)
    (no serial dependence in the imputation model); pass ``n_lags`` to use
    more. ``n_lags`` below the maximum tested lag imputes every direct effect
    at the deeper lags as absent, which biases those tests towards the null,
    so it raises unless ``allow_short_imputation_lag=True`` (then it warns).
    ``pooling`` (see :func:`~causalts.ci_tests.mi_pooled.resolve_mi_pool`)
    goes to the wrapper; discovery imputes with the BVAR model only.
    The returned dict has no ``allow_short_imputation_lag`` key.
    """
    unknown = set(impute_kwargs or {}) - set(_MI_DEFAULTS)
    if unknown:
        hint = ""
        if "max_iter" in unknown:
            hint = " ('max_iter' is now 'n_sweeps')"
        if "model" in unknown or "order" in unknown:
            hint = (
                " (discovery imputes with the BVAR model only; the experimental "
                "spline imputer is the standalone function "
                "causalts.imputation.mi_impute(model='spline'))"
            )
        raise ValueError(
            f"impute='mi' takes impute_kwargs {sorted(_MI_DEFAULTS)}, got unknown "
            f"{sorted(unknown)}{hint}"
        )
    kw = {**_MI_DEFAULTS, **(impute_kwargs or {})}
    max_lag = int(max_lag)
    if kw["n_lags"] is None:
        kw["n_lags"] = max_lag

    def _is_int(v):
        return isinstance(v, (int, np.integer)) and not isinstance(v, bool)

    for key, low in (("m", 2), ("n_lags", 0), ("n_sweeps", 1), ("seed", None)):
        if not _is_int(kw[key]) or (low is not None and kw[key] < low):
            bound = "" if low is None else f" >= {low}"
            raise ValueError(
                f"impute='mi': impute_kwargs[{key!r}] must be an integer{bound}, "
                f"got {kw[key]!r}"
            )
        kw[key] = int(kw[key])
    from ..ci_tests.mi_pooled import POOLING_RULES

    if kw["pooling"] not in POOLING_RULES:
        raise ValueError(
            f"impute='mi': impute_kwargs['pooling'] must be one of "
            f"{POOLING_RULES}, got {kw['pooling']!r}"
        )
    r = kw["ridge"]
    if (
        isinstance(r, bool)
        or not isinstance(r, (int, float, np.integer, np.floating))
        or not np.isfinite(r)
        or r <= 0
    ):
        raise ValueError(
            f"impute='mi': impute_kwargs['ridge'] must be a finite number > 0, "
            f"got {r!r}"
        )
    kw["ridge"] = float(r)
    allow = kw.pop("allow_short_imputation_lag")
    if not isinstance(allow, (bool, np.bool_)):
        raise ValueError(
            "impute='mi': impute_kwargs['allow_short_imputation_lag'] must be a "
            f"bool, got {allow!r}"
        )
    if kw["n_lags"] < max_lag:
        msg = (
            f"impute='mi': n_lags={kw['n_lags']} is below the maximum tested lag "
            f"{max_lag}. The imputation model then has no direct effect deeper "
            "than n_lags, so the tests at those lags are biased towards "
            "independence."
        )
        if not allow:
            raise ValueError(
                msg + " Use n_lags >= the maximum lag, or pass "
                "allow_short_imputation_lag=True to accept the bias."
            )
        warnings.warn(msg, UserWarning, stacklevel=3)
    return kw


def _mi_wrap(indep_test, data, frames, df, lags, n_drop, block_id, mi_kw, extra=()):
    """Wrap ``indep_test`` to pool over the imputed ``frames``.

    Each frame goes through the embedding ``data`` came from: the same C
    columns (the trailing columns of ``df``, which are never imputed) and the
    same :func:`build_lagged_array` call. ``extra`` lists further embeddings
    the engine will assign as ``indep_test.data``, as ``(observed, lags,
    n_drop)``; their copies are registered with
    :meth:`~causalts.ci_tests.mi_pooled.MIPooledCIT.add_mi_data`.
    """
    from ..ci_tests.mi_pooled import MIPooledCIT

    n_x = frames[0].shape[1]
    c_part = df.iloc[:, n_x:].reset_index(drop=True)
    full = []
    for f in frames:
        g = pd.concat([f.reset_index(drop=True), c_part], axis=1)
        g.columns = df.columns
        full.append(g)

    def copies(lg, n_rows_drop):
        return [build_lagged_array(g, lg, n_rows_drop, block_id=block_id) for g in full]

    wrapper = MIPooledCIT(
        indep_test, m=mi_kw["m"], seed=mi_kw["seed"], pooling=mi_kw["pooling"]
    )
    wrapper.set_mi_data(data, copies(lags, n_drop))
    for observed, lg, n_rows_drop in extra:
        wrapper.add_mi_data(observed, copies(lg, n_rows_drop))
    return wrapper


class _PlanStrengths:
    """``strengths(var)`` for :func:`_reduction_plan`.

    During phase 1 (:meth:`start_phase1`, then :meth:`hook` as the
    ``rank_hook`` of :func:`~.skeleton_discovery.skeleton_discovery_pervar`)
    only the current target's live strengths are known; every other variable
    reads None, so phase 1 treats targets alike whatever order it processes
    them in. After :meth:`finish`, phase 1's final strengths.
    """

    def __init__(self):
        self.current = None  # (var, val_min, unknown) during phase 1
        self.final = {}

    def start_phase1(self):
        self.current = (None, {}, set())

    def hook(self, j, val_min, unknown):
        self.current = (j, val_min, unknown)

    def finish(self, parent_strength):
        self.current = None
        self.final = dict(parent_strength or {})

    def __call__(self, var):
        if self.current is None:
            return self.final.get(var)
        j, vm, unknown = self.current
        if var != j:
            return None
        return {p: 0.0 if (p in unknown and v == np.inf) else v for p, v in vm.items()}


#: Reduced-conditioning rule of CDNOTS+ with gaps (see :func:`_reduction_plan`):
#: ``"tiered"`` (the default: the cause's shifted parents, then nodes neither
#: endpoint ranks, then the effect's parents, weakest first within a tier, one
#: at a time), ``"min_strength"`` (fewest removals, least strength discarded)
#: or None (no reduction: abstain). Internal; the alternatives are for
#: ablations. The default is the release gate's choice: on 48 cells (10-60%
#: missing) "tiered" had significantly higher F1 than "min_strength" in 14
#: and lower in none, and lower SHD in 8 (higher in 2).
_REDUCE_RULE = "tiered"


def _reduction_plan(
    rule,
    n_inst,
    c_start,
    strengths,
    all_rows=False,
    min_samples=lambda: 30,
):
    """``plan(X, Y, Z, data)`` for :class:`~causalts.ci_tests.abstain.ReducingCIT`.

    Roles of a CDNOTS+ query's conditioning nodes: the effect is the endpoint
    at the smaller lag (``Y`` on a tie). Nodes at the effect's lag (the
    contemporaneous set MCI and the collider votes test) and C columns are
    never dropped; dropping C reopens trend confounding; nor are the nodes in
    ``protect`` (e.g. lag verification's other lags). Every other node is
    droppable, with a strength: its strength as a parent of the effect
    (``Y``-side) or, shifted back, of the cause (``X``-side; the larger if
    both), or 0 if neither holds it. ``strengths(var)`` returns the strength
    map ``{window node: s}`` of a variable's parents: during phase 1 the
    engine's current one (the order phase 1 itself picks conditioning sets
    by), afterwards phase 1's final strengths.

    ``"min_strength"``: among the conditioning sets with the fewest removals
    that pass the shared sample rule, the one that discards the least total
    strength; ties keep the effect's parents, then the set with more rows.
    Rows are predicted from the missing-value pattern of ``data`` (or, with
    ``all_rows`` for imputed copies, every row counts); the CI test has the
    last word: if it rejects the best sets (at most four of the minimum
    size), the best one loses its weakest remaining node, one at a time. See
    :func:`~causalts.ci_tests.abstain.min_removal_plan` for the search.

    ``"tiered"``: the cause's shifted parents first, then nodes neither
    holds, then the effect's parents, weakest first within a tier, one at a
    time. A node's strength is its strongest phase-1 link to either endpoint,
    so an effect-parent that is also a strong parent of the cause is kept
    longer (the rule the release gate validated).
    """
    from ..ci_tests.abstain import min_removal_plan

    def lag_of(node):
        return int(node) // n_inst

    def strength_of(node, end):
        diff = lag_of(node) - lag_of(end)
        if diff <= 0:
            return None
        win = int(node) % n_inst + diff * n_inst
        return (strengths(int(end) % n_inst) or {}).get(win)

    def roles(X, Y, Z, protect=frozenset()):
        eff, cause = (X, Y) if lag_of(X) < lag_of(Y) else (Y, X)
        eff_lag = lag_of(eff)
        prot, drop = [], []
        for pos, z in enumerate(Z):
            z = int(z)
            if z % n_inst >= c_start or lag_of(z) == eff_lag or z in protect:
                prot.append(z)
                continue
            sy = strength_of(z, eff)
            sx = strength_of(z, cause)
            side = "y" if sy is not None else ("x" if sx is not None else "other")
            vals = [float(v) for v in (sy, sx) if v is not None]
            drop.append((z, max(vals) if vals else 0.0, side, pos))
        return prot, drop

    def info(dropped):
        sides = {"x": 0, "y": 0, "other": 0}
        for _z, _s, side, _p in dropped:
            sides[side] += 1
        return {"sides": sides}

    def tiered(X, Y, Z, prot, drop):
        tier = {"x": 0, "other": 1, "y": 2}
        order = sorted(
            drop,
            key=lambda d: (tier[d[2]], d[1] if d[2] != "other" else -d[3]),
        )
        cur = [int(z) for z in Z]
        gone = []
        for d in order:
            cur.remove(d[0])
            gone.append(d)
            yield tuple(cur), info(gone)

    def min_strength(X, Y, Z, prot, drop, data):
        if data is None:
            yield from tiered(X, Y, Z, prot, drop)
            return
        arr = np.asarray(data)
        n_min = int(min_samples())
        n_prot = len(prot)

        def need(n_kept):
            # rows sample_adequate asks for with n_prot + n_kept conditions
            return max(n_min, n_prot + n_kept + 4)

        cols = [int(X), int(Y)] + prot
        dcols = [d[0] for d in drop]
        if len(dcols) > 62:  # beyond the bit patterns' width
            yield from tiered(X, Y, Z, prot, drop)
            return
        if all_rows:
            patterns = np.zeros(1, dtype=np.uint64)
            counts = np.array([arr.shape[0]])
        else:
            ok = np.isfinite(arr[:, cols]).all(axis=1)
            miss = ~np.isfinite(arr[ok][:, dcols])
            w = np.left_shift(np.uint64(1), np.arange(len(dcols), dtype=np.uint64))
            bits = (miss.astype(np.uint64) * w).sum(axis=1, dtype=np.uint64)
            patterns, counts = np.unique(bits, return_counts=True)
        cands = min_removal_plan(
            dcols,
            [d[1] for d in drop],
            [d[2] == "y" for d in drop],
            patterns,
            counts,
            need,
        )
        for dropped, _rows in cands[:4]:
            gone = {dcols[i] for i in dropped}
            yield (
                tuple(int(z) for z in Z if int(z) not in gone),
                info([drop[i] for i in dropped]),
            )
        # A test can be stricter than the shared sample rule (e.g. RAFT's
        # feature check): then keep dropping from the best set, weakest
        # first (parents of the effect last on ties).
        if cands:
            best = list(cands[0][0])
            rest = sorted(
                (i for i in range(len(dcols)) if i not in best),
                key=lambda i: (drop[i][1], drop[i][2] == "y", i),
            )
            for i in rest:
                best.append(i)
                gone = {dcols[k] for k in best}
                yield (
                    tuple(int(z) for z in Z if int(z) not in gone),
                    info([drop[k] for k in best]),
                )

    def plan(X, Y, Z, data=None, protect=frozenset()):
        if not isinstance(X, (int, np.integer)) or not isinstance(Y, (int, np.integer)):
            return iter(())
        prot, drop = roles(X, Y, Z, protect)
        if not drop:
            return iter(())
        if rule == "tiered":
            return tiered(X, Y, Z, prot, drop)
        return min_strength(X, Y, Z, prot, drop, data)

    return plan


def _stationarity_summary(frames):
    """Aggregate ``attrs["mi_stationarity"]`` over the imputed copies
    (frames, or their ``attrs`` dicts)."""
    tot = {"rejected_draws": 0, "kept_previous": 0, "sweeps": 0}
    for f in frames or []:
        st = (f.attrs if hasattr(f, "attrs") else f).get("mi_stationarity") or {}
        for k in tot:
            tot[k] += int(st.get(k, 0))
    return tot


def _impute_info(impute, mi_kw, frames, pooling, untested_counts, abstainer=None):
    """The resolved missing-data configuration and its diagnostics.

    ``untested_counts`` is ``{reason: n}`` when the engine abstained on
    untestable queries (data with gaps), else ``None``. With a CDNOTS+
    ``abstainer`` it also records the reduced answers and the per-phase
    outcome counts. Returns ``None`` when there is nothing to record
    (complete data, no imputation).
    """
    if impute is None and untested_counts is None:
        return None
    info = {"impute": impute}
    if impute == "mi" and mi_kw is not None:
        info["mi"] = {**mi_kw, "pooling": pooling}
        info["stationarity"] = _stationarity_summary(frames)
    if untested_counts is not None:
        info["untested_queries"] = int(sum(untested_counts.values()))
        info["untested_by_reason"] = dict(untested_counts)
    if abstainer is not None:
        reduced = abstainer.reduced_info
        by_n, sides, sizes = {}, {"x": 0, "y": 0, "other": 0}, {}
        for (_x, _y, z, zu), plan_info in reduced.items():
            k = len(z) - len(zu)
            by_n[k] = by_n.get(k, 0) + 1
            sizes[len(zu)] = sizes.get(len(zu), 0) + 1
            for side, n in ((plan_info or {}).get("sides") or {}).items():
                sides[side] += n
        info["reduced_queries"] = len(reduced)
        info["reduced_by_n_dropped"] = {int(k): v for k, v in sorted(by_n.items())}
        info["reduced_tested_size"] = {int(k): v for k, v in sorted(sizes.items())}
        info["reduced_dropped_by_side"] = sides
        info["ci_outcomes"] = abstainer.outcome_counts()
    return info


def _attach_impute_info(result, indep_test, impute, mi_kw, frames, plus=False):
    """Set ``result.impute_info`` and ``result.untested_queries`` (and, for
    CDNOTS+ with gaps -- ``plus`` -- ``result.reduced_queries`` and
    ``result.ci_audit``)."""
    from ..ci_tests.abstain import AbstainingCIT

    abstainer = indep_test if isinstance(indep_test, AbstainingCIT) else None
    pooling = None
    if frames is not None:
        inner = abstainer.inner if abstainer is not None else indep_test
        pooling = inner.pooling_name
    counts = None if abstainer is None else abstainer.untested_counts
    plus = abstainer if (plus and abstainer is not None) else None
    result.impute_info = _impute_info(impute, mi_kw, frames, pooling, counts, plus)
    result.untested_queries = [] if abstainer is None else abstainer.untested
    if plus is not None:
        result.reduced_queries = plus.reduced
        result.ci_audit = plus.events
        if result.impute_info is not None:
            cg = getattr(result, "cg_sepset", None)
            result.impute_info["collider_undecided_unknown"] = len(
                getattr(cg, "undecided_by_unknown", ()) or ()
            )


def _resolve_discrete(df, indep_test, discrete_cols):
    """``(discrete_cols, indep_test)`` for the CDNOTS entry points.

    ``discrete_cols=None`` auto-detects (with a warning if the test then needs
    wrapping), ``[]`` opts out, a list names the columns. A test that cannot
    handle discrete columns is wrapped in ``StratifiedCIT``.
    """
    if discrete_cols is None:
        discrete_cols = _detect_discrete_cols(df, df.shape[0])
        if discrete_cols and not _is_discrete_aware(indep_test):
            warnings.warn(
                f"Detected discrete columns: {discrete_cols}. "
                f"Your CI test ({type(indep_test).__name__}) does not natively handle "
                "discrete data — wrapping it in StratifiedCIT for correct conditioning. "
                "Pass discrete_cols=[] to disable auto-wrapping.",
                UserWarning,
                stacklevel=3,
            )

    if discrete_cols and not _is_discrete_aware(indep_test):
        from ..ci_tests.stratified_cit import StratifiedCIT

        indep_test = StratifiedCIT(
            data=np.zeros((2, 2)),
            discrete_cols=[],
            inner_cit=indep_test,
        )
    return discrete_cols, indep_test


def _resolve_knowledge(
    knowledge,
    background_knowledge,
    var_names,
    num_lags,
    include_C,
    num_c_cols,
    algorithm="CDNOTS",
):
    """CausalKnowledge -> (BackgroundKnowledge, forbidden-ancestor pairs,
    "require any" groups, :class:`~.ancestral.ConstraintPlan`).

    Edge constraints in ``knowledge`` together with an explicit
    ``background_knowledge`` raise; the pairs are None when there are no forbidden ancestors.
    The groups are an :class:`~.lag_groups.AnyLagGroups`, or None; the plan
    is None without knowledge.
    """
    forb_ancestor_pairs = None
    any_groups = None
    plan = None
    if knowledge is not None:
        from ..knowledge_support import check_supported

        check_supported(knowledge, algorithm)
        from .ancestral import KIND_ANCESTOR

        # any edge kind, from the same source records as check_supported
        if background_knowledge is not None and knowledge.kinds() - {KIND_ANCESTOR}:
            raise ValueError(
                "knowledge has edge constraints and background_knowledge is also "
                "given; pass the edge constraints through one of them only "
                "(ancestor-only knowledge can be combined with background_knowledge)."
            )
        lags = list(range(num_lags + 1))
        # Every edge constraint (legacy ones included) is validated and
        # compiled once: unknown or duplicate names, a required edge out of
        # the window or backwards in time, required-and-forbidden, lag-0
        # cycles.
        plan = knowledge.compile(var_names, lags, legacy_edges=True)
        if background_knowledge is None:
            background_knowledge = plan_background_knowledge(
                plan, num_lags, include_C, num_c_cols
            )
        if plan.any_groups:
            from .lag_groups import AnyLagGroups

            groups = dict(plan.any_groups)
            n_per_lag = len(var_names) + count_c_cols(include_C, num_c_cols)
            required0 = sorted({(c, e) for c, e, lg in plan.required if lg == 0})
            any_groups = AnyLagGroups(
                groups, n_per_lag, var_names, lags, required0=required0
            )
        if knowledge._forbidden_ancestors:
            forb_ancestor_pairs = knowledge.resolve_forbidden_ancestor_pairs(
                var_names, num_lags, include_C, num_c_cols=num_c_cols
            )
    return background_knowledge, forb_ancestor_pairs, any_groups, plan


def _report_knowledge_dropped(result):
    """``result.knowledge_dropped`` from the graph's record (see
    ``skeleton_discovery._remove_knowledge_class``), named, and warned."""
    names = list(result.var_names)
    d = len(names)

    def name(i):
        return names[i] if i < d else f"C{i - d}"

    raw = getattr(result.graph, "knowledge_dropped", None) or []
    result.knowledge_dropped = [(name(x), name(y), 0, why) for x, y, why in raw]
    if result.knowledge_dropped:
        listed = "; ".join(
            f"{c} - {e} ({why})" for c, e, _, why in result.knowledge_dropped
        )
        warnings.warn(
            "the knowledge removed lag-0 adjacencies the data kept (one "
            f"direction forbidden, the other not allowed): {listed}. See "
            "result.knowledge_dropped.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )


def _check_cdnots_output(result):
    """Final invariant on the result for the knowledge plan: forbidden cells
    absent (an undirected lag-0 pair counts as present: it permits both
    directions), required cells and a lag of every any-group present and
    directed, the required lag-0 edges acyclic.

    CDNOTS+ drops undirected lag-0 pairs from ``cg_tig``; the lag-0 marks
    put them back as set both ways."""
    plan = getattr(result, "knowledge_plan", None)
    if plan is None:
        return
    from .ancestral import check_plan_output

    g = np.array(result.cg_tig, dtype=int, copy=True)
    marks = result.to_marks() if hasattr(result, "to_marks") else None
    if marks is not None and marks.shape == g.shape:
        both = (marks[:, :, 0] == "o-o") | (marks[:, :, 0] == "x-x")
        g[:, :, 0][both | both.T] = 1

    check_plan_output(
        g,
        set(plan.forbidden),
        set(plan.required),
        list(plan.any_groups),
        list(plan.var_names),
        "CDNOTS",
        cpdag_lag0=True,
        # AnyLagGroups.pin checks the kept copies; other lag-0 copies of a
        # group are oriented by the data
        group_arcs=False,
    )


def plan_background_knowledge(plan, num_lags, include_C, num_c_cols=None):
    """A :class:`~.ancestral.ConstraintPlan`'s cells as a causal-learn
    BackgroundKnowledge over the CDNOTS window ``0..num_lags``. An
    ``add_required_edge`` copy away from lag 0 stays required too, as it was
    given."""
    names = list(plan.var_names)

    def tuples(cells):
        return [(names[c], names[e], lg, 0) for c, e, lg in sorted(cells)]

    required = tuples(plan.required) + [
        (names[c], names[e], c_slot, e_slot)
        for c, e, c_slot, e_slot in plan.legacy_required_slots
        if min(c_slot, e_slot) > 0
    ]
    return make_background_knowledge(
        var_names=names,
        num_lags=num_lags,
        include_C=include_C,
        num_c_cols=num_c_cols,
        forbidden=tuples(plan.forbidden) or None,
        required=required or None,
    )


def make_background_knowledge(
    var_names,
    num_lags,
    include_C=True,
    forbidden=None,
    required=None,
    num_c_cols=None,
):
    """Build a BackgroundKnowledge object for use with ``run_cdnots``.

    Translates human-readable edge constraints (variable names + lags) into
    causal-learn's BackgroundKnowledge format, for the ``background_knowledge=``
    argument of :func:`run_cdnots` and :func:`run_cdnots_plus` (and the legacy
    ``cdnots_discovery``). For new code, prefer passing a
    :class:`~causalts.cdnots.ancestral.CausalKnowledge` as ``knowledge=``, which those
    functions compile to this format.

    Parameters
    ----------
    var_names : list of str
        Variable names matching the DataFrame columns (e.g. ``["X0", "X1", "X2"]``).
    num_lags : int
        Number of lags (must match the ``num_lags`` passed to ``run_cdnots``).
    include_C : bool
        Whether the C node is included (must match ``run_cdnots``).
    forbidden : list of tuple, optional
        Edges to forbid. Each tuple is ``(cause_name, effect_name, cause_lag, effect_lag)``
        where lags are 0-indexed (0 = contemporaneous). Example::

            [("X0", "X1", 1, 0)]  # forbid X0(t-1) -> X1(t)

        Only the named direction is forbidden. For a lagged edge that is the
        only possible direction, so the adjacency goes; for a contemporaneous
        edge (equal lags) the reverse stays allowed, and an adjacency the data
        keeps is oriented the other way. Forbid both directions to rule out a
        contemporaneous adjacency.
    required : list of tuple, optional
        Edges to require. Same format as ``forbidden``. A required
        contemporaneous edge is kept and oriented in the required direction.
    num_c_cols : int, optional
        Number of C columns (e.g. 2 for ``c_preset="linear+sin"``); defaults
        to 1 when ``include_C`` is set.

    Returns
    -------
    BackgroundKnowledge
        Object to pass as ``background_knowledge`` to :func:`run_cdnots`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from causalts import run_cdnots
    >>> from causalts.ci_tests import ParCorr
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((300, 3))
    >>> x[1:, 1] += 0.6 * x[:-1, 0]
    >>> df = pd.DataFrame(x, columns=["Temp", "Pressure", "Wind"])
    >>> bk = make_background_knowledge(
    ...     var_names=["Temp", "Pressure", "Wind"],
    ...     num_lags=2,
    ...     forbidden=[("Wind", "Temp", 1, 0)],  # Wind(t-1) cannot cause Temp(t)
    ...     required=[("Temp", "Pressure", 1, 0)],  # Temp(t-1) must cause Pressure(t)
    ... )
    >>> res = run_cdnots(df, ParCorr(df.values), num_lags=2, background_knowledge=bk)
    >>> int(res.cg_tig[0, 1, 1]), int(res.cg_tig[2, 0, 1])
    (1, 0)
    """
    from . import exact_knowledge

    d = len(var_names)
    n_per_lag = d + count_c_cols(include_C, num_c_cols)

    def _node_pattern(var_name, lag):
        var_idx = var_names.index(var_name)
        idx = var_idx + lag * n_per_lag
        return f"^X{idx}$"

    # Every rule below is an exact "^X{i}$" pair: set lookups, not a regex scan
    # per lookup (allowed_lags alone makes ~2 d^2 x excluded-lags rules).
    bk = exact_knowledge.ExactPairKnowledge()

    if forbidden:
        for cause_name, effect_name, cause_lag, effect_lag in forbidden:
            # The window is time-invariant, so a forbid is a statement about its
            # shift class. The skeleton checks knowledge through a lag-0
            # endpoint, so anchor the pair there (("B", "A", 1, 2) is the same
            # constraint as ("B", "A", 0, 1)).
            shift = min(cause_lag, effect_lag)
            cause_lag, effect_lag = cause_lag - shift, effect_lag - shift
            src = _node_pattern(cause_name, cause_lag)
            dst = _node_pattern(effect_name, effect_lag)
            bk.add_forbidden_by_pattern(src, dst)
            if cause_lag != effect_lag:
                # Across slices one direction runs backwards in time, so the
                # pair has a single possible edge: forbidding it means removing
                # the adjacency (also when the tuple names the impossible
                # direction). Within one slice (lag 0) the reverse is a real
                # edge and stays allowed.
                bk.add_forbidden_by_pattern(dst, src)

    if required:
        for cause_name, effect_name, cause_lag, effect_lag in required:
            # Also required at its lag-0 copy, like a forbid, so the pair cg_tig
            # reports is oriented too (the skeleton keeps the whole class). The
            # named copy stays required, so exact checks still see it.
            shift = min(cause_lag, effect_lag)
            for c_lag, e_lag in {
                (cause_lag, effect_lag),
                (cause_lag - shift, effect_lag - shift),
            }:
                src = _node_pattern(cause_name, c_lag)
                dst = _node_pattern(effect_name, e_lag)
                bk.add_required_by_pattern(src, dst)

    return bk


def _cdnots_discovery_impl(
    df,
    indep_test,
    num_lags=None,
    allowed_lags=None,
    include_C=True,
    c_array=None,
    c_preset=None,
    alpha=0.05,
    stable=True,
    return_pvals=True,
    max_degree=None,
    max_combinations: int | None = 20,
    priority=2,
    verbose=False,
    show_progress=False,
    impute=None,
    impute_kwargs=None,
    discrete_cols=None,
    background_knowledge=None,
    knowledge=None,
    lag_verify=False,
    alpha_lv=None,
    *,
    contemp_collider_rule: str | None = "majority",
    block_id=None,
    orient_margin=0.0,
    collider_search="full",
    majority_gamma=0.5,
    skeleton_early_stop=False,
    _skeleton_only=False,
):
    """Discover a CDNOTS causal graph.

    Most arguments control the skeleton and CI testing. One orientation option
    is exposed here:

    contemp_collider_rule : {"majority", None}, default "majority"
        How unshielded colliders whose middle node is contemporaneous (lag-0)
        are oriented:

        - ``"majority"`` — majority rule: re-test the pair over a family of
          conditioning sets (see ``collider_search``) and declare a collider
          only if the middle node appears in fewer than half of the separating
          sets. An exact 50% tie, or no separating set, leaves the triple
          ambiguous and unoriented. More conservative about declaring
          colliders.
        - ``None`` — classic rule: declare a collider iff the middle node is in
          *no* separating set found by the skeleton search.

    collider_search : {"full", "sepset"}, default "full"
        Conditioning sets of the majority rule. ``"full"``: every subset of
        the window neighbours of either endpoint (lagged ones included), at
        most ``max_combinations`` per size per endpoint and none larger than
        ``max_degree``, the skeleton's budget; neighbours in the skeleton's
        separating sets for the pair are tried first. ``"sepset"``: only the
        subsets of the skeleton's separating set plus the middle node; it
        costs about as much as the old contemporaneous-only rule and is far
        cheaper than ``"full"``, but orients fewer edges. Ignored when
        ``contemp_collider_rule`` is None.

    majority_gamma : float, default 0.5
        Ambiguity band of the majority rule, in ``[0, 0.5]``: a collider needs
        the middle node in at most this share of the separating sets, a
        non-collider in at least ``1 - majority_gamma``; shares in between
        leave the triple ambiguous. ``0.5`` is the plain majority rule.
        Ignored when ``contemp_collider_rule`` is None.
    skeleton_early_stop : bool, default False
        Opt-in skeleton speed-up; requires ``stable=True`` (ignored
        otherwise). It can change the skeleton under
        ``max_combinations``, and leaves ``pvalue_matrix`` and
        ``graph.sepset`` incomplete. See
        :func:`~causalts.cdnots.skeleton_discovery.skeleton_discovery`.
    _skeleton_only : bool, default False
        Internal. Stop after the skeleton and the time ordering of lagged edges:
        no collider, Meek or C-node orientation. The binary graph's lagged slices
        depend only on lagged adjacencies, which those steps never change, so they
        are identical; lag-0 and C cells are unoriented. Path-level ``knowledge``
        (required/forbidden ancestors) can add or remove lagged edges after this
        point, so it is rejected here. Used by LUCID's factor-adjusted lagged
        search, which keeps only lagged slices.
    """
    validate_priority(priority)
    validate_majority_gamma(majority_gamma)
    knowledge, num_lags = merge_allowed_lags(
        knowledge, allowed_lags, num_lags, background_knowledge=background_knowledge
    )
    if _skeleton_only and knowledge is not None and knowledge.has_path_constraints:
        raise ValueError(
            "_skeleton_only cannot honour path-level knowledge (required or "
            "forbidden ancestors); run the full discovery instead"
        )
    if contemp_collider_rule not in ("majority", None):
        raise ValueError(
            "contemp_collider_rule must be 'majority' or None, "
            f"got {contemp_collider_rule!r}"
        )
    _COLLIDER_SEARCH = {"full": "pc", "sepset": "pc_sepset"}
    if collider_search not in _COLLIDER_SEARCH:
        raise ValueError(
            "collider_search must be 'full' or 'sepset', " f"got {collider_search!r}"
        )
    _IMPUTE_CHOICES = {None, "pairwise_complete", "var_em", "causal_iterative", "mi"}
    impute_kwargs = impute_kwargs or {}
    _mi_kw = None
    if impute not in _IMPUTE_CHOICES:
        raise ValueError(f"impute must be one of {_IMPUTE_CHOICES}, got {impute!r}")
    if impute == "mi":
        # Fail before the (expensive) imputation, and before discrete
        # detection could wrap the test in StratifiedCIT.
        _mi_kw = _mi_settings(impute_kwargs, num_lags)
        _mi_check(indep_test, _mi_kw)
        # Discrete columns matter only once imputation happens: on complete
        # data impute='mi' is skipped and behaves exactly as impute=None.
        if df.isna().any().any():
            found = (
                _detect_discrete_cols(df, df.shape[0])
                if discrete_cols is None
                else discrete_cols
            )
            if found:
                raise NotImplementedError(
                    f"impute='mi' does not support discrete columns "
                    f"({list(found)}); pass discrete_cols=[] to treat them as "
                    "continuous, or use impute=None"
                )
            discrete_cols = []
    discrete_cols, indep_test = _resolve_discrete(df, indep_test, discrete_cols)

    if block_id is not None and len(block_id) != len(df):
        raise ValueError(
            f"block_id has length {len(block_id)}, expected {len(df)} to match df"
        )
    if impute in ("var_em", "causal_iterative", "mi") and not df.isna().any().any():
        warnings.warn(
            f"impute='{impute}' was set but the DataFrame has no NaN values; "
            "skipping imputation.",
            UserWarning,
            stacklevel=2,
        )
        impute = None
    if impute in ("var_em", "causal_iterative", "mi") and block_id is not None:
        from ..utils._embedding import block_run_ids

        if len(block_id) and int(block_run_ids(block_id).max()) > 0:
            # The imputers model the frame as one series (a VAR, or a lag/lead
            # embedding), so a value missing at the start of a block would be
            # imputed from the end of the previous one.
            raise ValueError(
                f"impute={impute!r} does not honour block_id: impute each "
                f"block separately before pooling, or pass impute=None"
            )
    _mi_frames = None
    if impute == "var_em":
        from ..imputation import var_em_impute

        df = var_em_impute(df, **impute_kwargs)
    elif impute == "causal_iterative":
        from ..imputation import iterative_causal_impute

        df = iterative_causal_impute(
            df,
            indep_test,
            num_lags=num_lags,
            allowed_lags=_allowed_of(knowledge),
            include_C=include_C,
            alpha=alpha,
            **impute_kwargs,
        )

    lags = list(range(num_lags + 1))

    # Capture original df and var_names before C is appended
    _df_orig = df.copy()
    _var_names_orig = list(df.columns)

    if include_C:
        T = df.shape[0]
        if c_array is not None:
            C_data = np.asarray(c_array, dtype=float)
            if C_data.ndim == 1:
                C_data = C_data.reshape(-1, 1)
            _check_c_array_length(C_data.shape[0], T)
            _c_node_names = None  # custom array — fall back to C1/C2/... in plot
        elif c_preset is not None:
            C_data = make_c_array(T, c_preset)
            _c_node_names = _C_PRESET_LABELS.get(c_preset)
        else:
            C_data = make_c_array(T, "linear")  # default: np.arange(T)
            _c_node_names = _C_PRESET_LABELS["linear"]
        num_c_cols = C_data.shape[1]
        # A zero-variance context column makes the partial-correlation
        # covariance singular, which surfaces as an opaque LinAlgError from
        # deep inside the CI test. Fail here with something actionable.
        # nanstd: a 'continuous' context is NaN on blocks without one, and a
        # NaN std would skip the check; an all-NaN column is dead too.
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _sd = np.nanstd(np.asarray(C_data, dtype=float), axis=0)
        _dead = np.where(~(_sd >= 1e-12))[0]
        if len(_dead):
            raise ValueError(
                f"context column(s) {_dead.tolist()} are constant and carry no "
                f"information; drop them (a context that never varies cannot "
                f"be distinguished from the intercept)"
            )
        C = pd.DataFrame(C_data)
        df = pd.concat(
            [df.reset_index(drop=True), C],
            axis=1,
        )
    else:
        num_c_cols = 0
        _c_node_names = None

    if impute == "mi":
        from ..imputation import mi_impute

        # The C columns are predictors in the imputation model: a CI test that
        # conditions on C needs draws that respect each variable's relation
        # to it. The CI tests read every copy; the observed df (with NaN)
        # stays the one phase three, the result and the ancestral pass see,
        # as with impute=None.
        _mi_frames = mi_impute(
            _df_orig,
            exog=C_data if include_C else None,
            **_mi_imputer_kwargs(_mi_kw),
        )

    # Needs the number of C columns, so it comes after C is built.
    (
        background_knowledge,
        _forb_ancestor_pairs,
        _any_groups,
        _knowledge_plan,
    ) = _resolve_knowledge(
        knowledge,
        background_knowledge,
        _var_names_orig,
        num_lags,
        include_C,
        num_c_cols,
    )
    # Drop 2*tau_max rows to match tigramite's sample alignment.
    n_drop = 2 * max(lags) if lags else 0
    data = build_lagged_array(df, lags, n_drop, block_id=block_id)
    _check_embedded_rows(data, lags, block_id)
    _check_embedded_contexts(data, lags, df.shape[1], num_c_cols, block_id)

    if _mi_frames is not None:
        indep_test = _mi_wrap(
            indep_test, data, _mi_frames, df, lags, n_drop, block_id, _mi_kw
        )
    else:
        indep_test.data = data
    if _mi_frames is not None or np.isnan(data).any():
        # Missing values: an untestable query (too few complete rows, a
        # numerical failure) is an explicit status, not p = 1. The skeleton
        # and collider searches keep the adjacency and record the query.
        from ..ci_tests.abstain import AbstainingCIT

        indep_test = AbstainingCIT(indep_test)
    else:
        from ..ci_tests.abstain import enable_strict

        # A test left strict by an earlier run with gaps answers as before.
        enable_strict(indep_test, False)

    if hasattr(indep_test, "set_lag_structure"):
        indep_test.set_lag_structure(n_vars=df.shape[1], lags=lags)

    # Propagate embedded discrete column indices to the CI test
    if discrete_cols and hasattr(indep_test, "discrete_cols"):
        from ..ci_tests.stratified_cit import compute_discrete_indices

        # df already includes the C columns, hence include_C=False.
        embedded_disc = compute_discrete_indices(
            discrete_cols, df, lags, include_C=False
        )
        _set_discrete_indices(indep_test, embedded_disc)

    cg_i = initialize_graph(data, None)
    cg_i_cnst = skeleton_cnst(
        cg_i, data, num_lags, include_C=include_C, num_c_cols=num_c_cols
    )
    # Which stage last changed each edge, read by result.explain_edge.
    trace_stage(cg_i, cg_i_cnst, "structural", num_lags)
    _snap = snapshot(cg_i_cnst)
    skel_result = skeleton_discovery(
        cg=cg_i_cnst,
        ci_test=indep_test,
        alpha=alpha,
        stable=stable,
        verbose=verbose,
        show_progress=show_progress,
        return_pvals=return_pvals,
        max_degree=max_degree,
        max_combinations=max_combinations,
        num_lags=num_lags,
        background_knowledge=background_knowledge,
        skeleton_early_stop=skeleton_early_stop,
        any_groups=_any_groups,
    )
    if return_pvals:
        cg_skel, pvals = skel_result
        if hasattr(indep_test, "is_untested"):
            # An abstained query has no p-value: keep its UNTESTED_P out of
            # the records, so the matrix shows NaN (or the tested evidence).
            pvals = [r for r in pvals if not indep_test.is_untested(*r[:3])]
        num_inst_vars = data.shape[1] // (num_lags + 1)
        pvalue_matrix = build_pvalue_matrix(
            pvals, num_inst_vars, num_lags, num_observed=num_inst_vars - num_c_cols
        )
    else:
        cg_skel = skel_result
        pvals = None
        pvalue_matrix = None
    trace_stage(_snap, cg_skel, "skeleton", num_lags)
    cg_skel.explain_meta = {
        "ci_test": _ci_test_name(indep_test),
        "alpha_lv": alpha / 5 if alpha_lv is None else alpha_lv,
        "pvals_kept": bool(return_pvals),
        "early_stop": bool(skeleton_early_stop and stable),
        # What the skeleton removed or kept because of knowledge, recorded
        # during the search (not re-derived later from the knowledge object).
        **_knowledge_decisions(cg_skel),
    }
    _knowledge_unsupported = []
    if _any_groups:
        # The kept copy of each "require any" group is required from here on.
        background_knowledge, _knowledge_unsupported = _any_groups.pin(
            cg_skel, background_knowledge
        )

    _lv_stats = None
    if lag_verify:
        _snap = snapshot(cg_skel)
        cg_skel, _lv_stats = lag_verification_pass(
            cg_skel,
            indep_test,
            alpha=alpha,
            num_lags=num_lags,
            include_C=include_C,
            num_c_cols=num_c_cols,
            verbose=verbose,
            alpha_lv=alpha_lv,
            background_knowledge=background_knowledge,
        )
        trace_stage(_snap, cg_skel, "lag_verify", num_lags)

    cg_skel_cnst = c_lag_cnst(
        cg_skel,
        num_lags,
        include_C=include_C,
        num_c_cols=num_c_cols,
        background_knowledge=background_knowledge,
        forbidden_ancestor_pairs=_forb_ancestor_pairs,
    )
    trace_stage(cg_skel, cg_skel_cnst, "constraints", num_lags)
    if _skeleton_only:
        release_sepsets(cg_skel_cnst)
        cg_tig = cdnots_to_tigramite_graph(
            cg_skel_cnst,
            num_lags=num_lags,
            include_C=include_C,
            num_c_cols=num_c_cols,
            undirected="bidirected",
        )
        result = _build_result(
            cg_skel_cnst,
            cg_tig,
            pvalue_matrix,
            pvals,
            _df_orig,
            _var_names_orig,
            include_C,
            _lv_stats,
            num_lags=num_lags,
            alpha=alpha,
            priority=priority,
            stable=stable,
            num_c_cols=num_c_cols,
            c_node_names=_c_node_names,
            undirected_policy="bidirected",
            block_id=block_id,
            knowledge_plan=_knowledge_plan,
            background_knowledge=background_knowledge,
        )
        result.knowledge_unsupported = _knowledge_unsupported
        result.knowledge_plan = _knowledge_plan
        _attach_impute_info(result, indep_test, impute, _mi_kw, _mi_frames)
        return (result, cg_tig, pvals) if return_pvals else (result, cg_tig)
    # The majority rule searches the window neighbours of both endpoints,
    # lagged ones included, as PC on the window does. Restricting it to
    # contemporaneous neighbours (the old behaviour) means no separating set
    # can contain a lagged node, which in autocorrelated data turns true
    # colliders into "non-colliders".
    cg_sepset = uc_sepset(
        cg_skel_cnst,
        priority=priority,
        num_lags=num_lags,
        background_knowledge=background_knowledge,
        contemp_collider_rule=contemp_collider_rule,
        ci_test=indep_test,
        alpha=alpha,
        lagged_parents=None,
        majority_mode=_COLLIDER_SEARCH[collider_search],
        max_subsets_per_size=max_combinations,
        max_subset_size=max_degree,
        majority_gamma=majority_gamma,
        parentless=_c_nodes(cg_skel_cnst, num_lags, include_C, num_c_cols),
    )
    trace_stage(cg_skel_cnst, cg_sepset, "collider", num_lags)
    # Nothing reads the separating sets after the collider step: let go of
    # the CI test the lazy ones (skeleton_early_stop) hold, and store plain tuples.
    release_sepsets(cg_skel_cnst, cg_sepset)
    cg_meek = meek(
        cg_sepset,
        background_knowledge=background_knowledge,
        num_lags=num_lags,
        forbidden_ancestor_pairs=_forb_ancestor_pairs,
    )
    trace_stage(cg_sepset, cg_meek, "meek", num_lags)

    # Build c_indx for phase_three from the actual C columns in data (lag-0 slice)
    if include_C:
        no_of_inst_var_ph3 = data.shape[1] // (num_lags + 1)
        c_start_ph3 = no_of_inst_var_ph3 - num_c_cols
        c_indx_for_phase3 = pd.DataFrame(data[:, c_start_ph3:no_of_inst_var_ph3])
    else:
        c_indx_for_phase3 = None

    cg_obj = phase_three(
        cg_meek,
        data,
        c_indx=c_indx_for_phase3,
        num_lags=num_lags,
        width="median",
        include_C=include_C,
        num_c_cols=num_c_cols,
        orient_margin=orient_margin,
        background_knowledge=background_knowledge,
        forbidden_ancestor_pairs=_forb_ancestor_pairs,
        backend=_phase3_backend(indep_test),
    )
    trace_stage(cg_meek, cg_obj, "c_node", num_lags)
    if knowledge is not None and knowledge.has_path_constraints:
        from .ancestral import apply_ancestral_constraints

        _snap = snapshot(cg_obj)
        cg_obj, _anc_violations = apply_ancestral_constraints(
            cg_obj,
            knowledge,
            _var_names_orig,
            num_lags,
            include_C,
            num_c_cols=num_c_cols,
            background_knowledge=background_knowledge,
            df=_df_orig,
            verbose=verbose,
            block_id=block_id,
        )
        trace_stage(_snap, cg_obj, "ancestral", num_lags)
    else:
        _anc_violations = None

    # CDNOTS keeps unoriented lag-0 edges (o-o -> symmetric 1s). CDNOTS+
    # drops them; see finish_cdnots_plus. Both defaults are deliberate --
    # cdnots_to_tigramite_graph's docstring explains when each is right.
    cg_tig = cdnots_to_tigramite_graph(
        cg_obj,
        num_lags=num_lags,
        include_C=include_C,
        num_c_cols=num_c_cols,
        undirected="bidirected",
    )
    result = _build_result(
        cg_obj,
        cg_tig,
        pvalue_matrix,
        pvals,
        _df_orig,
        _var_names_orig,
        include_C,
        _lv_stats,
        num_lags=num_lags,
        alpha=alpha,
        priority=priority,
        stable=stable,
        num_c_cols=num_c_cols,
        c_node_names=_c_node_names,
        undirected_policy="bidirected",
        block_id=block_id,
        knowledge_plan=_knowledge_plan,
        background_knowledge=background_knowledge,
    )
    result.ancestral_violations = _anc_violations
    result.knowledge_unsupported = _knowledge_unsupported
    result.knowledge_plan = _knowledge_plan
    _check_cdnots_output(result)
    _report_knowledge_dropped(result)
    _report_ancestral_violations(_anc_violations)
    _attach_impute_info(result, indep_test, impute, _mi_kw, _mi_frames)

    if return_pvals:
        return result, cg_tig, pvals
    return result, cg_tig


def _public_wraps(impl):
    """``functools.wraps`` that keeps the wrapper's own ``__name__`` and
    ``__qualname__``, so the public function still pickles (multiprocessing)."""

    def deco(wrapper):
        name, qualname = wrapper.__name__, wrapper.__qualname__
        out = functools.wraps(impl)(wrapper)
        out.__name__, out.__qualname__ = name, qualname
        return out

    return deco


@reject_lag_list  # outside: reads the slot from _cdnots_discovery_impl's signature
@_public_wraps(_cdnots_discovery_impl)
def cdnots_discovery(*args, **kwargs):
    # With gaps the CI test is put in strict mode (an untestable query raises
    # CIUntestableError); give the caller's object back in the mode it came
    # in, whatever happens, so other engines still get the legacy answers.
    import inspect

    from ..ci_tests.abstain import enable_strict

    bound = inspect.signature(_cdnots_discovery_impl).bind_partial(*args, **kwargs)
    test = bound.arguments.get("indep_test")
    prev = bool(getattr(test, "strict_untestable", False))
    try:
        return _cdnots_discovery_impl(*args, **kwargs)
    finally:
        if test is not None:
            enable_strict(test, prev)


from ..algorithms import register_algorithm  # noqa: E402


@register_algorithm("cdnots")
@reject_lag_list
def run_cdnots(
    df,
    indep_test,
    num_lags=None,
    allowed_lags=None,
    include_C=True,
    c_array=None,
    c_preset=None,
    alpha=0.05,
    stable=True,
    max_degree=None,
    max_combinations=20,
    priority=2,
    verbose=False,
    show_progress=False,
    impute=None,
    impute_kwargs=None,
    discrete_cols=None,
    background_knowledge=None,
    knowledge=None,
    lag_verify=False,
    alpha_lv=None,
    return_pvals=False,
    *,
    block_id=None,
    orient_margin=0.0,
    collider_search="full",
    majority_gamma=0.5,
    skeleton_early_stop=False,
):
    """CDNOTS causal discovery — returns a single :class:`CdnotsResult` object.

    Constraint-based discovery with temporal constraints and optional
    nonstationarity-based orientation (C node).

    Parameters
    ----------
    df : DataFrame
        Input time series DataFrame (T x d).
    indep_test : CIT_Base
        CI test instance.
    num_lags : int or None
        Maximum lag ``L``: the window holds every time slice ``t, t-1, ...,
        t-L`` and the graph's third axis is the real lag ``0..L``. Default
        ``max(allowed_lags)`` when ``allowed_lags`` is given, else 1.
    allowed_lags : list of int or None
        Hard structural prior: lagged edges between *different* variables
        exist only at these lags (positive ints <= ``num_lags``); every
        other lag >= 1 is forbidden for them before the adjacency tests. Self-lags
        (autoregression) stay allowed at every lag and lag 0 is not
        affected. Compiled to :meth:`CausalKnowledge.allowed_lags
        <causalts.cdnots.ancestral.CausalKnowledge.allowed_lags>` and merged
        with ``knowledge``; a required edge at an excluded lag raises. The
        intermediate time slices stay in the window (and in the conditioning
        sets), so this is a claim about the process, not a speed option: to
        only *show* some lags, search them all and filter the output. The
        excluded cells are False in ``result.search_domain_mask``. Replaces
        the removed ``lag_list`` and takes its positional slot, so pass it
        by keyword: a non-None value given positionally raises ``TypeError``.
        It compiles to ``CausalKnowledge``, so it cannot be combined with
        ``background_knowledge`` (``ValueError``): give those edge constraints
        as ``knowledge=`` instead.
    include_C : bool
        Include the time-index nonstationarity node C.
    alpha : float
        Significance level for skeleton CI tests.
    stable : bool
        Use stable (batch) skeleton discovery.
    max_degree : int or None
        Maximum conditioning set size.
    max_combinations : int
        Maximum conditioning sets per edge per depth.
    priority : int
        Collider conflict resolution strategy: 0 (overwrite),
        1 (abstain on conflicts) or 2 (keep the first collider).
    verbose : bool
        Print CI test results.
    show_progress : bool
        Show tqdm progress bar.
    impute : str or None
        Imputation strategy. ``None`` / ``'pairwise_complete'``: each CI test
        drops its rows with a NaN (per-test complete case). ``'mi'``: multiple
        imputation; ``m`` stochastic completions
        (:func:`causalts.imputation.mi_impute`, a Bayesian VAR) each go
        through the lag / C embedding and every CI test is pooled over them
        (:class:`~causalts.ci_tests.mi_pooled.MIPooledCIT`): Rubin's rules for
        ``ParCorr`` (``GCM`` / ``PCM`` experimental); for KCI, SplitKCI,
        RCoT, CMIknn, RAFT, DFCIT and WGCM experimental pooled p-values
        (``pooling="auto"`` picks D2 with an
        :class:`~causalts.ci_tests.mi_pooled.ExperimentalMIPoolingWarning`;
        ``"licht_rubin"`` by name). The imputer stays linear-Gaussian with a
        nonlinear test, so nonlinear value-dependent (MAR) gaps can make the
        pooled test over-reject. Assumes MAR and a roughly stationary series;
        measured cost at ``m=10`` about 14x complete-case discovery with
        ``ParCorr``, 3-26x with RaFT and 12-65x with RCoT. Phase three still scores the
        observed rows. ``'var_em'`` / ``'causal_iterative'``: a single fill
        before discovery, which inflates false positives. With gaps (``None``,
        ``'pairwise_complete'``, ``'mi'``) an untestable query (too few
        complete rows, a numerical failure) is not read as independence: the
        adjacency is kept and the query recorded in ``result.untested_queries``
        and ``result.impute_info``.
    impute_kwargs : dict or None
        Extra kwargs for imputation; for ``'mi'``: ``m`` (10), ``seed`` (0),
        ``n_lags`` (the maximum lag; lower raises unless
        ``allow_short_imputation_lag=True``), ``n_sweeps`` (50) and ``ridge``
        (1.0), and ``pooling`` (``"auto"``, ``"rubin"``, ``"d2"``,
        ``"licht_rubin"``). The resolved values, including the pooling rule,
        are in ``result.impute_info["mi"]``. The experimental spline imputer is
        the standalone ``mi_impute(model="spline")``, not a discovery option.
    discrete_cols : list or None
        Discrete column names (auto-detected if None; ``[]`` opts out). A CI
        test that cannot handle discrete columns is wrapped in
        ``StratifiedCIT``.
    background_knowledge : BackgroundKnowledge or None
        Domain constraints (forbidden/required edges).
    knowledge : CausalKnowledge or None
        Edge and path constraints. Lag ranges from
        :meth:`~causalts.cdnots.ancestral.CausalKnowledge.forbid_edge` /
        :meth:`~causalts.cdnots.ancestral.CausalKnowledge.require_edge` are
        enforced in the skeleton: forbidden lags are not adjacency-tested,
        ``quantifier="all"`` lags are required, and under ``quantifier="any"`` a removal
        that would delete every lag copy of the pair is vetoed for the copy
        with the smallest max p-value; the strongest surviving copy is then
        protected through the later steps. Groups kept only by the veto are
        listed in ``result.knowledge_unsupported``. A kept copy stays an
        adjacency, so it enters the conditioning sets of the effect's other
        tests (and its neighbours'): those tests can change, and a wrong prior
        adds a noise node to them. Lag-range constraints cannot be combined
        with ``background_knowledge`` (raises).
    lag_verify : bool
        Run multi-lag redundancy pass after skeleton.
    alpha_lv : float or None
        Significance threshold for the redundancy test
        (defaults to alpha/5).
    return_pvals : bool
        If True, stores all CI test p-values in the result object,
        enabling result.pvalue_matrix and result.plot_pvalues().
    block_id : array-like of shape (T,) or None
        Block label per row, for pooled multi-dataset or observational +
        interventional input. When given, the lag embedding shifts within
        blocks so no embedded row spans a boundary, and the leading
        ``2 * max_lag`` rows of *each* block are dropped. Leave as None for a
        single contiguous series — the default reproduces the previous
        behaviour exactly. Stored as ``result.block_id``; the post-hoc
        methods that re-embed lags (``deconfound``, ``pds_filter``, effect
        estimation) do not honour it yet and warn when it has several runs.
    collider_search : {"full", "sepset"}
        Conditioning sets the lag-0 collider vote searches. ``"full"``
        (default): every subset of the endpoints' window neighbours, within
        the skeleton's budget (``max_combinations`` per size per endpoint,
        ``max_degree``); most accurate, but more CI tests. ``"sepset"``: only subsets of the
        skeleton's separating set plus the middle node; about the cost of the
        old contemporaneous-only rule, with fewer edges oriented.
    majority_gamma : float
        Ambiguity band of the lag-0 collider vote, in ``[0, 0.5]`` (default
        0.5, the plain majority rule). A collider needs the middle node in at
        most this share of the separating sets, a non-collider in at least
        ``1 - majority_gamma``; shares in between leave the triple ambiguous.
    skeleton_early_stop : bool
        Opt-in speed-up of the skeleton search (default False); requires
        ``stable=True`` and is ignored otherwise. Faster: it
        stops testing a pair at a depth once it is found independent, and
        tests a pair's remaining separating sets only if a collider rule
        reads them. With ``max_combinations=None`` and a deterministic test
        the skeleton and the orientation are unchanged; ``pvalue_matrix``
        and ``graph.sepset`` are not (skipped tests leave gaps). **It can change the
        skeleton when the** ``max_combinations`` **cap is active**: it then
        freezes the neighbour ranking at the start of each depth (canonical
        PC-stable, Colombo & Maathuis 2014).
        In a benchmark at cap 20, about 4-6% of skeletons differed with GCM
        and SplitKCI, at equivalent accuracy; batched ParCorr is unchanged.
        See :func:`~causalts.cdnots.skeleton_discovery.skeleton_discovery`.

    Returns
    -------
    CdnotsResult
        Self-contained result with graph, p-values, plotting, and
        effect-estimation methods.

    Notes
    -----
    Unoriented contemporaneous edges (``o-o``) are **kept**, rendered in
    ``cg_tig`` as symmetric 1s. :func:`run_cdnots_plus` **drops** them
    instead. Both defaults are deliberate; neither is the CPDAG itself,
    which is preserved on ``result.graph``. Re-render either way after the
    fact with ``result.to_binary(undirected=...)``, or losslessly with
    ``result.to_marks()``.
    """
    if num_lags is not None and num_lags < 0:
        raise ValueError(f"num_lags must be >= 0, got {num_lags}")
    df = normalize_nullable_numeric(df)
    disc_out = cdnots_discovery(
        df=df,
        indep_test=indep_test,
        num_lags=num_lags,
        allowed_lags=allowed_lags,
        include_C=include_C,
        c_array=c_array,
        c_preset=c_preset,
        alpha=alpha,
        stable=stable,
        return_pvals=return_pvals,
        max_degree=max_degree,
        max_combinations=max_combinations,
        priority=priority,
        verbose=verbose,
        show_progress=show_progress,
        impute=impute,
        impute_kwargs=impute_kwargs,
        discrete_cols=discrete_cols,
        background_knowledge=background_knowledge,
        knowledge=knowledge,
        lag_verify=lag_verify,
        alpha_lv=alpha_lv,
        block_id=block_id,
        orient_margin=orient_margin,
        collider_search=collider_search,
        majority_gamma=majority_gamma,
        skeleton_early_stop=skeleton_early_stop,
    )
    disc_out[0].algorithm = "cdnots"
    return disc_out[0]


def _run_cdnots_plus_impl(
    df,
    indep_test,
    num_lags=None,
    allowed_lags=None,
    include_C=True,
    c_array=None,
    c_preset=None,
    alpha=0.01,
    max_degree=None,
    max_conds_py=None,
    max_conds_px=None,
    priority=1,
    verbose=False,
    show_progress=False,
    impute=None,
    impute_kwargs=None,
    discrete_cols=None,
    background_knowledge=None,
    knowledge=None,
    lag_verify=False,
    alpha_lv=None,
    return_pvals=False,
    *,
    block_id=None,
    legacy_mci_conds=False,
    orient_margin=0.1,
    return_prefix=False,
    majority_gamma=0.5,
    lag0_orient=None,
    alpha_mci=None,
    addback_alpha=None,
    veto_alpha=None,
    c_condition="selected",
    c_gate_alpha=C_GATE_ALPHA,
):
    """CDNOTS+ causal discovery (PCMCI+-style two-phase skeleton).

    Phase 1: Per-variable PC-stable skeleton (finds parent superset).
    Phase 2: MCI re-test that conditions only on discovered parents,
    avoiding over-conditioning. Same orientation pipeline as
    :func:`run_cdnots`.

    Parameters
    ----------
    df : DataFrame
        Input time series DataFrame (T x d).
    indep_test : CIT_Base
        CI test instance.
    num_lags : int or None
        Maximum lag ``L``: the window holds every time slice ``t, t-1, ...,
        t-L`` and the graph's third axis is the real lag ``0..L``. Default
        ``max(allowed_lags)`` when ``allowed_lags`` is given, else 1.
    allowed_lags : list of int or None
        Hard structural prior: lagged edges between *different* variables
        exist only at these lags (positive ints <= ``num_lags``); every
        other lag >= 1 is forbidden for them before the adjacency tests. Self-lags
        (autoregression) stay allowed at every lag and lag 0 is not
        affected. Compiled to :meth:`CausalKnowledge.allowed_lags
        <causalts.cdnots.ancestral.CausalKnowledge.allowed_lags>` and merged
        with ``knowledge``; a required edge at an excluded lag raises. The
        intermediate time slices stay in the window (and in the conditioning
        sets), so this is a claim about the process, not a speed option: to
        only *show* some lags, search them all and filter the output. The
        excluded cells are False in ``result.search_domain_mask``. Replaces
        the removed ``lag_list`` and takes its positional slot, so pass it
        by keyword: a non-None value given positionally raises ``TypeError``.
        It compiles to ``CausalKnowledge``, so it cannot be combined with
        ``background_knowledge`` (``ValueError``): give those edge constraints
        as ``knowledge=`` instead.
    include_C : bool
        Include the time-index nonstationarity node C.
    alpha : float
        Significance level for both skeleton phases. Default 0.01, matching
        PCMCI+'s default and the setting empirically better for CDNOTS+ (plain
        CDNOTS keeps 0.05).
    max_degree : int or None
        Maximum conditioning-set size in phase 1.
    max_conds_py : int or None
        Maximum parents of Y in phase 2 MCI conditioning.
    max_conds_px : int or None
        Maximum parents of X in phase 2 MCI conditioning.
    priority : int
        Collider conflict resolution strategy: 0 (overwrite),
        1 (abstain on conflicts) or 2 (keep the first collider).
    verbose : bool
        Print CI test results.
    show_progress : bool
        Show tqdm progress bar.
    impute : str or None
        Imputation strategy, as in :func:`run_cdnots`. ``None`` /
        ``'pairwise_complete'``: each CI test drops its rows with a NaN.
        ``'mi'``: multiple imputation; every CI test, in every phase (skeleton,
        MCI, collider votes, lag verification, add-back / veto), is pooled
        over ``m`` imputed copies, each embedded at that phase's lags (same
        supported tests, pooling rules and caveats as :func:`run_cdnots`).
        ``'var_em'`` / ``'causal_iterative'``: a single fill before discovery.
        With gaps (``None``, ``'pairwise_complete'``, ``'mi'``) each CI test
        uses the rows complete for that query (test-wise complete-case
        deletion), and a query with too few such rows is retested on a
        smaller conditioning set, in every phase (skeleton, MCI, collider
        votes, lag verification, add-back / veto). Nodes at the effect's lag
        and C columns are never dropped (nor, in lag verification, the other
        lags under test). The rest are dropped one at a time until the test
        answers, in tiers: first the cause's shifted parents, then nodes
        neither endpoint ranks as a parent, then the effect's parents;
        weakest first within a tier by phase-1 strength, a node's strongest
        link to either endpoint. During phase 1 only the current target's
        strengths exist (the strength phase 1 currently ranks the effect's
        parents by), so for a query between two variables the cause's
        shifted parents are unranked and fall in the middle tier. Only an
        independence found on the smaller set is used: it removes the link,
        and the set tested is its p-value record; its explicit part (inside
        the engine's conditioning set) is the separating set, so C columns
        that ``c_condition`` adds implicitly appear in the p-value record
        and ``result.ci_audit`` but not in the separating set. Under the causal
        Markov and adjacency-faithfulness assumptions that rules out a direct
        edge when the data are missing completely at random; when
        missingness depends on observed values (MAR), deleting rows per test
        can hide separating sets and leave extra edges. A dependence found on
        the smaller set answers a different query (a dropped node can leave
        a confounding path open), so it is treated like an untestable query:
        the link stays, it updates no numeric strength (a parent with no
        usable full answer yet is ranked last) and gives no p-value, it
        contributes an unknown collider vote (a collider is oriented only if
        every outcome of such votes gives the same class), and the add-back
        / veto leave the link as it is.
        Reduced answers are in ``result.reduced_queries`` as ``(X, Y, Z,
        Z_used)``, abstentions in ``result.untested_queries``, and every call
        not answered in full in ``result.ci_audit``;
        ``result.impute_info["ci_outcomes"]`` counts full, reduced-independent,
        reduced-dependent, untestable and numerical-failure answers per phase
        (events and distinct queries): five kinds read from the three-way
        ``CIOutcome.status`` (full, reduced, untestable) and the level.
    impute_kwargs : dict or None
        Extra kwargs for imputation; for ``'mi'`` the same keys and defaults
        as :func:`run_cdnots` (``m``, ``seed``, ``n_lags``, ``n_sweeps``,
        ``ridge``, ``allow_short_imputation_lag``, ``pooling``), resolved in
        ``result.impute_info["mi"]``.
    discrete_cols : list or None
        Discrete column names (auto-detected if None; ``[]`` opts out). A CI
        test that cannot handle discrete columns is wrapped in
        ``StratifiedCIT``.
    background_knowledge : BackgroundKnowledge or None
        Domain constraints (forbidden/required edges).
    knowledge : CausalKnowledge or None
        Edge and path constraints. Lag ranges from
        :meth:`~causalts.cdnots.ancestral.CausalKnowledge.forbid_edge` /
        :meth:`~causalts.cdnots.ancestral.CausalKnowledge.require_edge` are
        enforced in the skeleton: forbidden lags are not adjacency-tested,
        ``quantifier="all"`` lags are required, and under ``quantifier="any"`` a removal
        that would delete every lag copy of the pair is vetoed for the copy
        with the smallest max p-value; the strongest surviving copy is then
        protected through the later steps. Groups kept only by the veto are
        listed in ``result.knowledge_unsupported``. A kept copy stays an
        adjacency, so it enters the conditioning sets of the effect's other
        tests (and its neighbours'): those tests can change, and a wrong prior
        adds a noise node to them. Lag-range constraints cannot be combined
        with ``background_knowledge`` (raises).
    lag_verify : bool
        Run multi-lag redundancy pass after skeleton.
    alpha_lv : float or None
        Significance threshold for the redundancy test.
    return_pvals : bool
        If True, stores all CI test p-values. Set to False for large
        d to save memory.
    block_id : array-like of shape (T,) or None
        Block label per row, for pooled multi-dataset or observational +
        interventional input. When given, the lag embedding shifts within
        blocks so no embedded row spans a boundary. Leave as None for a single
        contiguous series — the default reproduces the previous behaviour
        exactly.
    legacy_mci_conds : bool
        Restore the pre-alignment phase-2 conditioning rule. The default
        (False) matches PCMCI+'s ``_run_pcalg_test``.
    return_prefix : bool
        Return the :class:`CdnotsPlusPrefix` computed just before Meek
        orientation instead of a result, so several ``orient_margin`` values
        can share one skeleton + collider phase. Feed it to
        :func:`finish_cdnots_plus`. ``orient_margin`` is stored on the prefix
        as the default ``finish_cdnots_plus`` uses.
    orient_margin : float
        Confidence gate on the ``include_C`` nonstationarity orientation
        (see :func:`phase_three`). ``0.0`` commits every contemporaneous edge
        to a direction. Positive values (default ``0.1``) leave ambiguous
        contemporaneous edges undirected, and CDNOTS+ then drops them. No
        effect when ``include_C=False``.
    majority_gamma : float
        Ambiguity band of the majority collider rule, in ``[0, 0.5]``
        (default 0.5, PCMCI+'s rule). A collider needs the middle node in at
        most this share of the separating sets, a non-collider in at least
        ``1 - majority_gamma``; shares in between leave the triple ambiguous.
    lag0_orient : {None, "lingam"}
        Orient lag-0 edges that conditional independence leaves undirected
        (``o-o``) or conflicting (``x-x``). ``"lingam"`` orders the innovations
        of each such component with DirectLiNGAM and orients an edge only when
        the direction holds in at least 90% of bootstrap re-orderings, one
        endpoint's innovations reject normality (``p < 0.01``), and it makes
        no unshielded collider the CI step ruled out; Meek then propagates
        the new arrowheads. Linear Gaussian data are left as they are. Needs
        non-Gaussian noise to help, and assumes linear mechanisms: on spline
        mechanisms with Laplace or Gaussian noise most of its orientations
        were wrong (small F1 cost, SHD up to +0.75), though with uniform noise
        it still helped; on CausalRivers it left F1 unchanged (SHD +0.5).
        Discrete columns are never oriented. The decisions are stored on
        ``result.lag0_orientations``. Cost: 101 DirectLiNGAM orderings per
        undirected component, each O(k^3 n) for k nodes and n rows (vectorised;
        about 0.1 s at k=30, n=1000). Default ``None`` (off).
    alpha_mci : float or None
        Significance level of the phase 2 MCI test only; ``None`` (default)
        uses ``alpha``. A loose ``alpha`` with a strict ``alpha_mci`` (e.g.
        0.05 / 0.001) picks conditioning sets permissively but keeps links
        strictly, as PCMCI's ``pc_alpha`` / ``alpha_level`` do. With
        ``addback_alpha`` / ``veto_alpha``, ``alpha=0.01`` without
        ``alpha_mci`` lost less F1 than ``0.05 / 0.001`` at T=100 for d >= 30
        and was within 0.01 F1 of it elsewhere (linear simulations, same
        seeds).
    addback_alpha, veto_alpha : float or None
        Refine the lagged cross links of the finished graph (after
        orientation, so oriented lag-0 parents are conditioned on). Add-back
        re-tests every absent lagged link with the MCI conditioning set
        (parents of both endpoints, ``X``'s shifted by its lag, plus each
        endpoint's next lag) and adds it when ``p < addback_alpha``; the
        veto then re-tests every lagged link of the grown graph the same way
        and removes it when ``p > veto_alpha``. This recovers links that
        phase 1 drops at depth 0, where ``Y``'s own past masks them. Lag-0,
        self and C links are not touched. The graph is then re-oriented from
        the refined skeleton, and refinement repeated on the new orientation
        until a pass changes nothing (at most 5 passes). Each pass that
        changes a link re-runs the majority collider step (the dominant cost
        of CDNOTS+): about 1.5-2.7x a plain run in linear simulations
        (d 10-30). A refined prefix cannot be finished at another
        ``orient_margin`` or ``lag0_orient``. Changes are stored on
        ``result.lag_refinements`` and their p-values written into
        ``pvalue_matrix``. Contiguous lags only; not with ``max_conds_py`` /
        ``max_conds_px``. In linear simulations (d 10-50, T 100-1000),
        ``addback_alpha=1e-4, veto_alpha=0.001`` at ``alpha=0.01`` (no
        ``alpha_mci``), against the plain run at the same alpha, lowered SHD
        in every setting and raised F1 by 0.007-0.05, except at T=100 with
        d=50 (F1 -0.03); against the best single plain alpha it raised F1 in
        9 of 12 settings and lowered SHD in 11 of 12 (SHD +1.5 at T=1000,
        d=50). On nonlinear simulations (spline / MLP, d 10-20, T 300-1000)
        with ``raft`` and the same alphas it was about neutral (F1 within
        0.03). It needs a CI test with power at the sample size, since the
        veto drops links the test cannot detect (by default ``splitkci``
        tests on half the rows, so at T=300 it lost up to 0.12 F1; about
        neutral at T=1000), and p-values that
        track effect size: on long real series (CausalRivers, 5-node graphs)
        the add-back added about four false links per true one (F1
        unchanged, SHD +2). Default ``None`` (off).
    c_condition : {"selected", "always", "auto"}
        When CI tests between two observed variables condition on the C
        node. ``"selected"`` (default): only where the search selected C, as
        a parent or in a separating set. ``"always"``: every such test also
        conditions on the lag-0 C columns, in every phase (skeleton, MCI,
        collider votes, lag verification and refinement), so a shift that
        reaches many variables is absorbed everywhere rather than only next to
        C. ``"auto"``: before the search, a trend gate regresses each observed
        variable on the C columns and Wald-tests the C coefficients with a
        HAC covariance whose bandwidth grows with the residuals' persistence
        (computed within ``block_id`` blocks); if the smallest p-value is below
        ``c_gate_alpha / d`` the run is ``"always"``, otherwise
        ``"selected"``. The HAC errors keep strongly autocorrelated but
        stationary series from triggering it, and, unlike asking whether the
        search keeps a C -> X edge, it still fires on persistent shifts that a
        variable's own lags absorb. Tests that involve C itself (which decide
        the C -> X edges) are never changed, and C stays a node, so C -> X
        edges and C-based orientation are kept. Needs ``include_C=True``.
        Whether conditioning was active is stored on
        ``result.c_condition_active``, and for ``"auto"`` the gate's smallest
        p-value on ``result.c_gate_pvalue``. When active, every such test
        drops rows where a C column is missing (e.g. blocks without a
        context); a warning reports how many.
    c_gate_alpha : float
        Family-wise threshold of the ``"auto"`` gate, in (0, 1); default
        ``1e-6``, tuned on simulated data with level shifts, variance shifts
        and autocorrelation up to near unit root (AR 0.99; 300--3000 rows,
        8--30 variables). Used only when ``c_condition="auto"``, but
        validated in every mode.

    Returns
    -------
    CdnotsResult or CdnotsPlusPrefix
        Self-contained result, or the prefix when ``return_prefix=True``.

    Notes
    -----
    Unoriented contemporaneous edges (``o-o``) are **dropped** from
    ``cg_tig``, where :func:`run_cdnots` keeps them as symmetric 1s. The drop
    suits regimes where lag-0 edges are invalid or confounded; where
    contemporaneous structure is real it costs recall. Both defaults are
    deliberate, and neither discards the CPDAG -- it is preserved on
    ``result.graph``. Re-render the other way with
    ``result.to_binary(undirected="bidirected")``, or losslessly with
    ``result.to_marks()``.
    """
    if num_lags is not None and num_lags < 0:
        raise ValueError(f"num_lags must be >= 0, got {num_lags}")
    df = normalize_nullable_numeric(df)
    validate_priority(priority)
    validate_majority_gamma(majority_gamma)
    knowledge, num_lags = merge_allowed_lags(
        knowledge, allowed_lags, num_lags, background_knowledge=background_knowledge
    )
    if lag0_orient not in (None, "lingam"):
        raise ValueError(f"lag0_orient must be None or 'lingam', got {lag0_orient!r}")
    if c_condition not in C_CONDITION_MODES:
        raise ValueError(
            f"c_condition must be one of {C_CONDITION_MODES}, got {c_condition!r}"
        )
    if isinstance(c_gate_alpha, bool) or not (
        isinstance(c_gate_alpha, numbers.Real) and 0 < c_gate_alpha < 1
    ):
        raise ValueError(f"c_gate_alpha must be in (0, 1), got {c_gate_alpha!r}")
    if c_condition != "selected" and not include_C:
        raise ValueError(
            f"c_condition={c_condition!r} needs include_C=True (there is no C "
            f"node to condition on)"
        )
    for _name, _a in (
        ("alpha_mci", alpha_mci),
        ("addback_alpha", addback_alpha),
        ("veto_alpha", veto_alpha),
    ):
        if _a is not None and not 0 < _a < 1:
            raise ValueError(f"{_name} must be in (0, 1) or None, got {_a!r}")
    _refine = addback_alpha is not None or veto_alpha is not None
    if _refine:
        if not np.isfinite(orient_margin) or orient_margin < 0:
            raise ValueError(
                f"orient_margin must be finite and >= 0, got {orient_margin!r}"
            )
        if max_conds_py is not None or max_conds_px is not None:
            # A refinement-added parent has no rank among phase 1's: first
            # would evict the strongest, last would fall outside the cap.
            raise ValueError(
                "addback_alpha / veto_alpha cannot be combined with "
                "max_conds_py / max_conds_px"
            )
        if (
            isinstance(num_lags, bool)
            or not isinstance(num_lags, (int, np.integer))
            or num_lags < 1
        ):
            raise ValueError(
                f"addback_alpha / veto_alpha need an integer num_lags >= 1, got "
                f"{num_lags!r}"
            )
    _IMPUTE_CHOICES = {None, "pairwise_complete", "var_em", "causal_iterative", "mi"}
    impute_kwargs = impute_kwargs or {}
    _mi_kw = None
    if impute not in _IMPUTE_CHOICES:
        raise ValueError(f"impute must be one of {_IMPUTE_CHOICES}, got {impute!r}")
    if impute == "mi":
        # As in CDNOTS: fail before the (expensive) imputation, and before
        # discrete detection could wrap the test in StratifiedCIT.
        _mi_kw = _mi_settings(impute_kwargs, num_lags)
        _mi_check(indep_test, _mi_kw)
        # On complete data impute='mi' is skipped (== impute=None), so
        # discrete columns matter only when there are gaps.
        if df.isna().any().any():
            found = (
                _detect_discrete_cols(df, df.shape[0])
                if discrete_cols is None
                else discrete_cols
            )
            if found:
                raise NotImplementedError(
                    f"impute='mi' does not support discrete columns "
                    f"({list(found)}); pass discrete_cols=[] to treat them as "
                    "continuous, or use impute=None"
                )
            discrete_cols = []
    discrete_cols, indep_test = _resolve_discrete(df, indep_test, discrete_cols)

    if block_id is not None and len(block_id) != len(df):
        raise ValueError(
            f"block_id has length {len(block_id)}, expected {len(df)} to match df"
        )
    if impute in ("var_em", "causal_iterative", "mi") and not df.isna().any().any():
        warnings.warn(
            f"impute='{impute}' was set but the DataFrame has no NaN values; "
            "skipping imputation.",
            UserWarning,
            stacklevel=2,
        )
        impute = None
    if impute in ("var_em", "causal_iterative", "mi") and block_id is not None:
        from ..utils._embedding import block_run_ids

        if len(block_id) and int(block_run_ids(block_id).max()) > 0:
            # The imputers model the frame as one series (a VAR, or a lag/lead
            # embedding), so a value missing at the start of a block would be
            # imputed from the end of the previous one.
            raise ValueError(
                f"impute={impute!r} does not honour block_id: impute each "
                f"block separately before pooling, or pass impute=None"
            )
    if impute == "var_em":
        from ..imputation import var_em_impute

        df = var_em_impute(df, **impute_kwargs)
    elif impute == "causal_iterative":
        from ..imputation import iterative_causal_impute

        df = iterative_causal_impute(
            df,
            indep_test,
            num_lags=num_lags,
            allowed_lags=_allowed_of(knowledge),
            include_C=include_C,
            alpha=alpha,
            **impute_kwargs,
        )

    lags = list(range(num_lags + 1))

    _df_orig = df.copy()
    _var_names_orig = list(df.columns)

    if include_C:
        T = df.shape[0]
        if c_array is not None:
            C_data = np.asarray(c_array, dtype=float)
            if C_data.ndim == 1:
                C_data = C_data.reshape(-1, 1)
            _check_c_array_length(C_data.shape[0], T)
            _c_node_names = None
        elif c_preset is not None:
            C_data = make_c_array(T, c_preset)
            _c_node_names = _C_PRESET_LABELS.get(c_preset)
        else:
            C_data = make_c_array(T, "linear")
            _c_node_names = _C_PRESET_LABELS["linear"]
        num_c_cols = C_data.shape[1]
        # A zero-variance context column makes the partial-correlation
        # covariance singular, which surfaces as an opaque LinAlgError from
        # deep inside the CI test. Fail here with something actionable.
        # nanstd: a 'continuous' context is NaN on blocks without one, and a
        # NaN std would skip the check; an all-NaN column is dead too.
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _sd = np.nanstd(np.asarray(C_data, dtype=float), axis=0)
        _dead = np.where(~(_sd >= 1e-12))[0]
        if len(_dead):
            raise ValueError(
                f"context column(s) {_dead.tolist()} are constant and carry no "
                f"information; drop them (a context that never varies cannot "
                f"be distinguished from the intercept)"
            )
        C = pd.DataFrame(C_data)
        df = pd.concat(
            [df.reset_index(drop=True), C],
            axis=1,
        )
    else:
        num_c_cols = 0
        _c_node_names = None

    _mi_frames = None
    if impute == "mi":
        from ..imputation import mi_impute

        # As in CDNOTS: C is a predictor of the imputation model, the CI
        # tests read every copy, and the observed df (with NaN) is what the
        # orientation tail and the result see.
        _mi_frames = mi_impute(
            _df_orig,
            exog=C_data if include_C else None,
            **_mi_imputer_kwargs(_mi_kw),
        )

    # Needs the number of C columns, so it comes after C is built.
    (
        background_knowledge,
        _forb_ancestor_pairs,
        _any_groups,
        _knowledge_plan,
    ) = _resolve_knowledge(
        knowledge,
        background_knowledge,
        _var_names_orig,
        num_lags,
        include_C,
        num_c_cols,
        algorithm="CDNOTS+",
    )
    # Drop 2*tau_max rows to match tigramite's sample alignment: ensures
    # consistent effective T across Phase 1 and Phase 2 (MCI), and matches
    # PCMCI+'s _get_array which uses T - 2*tau_max samples.
    n_drop = 2 * max(lags) if lags else 0
    data = build_lagged_array(df, lags, n_drop, block_id=block_id)
    _check_embedded_rows(data, lags, block_id)
    _check_embedded_contexts(data, lags, df.shape[1], num_c_cols, block_id)
    # The deeper array that MCI, the collider votes and the lagged-link
    # refinement read (see _deep_lags).
    ext_lags, data_ext = (
        _deep_array(df, lags, block_id=block_id) if num_lags > 0 else (lags, None)
    )

    if _mi_frames is not None:
        # Those phases assign indep_test.data = data_ext; the wrapper switches
        # to the copies embedded the same way (registered here).
        indep_test = _mi_wrap(
            indep_test,
            data,
            _mi_frames,
            df,
            lags,
            n_drop,
            block_id,
            _mi_kw,
            extra=[] if data_ext is None else [(data_ext, ext_lags, 2 * max(lags))],
        )
    else:
        indep_test.data = data
    _abstainer = None
    _strengths = _PlanStrengths()

    # data_ext reads max(lags) earlier rows of df than data does, so check both.
    if (
        _mi_frames is not None
        or np.isnan(data).any()
        or (data_ext is not None and np.isnan(data_ext).any())
    ):
        # Missing values: an untestable query (too few complete rows, a
        # numerical failure) is an explicit status, not p = 1. Every phase
        # that removes a link on a CI result keeps it; the add-back and veto
        # skip the query (see _lag_refine_step).
        from ..ci_tests.abstain import AbstainingCIT, ReducingCIT

        if _REDUCE_RULE is not None:
            # Too few rows for a conditioning set: retest on a smaller one
            # (see _reduction_plan); only an independence found on it counts.
            _base_test = indep_test
            indep_test = ReducingCIT(
                indep_test,
                _reduction_plan(
                    _REDUCE_RULE,
                    df.shape[1],
                    df.shape[1] - num_c_cols,
                    _strengths,
                    all_rows=_mi_frames is not None,
                    min_samples=lambda: getattr(_base_test, "_min_samples", 30),
                ),
            )
        indep_test = _abstainer = AbstainingCIT(indep_test)
    else:
        from ..ci_tests.abstain import enable_strict

        # A test left strict by an earlier run with gaps answers as before.
        enable_strict(indep_test, False)

    if hasattr(indep_test, "set_lag_structure"):
        indep_test.set_lag_structure(n_vars=df.shape[1], lags=lags)

    if discrete_cols and hasattr(indep_test, "discrete_cols"):
        from ..ci_tests.stratified_cit import compute_discrete_indices

        # df already includes the C columns, hence include_C=False.
        embedded_disc = compute_discrete_indices(
            discrete_cols, df, lags, include_C=False
        )
        _set_discrete_indices(indep_test, embedded_disc)

    c_gate_pvalue = None
    if c_condition == "auto":
        # Decided once, before the search, on the un-embedded series.
        n_obs_cols = df.shape[1] - num_c_cols
        _fires, c_gate_pvalue = trend_gate(
            df.iloc[:, :n_obs_cols].to_numpy(dtype=float),
            df.iloc[:, n_obs_cols:].to_numpy(dtype=float),
            alpha=c_gate_alpha,
            block=None if block_id is None else np.asarray(block_id),
        )
        _active = _fires
    else:
        _active = c_condition == "always"
    if _active:
        _c_vals = df.iloc[:, df.shape[1] - num_c_cols :].to_numpy(dtype=float)
        _n_missing = int((~np.isfinite(_c_vals).all(axis=1)).sum())
        if _n_missing:
            warnings.warn(
                f"c_condition={c_condition!r}: the C columns are missing on "
                f"{_n_missing} of {len(_c_vals)} rows; every CI test between "
                "observed variables now conditions on C and drops those rows "
                "(e.g. blocks without a context).",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
        # Every later use of indep_test (phase 1, MCI, collider votes, lag
        # verification, refinement) goes through the proxy; its data /
        # lag-structure / discrete attributes are the wrapped test's.
        indep_test = ContextConditionedTest(
            indep_test,
            n_inst=df.shape[1],
            num_c_cols=num_c_cols,
            active=True,
        )

    cg_i = initialize_graph(data, None)
    cg_i_cnst = skeleton_cnst(
        cg_i, data, num_lags, include_C=include_C, num_c_cols=num_c_cols
    )
    # Which stage last changed each edge, read by result.explain_edge.
    trace_stage(cg_i, cg_i_cnst, "structural", num_lags)
    _snap = snapshot(cg_i_cnst)

    # --- Phase 1: Per-variable skeleton (like PCMCI+'s run_pc_stable) ---
    def _phase1():
        if _abstainer is not None:
            _abstainer.set_context("phase1", alpha)
            _strengths.start_phase1()
        res = skeleton_discovery_pervar(
            cg=cg_i_cnst,
            ci_test=indep_test,
            alpha=alpha,
            max_combinations=1,
            verbose=verbose,
            show_progress=show_progress,
            return_pvals=return_pvals,
            max_degree=max_degree,
            num_lags=num_lags,
            background_knowledge=background_knowledge,
            include_C=include_C,
            num_c_cols=num_c_cols,
            any_groups=_any_groups,
            rank_hook=None if _abstainer is None else _strengths.hook,
        )
        return res if return_pvals else (res, [])

    cg_skel, pvals_phase1 = _phase1()
    _kn_phase1 = _knowledge_decisions(cg_skel)
    trace_stage(_snap, cg_skel, "skeleton", num_lags)
    _snap = snapshot(cg_skel)
    _strengths.finish(getattr(cg_skel, "parent_strength", {}))
    no_of_inst_var = data.shape[1] // (num_lags + 1)
    c_condition_active = _active
    if c_condition_active:
        # Records list the conditioning set as tested, C included.
        pvals_phase1 = indep_test.rewrite_records(pvals_phase1, active=True)

    # --- Extract parent sets from phase 1 skeleton ---
    # Under a cap, strongest first (phase 1's ranking), so max_conds_py /
    # max_conds_px keep the strongest parents as in PCMCI rather than the
    # lowest node indices. Uncapped lists keep node order, so conditioning-set
    # order (and result.pvals) is unchanged.
    capped = max_conds_py is not None or max_conds_px is not None
    order = getattr(cg_skel, "parent_order", {}) if capped else {}
    lagged_parents = {}
    for j in range(no_of_inst_var):
        nbrs = [p for p in cg_skel.neighbors(j) if p >= no_of_inst_var]
        ranked = [p for p in order.get(j, []) if p in nbrs]
        lagged_parents[j] = ranked + [p for p in nbrs if p not in ranked]

    # --- Extend data to the deep lags for phase 2 conditioning ---
    # MCI reads a deeper array; indep_test.data and its discrete indices are
    # restored afterwards, also on error.
    swap_disc = (
        num_lags > 0 and bool(discrete_cols) and hasattr(indep_test, "discrete_cols")
    )
    try:
        if num_lags > 0:
            indep_test.data = data_ext
            no_of_var_ext = data_ext.shape[1]
            if hasattr(indep_test, "set_lag_structure"):
                indep_test.set_lag_structure(n_vars=df.shape[1], lags=ext_lags)
            if swap_disc:
                from ..ci_tests.stratified_cit import compute_discrete_indices

                # MCI conditions on columns of the deeper array too; their
                # discrete flags must cover it.
                _set_discrete_indices(
                    indep_test,
                    compute_discrete_indices(
                        discrete_cols, df, ext_lags, include_C=False
                    ),
                )
        else:
            no_of_var_ext = data.shape[1]

        # --- Phase 2: MCI re-test ---
        if _abstainer is not None:
            _abstainer.set_context("mci", alpha if alpha_mci is None else alpha_mci)
        mci_result = mci_skeleton(
            cg=cg_skel,
            ci_test=indep_test,
            alpha=alpha if alpha_mci is None else alpha_mci,
            lagged_parents=lagged_parents,
            num_lags=num_lags,
            include_C=include_C,
            num_c_cols=num_c_cols,
            max_conds_py=max_conds_py,
            max_conds_px=max_conds_px,
            verbose=verbose,
            show_progress=show_progress,
            return_pvals=return_pvals,
            no_of_var_ext=no_of_var_ext,
            background_knowledge=background_knowledge,
            legacy_mci_conds=legacy_mci_conds,
            any_groups=_any_groups,
        )
    finally:
        indep_test.data = data
        if num_lags > 0 and hasattr(indep_test, "set_lag_structure"):
            indep_test.set_lag_structure(n_vars=df.shape[1], lags=lags)
        if swap_disc:
            _set_discrete_indices(indep_test, embedded_disc)
    if return_pvals:
        cg_skel_mci, pvals_phase2 = mci_result
    else:
        cg_skel_mci, pvals_phase2 = mci_result, []
    trace_stage(_snap, cg_skel_mci, "mci", num_lags)
    cg_skel_mci.explain_meta = {
        "ci_test": _ci_test_name(indep_test),
        "n_pvals_phase1": len(pvals_phase1),
        "alpha_mci": alpha if alpha_mci is None else alpha_mci,
        "alpha_lv": (alpha / 5 if alpha_lv is None else alpha_lv),
        "pvals_kept": bool(return_pvals),
        **_knowledge_decisions(cg_skel_mci, _kn_phase1),
    }
    if c_condition_active:
        pvals_phase2 = indep_test.rewrite_records(pvals_phase2, active=True)
    # Records hold full answers and reduced-set independences (with the set
    # tested); an abstained query or a reduced-set dependence has none, so
    # the matrix shows NaN (or the tested evidence) there.
    pvals = pvals_phase1 + pvals_phase2
    num_inst_vars = data.shape[1] // (num_lags + 1)
    pvalue_matrix = build_pvalue_matrix(
        pvals, num_inst_vars, num_lags, num_observed=num_inst_vars - num_c_cols
    )
    _knowledge_unsupported = []
    if _any_groups:
        # The kept copy of each "require any" group is required from here on.
        background_knowledge, _knowledge_unsupported = _any_groups.pin(
            cg_skel_mci, background_knowledge
        )

    # --- Lag verification pass (optional) ---
    _lv_stats = None
    if lag_verify:
        if _abstainer is not None:
            _abstainer.set_context(
                "lag_verify", alpha / 5 if alpha_lv is None else alpha_lv
            )
        _snap = snapshot(cg_skel_mci)
        cg_skel_mci, _lv_stats = lag_verification_pass(
            cg_skel_mci,
            indep_test,
            alpha=alpha,
            num_lags=num_lags,
            include_C=include_C,
            num_c_cols=num_c_cols,
            verbose=verbose,
            alpha_lv=alpha_lv,
            background_knowledge=background_knowledge,
        )
        trace_stage(_snap, cg_skel_mci, "lag_verify", num_lags)

    # --- Orientation pipeline (same as CDNOTS) ---
    cg_skel_cnst = c_lag_cnst(
        cg_skel_mci,
        num_lags,
        include_C=include_C,
        num_c_cols=num_c_cols,
        background_knowledge=background_knowledge,
        forbidden_ancestor_pairs=_forb_ancestor_pairs,
    )
    trace_stage(cg_skel_mci, cg_skel_cnst, "constraints", num_lags)

    def _collide(cg, parents):
        if _abstainer is not None:
            _abstainer.set_context("collider", alpha)
        _snap = snapshot(cg)
        out = _majority_collider_step(
            cg,
            indep_test,
            df,
            data,
            lags,
            num_lags,
            discrete_cols,
            parents,
            data_ext=data_ext,
            block_id=block_id,
            priority=priority,
            background_knowledge=background_knowledge,
            alpha=alpha,
            max_conds_py=max_conds_py,
            max_conds_px=max_conds_px,
            majority_gamma=majority_gamma,
            parentless=_c_nodes(cg, num_lags, include_C, num_c_cols),
        )
        return trace_stage(_snap, out, "collider", num_lags)

    cg_sepset = _collide(cg_skel_cnst, lagged_parents)
    state = CdnotsPlusPrefix(
        cg_sepset=cg_sepset,
        data=data,
        pvals=pvals,
        pvalue_matrix=pvalue_matrix,
        lv_stats=_lv_stats,
        df_orig=_df_orig,
        block_id=block_id,
        var_names_orig=_var_names_orig,
        lags=lags,
        num_lags=num_lags,
        include_C=include_C,
        num_c_cols=num_c_cols,
        c_node_names=_c_node_names,
        alpha=alpha,
        priority=priority,
        background_knowledge=background_knowledge,
        forbidden_ancestor_pairs=_forb_ancestor_pairs,
        knowledge=knowledge,
        knowledge_unsupported=_knowledge_unsupported,
        knowledge_plan=_knowledge_plan,
        verbose=verbose,
        orient_margin=orient_margin,
        lag0_orient=lag0_orient,
        lag0_exclude=[
            _var_names_orig.index(c)
            for c in (discrete_cols or [])
            if c in _var_names_orig
        ],
        c_condition=c_condition,
        c_condition_active=c_condition_active,
        c_gate_pvalue=c_gate_pvalue,
        phase3_backend=_phase3_backend(indep_test),
    )
    if _refine:
        # Refine the lagged links on the oriented graph (its lag-0 parents
        # enter the MCI sets), then re-orient from the refined skeleton: an
        # added or removed lagged link can change colliders and Meek, and a
        # changed lag-0 parent can change a refinement test, so repeat until
        # a pass changes nothing.
        from .lag_refine import apply_lag_changes, class_state, restore_class

        n_inst = data.shape[1] // (num_lags + 1)
        cg_ref = cg_skel_cnst
        parents_ref = {j: list(v) for j, v in lagged_parents.items()}
        net = {}  # (cause, effect, lag) -> net change
        first = {}  # (cause, effect, lag) -> action of its first change
        frozen = set()  # links that flipped back: kept at their original state
        original = {}  # (cause, effect, lag) -> its copies before any change
        # (cause, effect, lag) -> its edge_trace stage before any change, put
        # back with the copies so explain_edge reports the discovery decision.
        original_stage = {}
        parent_pos = {}  # (cause, effect, lag) -> its index in parents_ref, or None
        last_p = {}  # (cause, effect, lag) -> p of its latest test
        M0 = np.array(state.pvalue_matrix, dtype=float, copy=True)
        state.discovery_pvalue_matrix = M0
        converged = None  # finished result of the pass that changed nothing
        for _ in range(_REFINE_PASSES):
            tested = {}
            finished = finish_cdnots_plus(state, _report=False)
            changes = _lag_refine_step(
                # modified in place; finished may be returned as converged
                copy_graph(finished.graph),
                indep_test,
                df,
                data,
                lags,
                num_lags,
                discrete_cols,
                include_C,
                num_c_cols,
                background_knowledge,
                _forb_ancestor_pairs,
                knowledge,
                _var_names_orig,
                addback_alpha,
                veto_alpha,
                skip=frozen,
                tested=tested,
                block_id=block_id,
                abstaining=_abstainer is not None,
                abstainer=_abstainer,
            )
            last_p.update(tested)
            cg_new = copy_graph(cg_ref)
            _snap = snapshot(cg_new)
            snap = {}
            for ch in changes:
                key = (ch["cause"], ch["effect"], ch["lag"])
                if key not in original:
                    snap[key] = class_state(cg_new, *key, num_lags)
                    original_stage.setdefault(
                        key,
                        cg_new.edge_trace.get(
                            (ch["cause"] + ch["lag"] * n_inst, ch["effect"])
                        ),
                    )
            changes = apply_lag_changes(cg_new, changes, num_lags)
            trace_stage(_snap, cg_new, "lag_refine", num_lags)
            if not changes:
                converged = finished
                break
            cg_ref = cg_new
            for ch in changes:
                key = (ch["cause"], ch["effect"], ch["lag"])
                if key in snap:
                    original[key] = snap[key]
            for ch in changes:
                key = (ch["cause"], ch["effect"], ch["lag"])
                node = ch["cause"] + ch["lag"] * n_inst
                lst = parents_ref.setdefault(ch["effect"], [])
                if key not in parent_pos:
                    parent_pos[key] = lst.index(node) if node in lst else None
                if node in lst:
                    lst.remove(node)
                if ch["action"] == "added":
                    lst.append(node)
                if key in first and first[key] != ch["action"]:
                    # Back to its original state after an earlier pass changed
                    # it: an oscillation between orientations. Keep the
                    # original and stop testing it.
                    frozen.add(key)
                    net.pop(key, None)
                    restore_class(cg_ref, original[key])
                    tkey = (node, ch["effect"])
                    if original_stage.get(key) is None:
                        cg_ref.edge_trace.pop(tkey, None)
                    else:
                        cg_ref.edge_trace[tkey] = original_stage[key]
                    # Its conditioning-parent entry too: phase 1 can list a
                    # parent that MCI dropped from the graph.
                    if node in lst:
                        lst.remove(node)
                    if parent_pos[key] is not None:
                        lst.insert(parent_pos[key], node)
                else:
                    first.setdefault(key, ch["action"])
                    net[key] = {k: v for k, v in ch.items() if k != "conds"}
            state.cg_sepset = _collide(cg_ref, parents_ref)
        else:
            warnings.warn(
                f"lagged-link refinement still changed links after "
                f"{_REFINE_PASSES} passes; keeping the last one",
                RuntimeWarning,
                stacklevel=2,
            )
        # Net changes carry the p-value of their latest test (on the final
        # orientation once a pass changes nothing); links back at their
        # original state keep the discovery p-value.
        M = M0.copy()
        for key, ch in net.items():
            ch["p"] = last_p.get(key, ch["p"])
            M[key] = ch["p"]
        state.pvalue_matrix = M
        state.lag_refinements = [
            dict(
                ch,
                cause_name=_var_names_orig[ch["cause"]],
                effect_name=_var_names_orig[ch["effect"]],
            )
            for ch in net.values()
        ]
        state.refined_orient_margin = state.orient_margin
        state.refined_lag0_orient = state.lag0_orient
        _attach_impute_info(
            state, _abstainer or indep_test, impute, _mi_kw, _mi_frames, plus=True
        )
        if converged is not None and not return_prefix:
            # Same state as finish_cdnots_plus(state) below except these two
            # fields, so skip the second orientation tail.
            converged.pvalue_matrix = state.pvalue_matrix
            converged.lag_refinements = state.lag_refinements
            converged.impute_info = state.impute_info
            converged.untested_queries = list(state.untested_queries)
            converged.reduced_queries = list(state.reduced_queries or [])
            converged.ci_audit = list(state.ci_audit or [])
            _reconcile_lag_refinements(converged, M0, num_lags)
            _report_ancestral_violations(converged.ancestral_violations)
            # the state's matrix is unmasked: restore the NaN contract
            return converged._mask_pvalues_outside_domain()
    # Every CI test has run (finish_cdnots_plus runs none).
    _attach_impute_info(
        state, _abstainer or indep_test, impute, _mi_kw, _mi_frames, plus=True
    )
    if return_prefix:
        # Caller may evaluate several orientation settings against this one
        # (expensive) collider phase; finish_cdnots_plus(state) with no
        # overrides reproduces the direct call below.
        return state
    return finish_cdnots_plus(state)


@register_algorithm("cdnots+")
@reject_lag_list  # outside: reads the slot from _run_cdnots_plus_impl's signature
@_public_wraps(_run_cdnots_plus_impl)
def run_cdnots_plus(*args, **kwargs):
    # With gaps the CI test is put in strict mode (see cdnots_discovery); give
    # the caller's object back in the mode it came in, whatever happens.
    import inspect

    from ..ci_tests.abstain import enable_strict

    bound = inspect.signature(_run_cdnots_plus_impl).bind_partial(*args, **kwargs)
    test = bound.arguments.get("indep_test")
    prev = bool(getattr(test, "strict_untestable", False))
    try:
        return _run_cdnots_plus_impl(*args, **kwargs)
    finally:
        if test is not None:
            enable_strict(test, prev)


#: Rendering policies for an unoriented (``o-o``) contemporaneous edge.
UNDIRECTED_POLICIES = ("bidirected", "drop")
#: Rendering policies for a conflicting (``x-x``) contemporaneous edge.
CONFLICT_POLICIES = ("drop", "bidirected")


def _resolve_undirected(undirected, keep_undirected):
    """Reconcile the ``undirected=`` string with the legacy boolean.

    ``keep_undirected`` is the original spelling and stays a silent alias --
    ``routed_deconf`` and the experiment harnesses pass it, and they are
    behaving correctly, so there is nothing to warn about.
    """
    if undirected is not None and keep_undirected is not None:
        raise ValueError(
            "pass either undirected= or keep_undirected=, not both "
            f"(got undirected={undirected!r}, keep_undirected={keep_undirected!r})"
        )
    if undirected is None:
        if keep_undirected is None:
            return "bidirected"  # the historical default
        return "bidirected" if keep_undirected else "drop"
    if undirected not in UNDIRECTED_POLICIES:
        raise ValueError(
            f"undirected must be one of {UNDIRECTED_POLICIES}, got {undirected!r}. "
            "For the lossless 'o-o' rendering use cdnots_to_tigramite_marks()."
        )
    return undirected


def _prep_for_conversion(gg, num_lags, include_C, num_c_cols):
    """Shared front half of both converters.

    Returns ``(g, no_of_inst_var, orig)`` where ``g`` is a private copy with
    C edges oriented and ``orig`` is a snapshot of the endpoints *before* any
    policy is applied.
    """
    no_of_var = gg.G.num_vars
    assert no_of_var % (num_lags + 1) == 0
    no_of_inst_var = no_of_var // (num_lags + 1)
    g = copy_graph(gg)

    # c_start: first C column index within a lag slice
    c_start = no_of_inst_var - num_c_cols if include_C else no_of_inst_var

    if include_C:
        # Orient remaining C edges as C -> X (for all C columns)
        for c_col in range(num_c_cols):
            c_idx = c_start + c_col
            for i in range(no_of_inst_var):
                if g.G.graph[c_idx, i] == -1:
                    g.G.graph[c_idx, i] = 0
                    g.G.graph[i, c_idx] = 1

    # Decide from a snapshot of the incoming endpoints. The callers visit
    # both (i, j) and (j, i) and write in place, so reading the live array
    # would let one visit observe what the mirrored visit just wrote -- e.g.
    # the o-o branch writes (1, 1) under undirected="bidirected", which the
    # conflict branch would then mistake for an x-x marker and erase.
    return g, no_of_inst_var, g.G.graph.copy()


def _lagged_marks(orig, no_of_inst_var):
    """Marks of the lagged cells ``[lag-0 node a, lagged node b]``.

    ``marks[a, b]`` describes ``b -> a``. A lagged edge is directed by time
    order, causal-learn ``(1, -1)`` here. The rare other states are decoded,
    not passed through: ``(-1, -1)`` is ``o-o``; ``(1, 1)``, and an arrowhead
    on the earlier node (against time order), are ``x-x``. There is no
    ``<--`` at a lag: the mirrored cell is a different lag relationship.
    """
    o = orig[:no_of_inst_var, no_of_inst_var:]
    r = orig[no_of_inst_var:, :no_of_inst_var].T
    return np.select(
        [(o == 1) & (r != 1), (o == 1) | (r == 1), (o == -1) & (r == -1)],
        ["-->", "x-x", "o-o"],
        default="",
    ).astype("<U3")


def _to_tigramite_layout(arr, no_of_inst_var, num_lags):
    """Reshape a ``(d, d*(num_lags+1))`` matrix to ``(d, d, num_lags+1)``.

    The result is indexed ``[cause, effect, lag]``.
    """
    return np.swapaxes(
        np.swapaxes(
            arr[:no_of_inst_var].reshape(no_of_inst_var, num_lags + 1, no_of_inst_var),
            1,
            2,
        ),
        0,
        1,
    )


def cdnots_to_tigramite_graph(
    gg,
    num_lags=0,
    include_C=True,
    num_c_cols=1,
    keep_undirected=None,
    undirected=None,
    conflict="drop",
):
    """Render a causal-learn CPDAG as a binary ``[cause, effect, lag]`` array.

    Discovery produces a CPDAG; this is a *lossy rendering* of it. A binary
    array cannot express "adjacent but unoriented", so how the CPDAG's
    contemporaneous ``o-o`` and ``x-x`` marks are rendered is a policy choice.
    Use :func:`cdnots_to_tigramite_marks` for the lossless view.

    Parameters
    ----------
    undirected : {"bidirected", "drop"}, optional
        How to render an unoriented contemporaneous edge (causal-learn
        ``(-1, -1)``, tigramite ``o-o``). ``"bidirected"`` writes symmetric
        1s -- adjacency is preserved but the pair scores 1 TP + 1 FP against a
        directed ground truth. ``"drop"`` zeroes both cells, scoring 1 FN.
        Both cost ``SHD = 1``; the choice moves F1 only, in opposite
        directions. Defaults to ``"bidirected"``.
    conflict : {"drop", "bidirected"}, optional
        How to render a conflicting contemporaneous edge (causal-learn
        ``(1, 1)`` from ``priority=1`` conflict marking, tigramite ``x-x``).
        Defaults to ``"drop"``. A C node has no parents, so an arrowhead into
        C (a conflicting C edge, or an ``X -> C``) is a conflict too: under
        ``"drop"`` it renders as ``C -> X``.
    keep_undirected : bool, optional
        Legacy spelling of ``undirected``. ``True`` -> ``"bidirected"``,
        ``False`` -> ``"drop"``. Cannot be combined with ``undirected``.

    Lagged edges are directed by time order and ignore both policies: any
    lagged adjacency, even a (rare) ``o-o`` or ``x-x``, renders as the
    forward link.

    Notes
    -----
    The two CDNOTS entry points render ``o-o`` **differently**, and both
    defaults are deliberate:

    * :func:`run_cdnots` keeps it (``"bidirected"``) -- right when
      contemporaneous structure is real.
    * :func:`run_cdnots_plus` drops it -- right when lag-0 edges are invalid
      or confounded and would otherwise produce a flood of false positives.

    Prefer choosing after the fact via ``CdnotsResult.to_binary()`` rather
    than reaching for this function directly.
    """
    undirected = _resolve_undirected(undirected, keep_undirected)
    if conflict not in CONFLICT_POLICIES:
        raise ValueError(
            f"conflict must be one of {CONFLICT_POLICIES}, got {conflict!r}"
        )

    g, no_of_inst_var, orig = _prep_for_conversion(gg, num_lags, include_C, num_c_cols)

    # Lag-0 block, C columns included: the C edges oriented above are (0, 1)
    # and pass through; a C conflict is handled below.
    for i in range(no_of_inst_var):
        for j in range(no_of_inst_var):
            if i == j:
                continue
            else:
                if orig[i, j] == -1 and orig[j, i] == 1:
                    g.G.graph[i, j] = 0
                    g.G.graph[j, i] = 1
                elif orig[i, j] == 1 and orig[j, i] == -1:
                    g.G.graph[i, j] = 1
                    g.G.graph[j, i] = 0
                elif orig[i, j] == 1 and orig[j, i] == 1:
                    # Conflicting orientation (tigramite 'x-x'), from
                    # priority=1 conflict marking. Dropped by default rather
                    # than emitting two contradictory directed edges.
                    mark = 1 if conflict == "bidirected" else 0
                    g.G.graph[i, j] = mark
                    g.G.graph[j, i] = mark
                elif orig[i, j] == -1 and orig[j, i] == -1:
                    # Unoriented (tigramite 'o-o'): the CPDAG says the two are
                    # adjacent but the orientation is not identified. Note
                    # PCMCI+ *emits and keeps* o-o -- dropping it is this
                    # library's rendering policy, not tigramite's behaviour.
                    mark = 1 if undirected == "bidirected" else 0
                    g.G.graph[i, j] = mark
                    g.G.graph[j, i] = mark

    # The policies are for edges whose direction is not identified. A C edge
    # is C -> X (C has no parents), so an arrowhead into C -- a conflict or an
    # X -> C (e.g. a priority=0 collider overwrite), both x-x in to_marks --
    # under "drop" loses only that arrowhead; "bidirected" shows both.
    if include_C:
        for c in range(no_of_inst_var - num_c_cols, no_of_inst_var):
            for i in range(no_of_inst_var - num_c_cols):
                if orig[c, i] == 1:
                    keep = conflict == "bidirected"
                    g.G.graph[c, i], g.G.graph[i, c] = int(keep), 1

    # A lagged edge's direction is fixed by time order, so any adjacency
    # renders as the forward link, whatever the policies (to_marks keeps a
    # lagged o-o / x-x). Only the cell itself is written: its mirror is a
    # different lag relationship.
    lagged = _lagged_marks(orig, no_of_inst_var)
    g.G.graph[:no_of_inst_var, no_of_inst_var:] = lagged != ""

    # Reshape to (no_of_inst_var, no_of_inst_var, num_lags+1) tigramite format
    # Output includes C columns when include_C=True
    return _to_tigramite_layout(g.G.graph, no_of_inst_var, num_lags)


def cdnots_to_tigramite_marks(gg, num_lags=0, include_C=True, num_c_cols=1):
    """Render a causal-learn CPDAG as a **lossless** tigramite string array.

    Same ``[cause, effect, lag]`` layout as
    :func:`cdnots_to_tigramite_graph`, but dtype ``<U3`` carrying the endpoint
    marks instead of 0/1, so nothing is discarded:

    ==================  ==========  ===================================
    causal-learn        tigramite   meaning
    ==================  ==========  ===================================
    ``(-1, 1)``         ``-->``     directed
    ``(1, -1)``         ``<--``     directed, reversed
    ``(-1, -1)``        ``o-o``     unoriented (Markov equivalent)
    ``(1, 1)``          ``x-x``     conflicting orientation
    ``(0, 0)``          ``""``      no edge
    ==================  ==========  ===================================

    This is the view that makes CDNOTS output comparable to
    ``run_pcmciplus`` mark for mark. It cannot be scored by
    :func:`~causalts.utils.helpers.evaluate_graph` -- use
    :func:`cdnots_to_tigramite_graph` for that -- but it can be plotted
    directly.

    Lags >= 1 are time-ordered, so ``o-o`` and ``x-x`` should not occur
    there; if the underlying graph carries one it is reported rather than
    silently rewritten. An arrowhead that background knowledge rules out --
    on the earlier node of a lagged edge, or into a C node (``include_C``) --
    is reported as ``x-x``; these are the only states whose raw marks are not
    kept.
    """
    _, no_of_inst_var, orig = _prep_for_conversion(gg, num_lags, include_C, num_c_cols)

    # marks[a, b] describes the link b -> a, matching the transpose baked into
    # _to_tigramite_layout (result[cause, effect, lag] == marks[effect, col]).
    # Lag >= 1 is deliberately *not* mirrored -- tigramite only fills
    # graph[i, j, tau] for tau > 0, since the transposed cell means a
    # different lag relationship, not the reverse of this one.
    marks = np.full(orig.shape, "", dtype="<U3")
    marks[:no_of_inst_var, no_of_inst_var:] = _lagged_marks(orig, no_of_inst_var)

    # The whole lag-0 block, C columns included. Contemporaneous marks *are*
    # mirrored in tigramite ("-->" opposite "<--"), and the cases below are
    # transpose-consistent by construction. C edges must be in the block: the
    # C-orientation step in _prep_for_conversion writes (0, 1), not (-1, 1),
    # so a rule keyed only on (-1, 1) would leave them unmirrored.
    blk = (slice(0, no_of_inst_var), slice(0, no_of_inst_var))
    sub = orig[blk]
    sub_t = sub.T
    marks[blk] = np.select(
        [
            (sub == 1) & (sub_t == 1),  # conflicting -- check before "-->"
            (sub == 1) & (sub_t != 1),  # (1, -1) directed, or (1, 0) C edge
            (sub_t == 1) & (sub != 1),  # the mirror of the above
            (sub == -1) & (sub_t == -1),  # unoriented
        ],
        ["x-x", "-->", "<--", "o-o"],
        default="",
    )
    np.fill_diagonal(marks, "")
    if include_C:  # C has no parents: an arrowhead into C is a conflict
        for c in range(no_of_inst_var - num_c_cols, no_of_inst_var):
            for i in range(no_of_inst_var - num_c_cols):
                if orig[c, i] == 1:
                    marks[c, i] = marks[i, c] = "x-x"

    return _to_tigramite_layout(marks, no_of_inst_var, num_lags)


@dataclass
class CdnotsPlusPrefix:
    """Everything :func:`run_cdnots_plus` computes before Meek orientation.

    The expensive part of CDNOTS+ is the skeleton search and, dominantly, the
    majority-rule collider phase in ``uc_sepset`` -- together ~96% of runtime
    at d=40. Neither depends on ``orient_margin``, which only reaches
    :func:`phase_three`. Holding a prefix lets a caller score many margins
    against a single collider phase.

    Get one via ``run_cdnots_plus(..., return_prefix=True)``, then call
    :func:`finish_cdnots_plus` on it repeatedly. Reuse is safe: ``meek`` and
    ``phase_three`` both deepcopy their input, so ``cg_sepset`` is never
    mutated.
    """

    cg_sepset: object
    data: object
    pvals: list
    pvalue_matrix: object
    lv_stats: object
    df_orig: object
    var_names_orig: list
    lags: list
    num_lags: int
    include_C: bool
    num_c_cols: int
    c_node_names: object
    alpha: float
    priority: int
    background_knowledge: object = None
    forbidden_ancestor_pairs: object = None
    knowledge: object = None
    verbose: bool = False
    orient_margin: float = 0.1
    lag0_orient: object = None
    lag0_exclude: list = None
    block_id: object = None
    lag_refinements: object = None
    refined_orient_margin: object = None
    refined_lag0_orient: object = None
    c_condition: str = "selected"
    c_condition_active: bool = False
    c_gate_pvalue: object = None
    discovery_pvalue_matrix: object = None
    knowledge_unsupported: list = None
    knowledge_plan: object = None
    impute_info: object = None
    untested_queries: list = None
    reduced_queries: list = None
    ci_audit: list = None
    phase3_backend: object = None


_UNSET = object()


def finish_cdnots_plus(state, orient_margin=None, lag0_orient=_UNSET, _report=True):
    """Run the orientation tail of CDNOTS+ on a :class:`CdnotsPlusPrefix`.

    Meek rules -> nonstationarity orientation -> (optional) lag-0 orientation
    from non-Gaussianity -> tigramite conversion. The optional step works on a
    copy, so the prefix is reusable. A lagged-link refinement
    (``addback_alpha`` / ``veto_alpha``) is already applied to the prefix by
    :func:`run_cdnots_plus`; this function only reports it.
    :func:`run_cdnots_plus` calls exactly this function, so reusing a prefix
    is bit-identical to calling ``run_cdnots_plus`` directly with the same
    ``orient_margin`` -- there is no second implementation to drift.

    ``orient_margin`` defaults to the value stored on ``state`` (the one passed
    to ``run_cdnots_plus``), so ``finish_cdnots_plus(state)`` reproduces the
    direct call. Pass it to override. ``lag0_orient`` works the same way
    (``None`` turns the step off), so one prefix can be finished with and
    without it.

    A prefix pickled from an older gapped ``lag_list`` run raises
    ``ValueError``: its matrices are indexed by window slot, not lag.
    """
    refuse_slot_indexed(vars(state), "this CdnotsPlusPrefix")
    if orient_margin is None:
        orient_margin = state.orient_margin
    if lag0_orient is _UNSET:
        lag0_orient = state.lag0_orient
    knowledge = state.knowledge
    if (
        "block_id" not in vars(state)
        and knowledge is not None
        and knowledge.has_path_constraints
    ):
        # A prefix pickled before it carried block_id: path knowledge ranks
        # lag copies on shifted raw data, which needs the block boundaries.
        raise ValueError(
            "this prefix predates block_id and carries path knowledge; "
            "recompute it with run_cdnots_plus(..., return_prefix=True)"
        )
    if lag0_orient not in (None, "lingam"):
        raise ValueError(f"lag0_orient must be None or 'lingam', got {lag0_orient!r}")
    refined = state.refined_orient_margin
    if refined is not None and (
        orient_margin != refined or lag0_orient != state.refined_lag0_orient
    ):
        # The lagged-link refinement was decided on the orientation at that
        # margin and lag0_orient; other settings would need it recomputed.
        raise ValueError(
            "this prefix was refined (addback_alpha / veto_alpha) at "
            f"orient_margin={refined}, lag0_orient={state.refined_lag0_orient!r}; run "
            "run_cdnots_plus again for other settings"
        )
    num_lags = state.num_lags
    include_C = state.include_C
    num_c_cols = state.num_c_cols
    data = state.data

    cg_meek = meek(
        state.cg_sepset,
        background_knowledge=state.background_knowledge,
        num_lags=num_lags,
        forbidden_ancestor_pairs=state.forbidden_ancestor_pairs,
    )
    trace_stage(state.cg_sepset, cg_meek, "meek", num_lags)

    if include_C:
        no_of_inst_var_ph3 = data.shape[1] // (num_lags + 1)
        c_start_ph3 = no_of_inst_var_ph3 - num_c_cols
        c_indx_for_phase3 = pd.DataFrame(data[:, c_start_ph3:no_of_inst_var_ph3])
    else:
        c_indx_for_phase3 = None

    cg_obj = phase_three(
        cg_meek,
        data,
        c_indx=c_indx_for_phase3,
        num_lags=num_lags,
        width="median",
        include_C=include_C,
        num_c_cols=num_c_cols,
        orient_margin=orient_margin,
        background_knowledge=state.background_knowledge,
        forbidden_ancestor_pairs=state.forbidden_ancestor_pairs,
        backend=state.phase3_backend,
    )
    trace_stage(cg_meek, cg_obj, "c_node", num_lags)
    knowledge = state.knowledge
    anc_violations = None
    if knowledge is not None and knowledge.has_path_constraints:
        from .ancestral import apply_ancestral_constraints

        _snap = snapshot(cg_obj)

        cg_obj, anc_violations = apply_ancestral_constraints(
            cg_obj,
            knowledge,
            state.var_names_orig,
            num_lags,
            include_C,
            num_c_cols=num_c_cols,
            background_knowledge=state.background_knowledge,
            df=state.df_orig,
            verbose=state.verbose,
            block_id=state.block_id,
        )
        trace_stage(_snap, cg_obj, "ancestral", num_lags)

    lag0_decisions = None
    if lag0_orient == "lingam":
        from .lingam_orient import lingam_orient_lag0

        _before = cg_obj
        cg_obj = copy_graph(cg_obj)
        n_inst = data.shape[1] // (num_lags + 1)
        forb = state.forbidden_ancestor_pairs or ()
        lag0_decisions = lingam_orient_lag0(
            cg_obj,
            data,
            num_lags,
            c_start=n_inst - num_c_cols if include_C else n_inst,
            can_orient=lambda cg, x, y: _can_orient(
                cg, x, y, state.background_knowledge, forb
            ),
            orient=_orient,
            exclude_vars=state.lag0_exclude or (),
        )
        if any(d["oriented"] for d in lag0_decisions):
            # Propagate the new arrowheads (phase three ends with Meek too).
            cg_obj = meek(
                cg_obj,
                background_knowledge=state.background_knowledge,
                num_lags=num_lags,
                forbidden_ancestor_pairs=state.forbidden_ancestor_pairs,
            )
        trace_stage(_before, cg_obj, "lag0_orient", num_lags)

    # CDNOTS+ drops unoriented lag-0 edges, where CDNOTS keeps them. This is
    # deliberate, not an oversight: it suits regimes where contemporaneous
    # edges are invalid or confounded. Score the other way with
    # result.to_binary(undirected="bidirected") -- see the converter docstring.
    cg_tig = cdnots_to_tigramite_graph(
        cg_obj,
        num_lags=num_lags,
        include_C=include_C,
        num_c_cols=num_c_cols,
        undirected="drop",
    )
    result = _build_result(
        cg_obj,
        cg_tig,
        state.pvalue_matrix,
        state.pvals,
        state.df_orig,
        state.var_names_orig,
        include_C,
        state.lv_stats,
        num_lags=num_lags,
        alpha=state.alpha,
        priority=state.priority,
        stable=False,
        num_c_cols=num_c_cols,
        c_node_names=state.c_node_names,
        undirected_policy="drop",
        knowledge_plan=getattr(state, "knowledge_plan", None),
        background_knowledge=state.background_knowledge,
    )
    if lag0_decisions is not None:
        names = state.var_names_orig
        for d in lag0_decisions:
            d["cause_name"] = names[d["cause"]]
            d["effect_name"] = names[d["effect"]]
    result.lag0_orientations = lag0_decisions
    result.lag_refinements = state.lag_refinements
    result.ancestral_violations = anc_violations
    result.knowledge_unsupported = list(
        getattr(state, "knowledge_unsupported", None) or []
    )
    result.knowledge_plan = getattr(state, "knowledge_plan", None)
    _check_cdnots_output(result)
    _report_knowledge_dropped(result)
    _reconcile_lag_refinements(result, state.discovery_pvalue_matrix, num_lags)
    if _report:
        _report_ancestral_violations(anc_violations)
    result.block_id = getattr(state, "block_id", None)
    result.c_condition_active = bool(getattr(state, "c_condition_active", False))
    result.c_gate_pvalue = getattr(state, "c_gate_pvalue", None)
    result.impute_info = getattr(state, "impute_info", None)
    result.untested_queries = list(getattr(state, "untested_queries", None) or [])
    result.reduced_queries = list(getattr(state, "reduced_queries", None) or [])
    result.ci_audit = list(getattr(state, "ci_audit", None) or [])
    result.algorithm = "cdnots+"
    return result._mask_pvalues_outside_domain()


def _reconcile_lag_refinements(result, discovery_pvalue_matrix, num_lags):
    """Drop refinement changes the finished graph does not show.

    Ancestral cleanup runs after the refinement and can remove a link it
    added (or, re-orienting, bring back one it removed). Such a change is not
    in the result, so it leaves ``lag_refinements`` and the link's p-value
    goes back to the discovery one.
    """
    changes = result.lag_refinements
    if not changes:
        return
    g = result.graph.G.graph
    n_inst = g.shape[0] // (num_lags + 1)
    pv = np.array(result.pvalue_matrix, dtype=float, copy=True)
    kept, unknown = [], []
    for ch in changes:
        key = (ch["cause"], ch["effect"], ch["lag"])
        present = g[ch["cause"] + ch["lag"] * n_inst, ch["effect"]] != 0
        if present == (ch["action"] == "added"):
            kept.append(ch)
        elif discovery_pvalue_matrix is not None:
            pv[key] = discovery_pvalue_matrix[key]
        else:
            # A prefix pickled before it kept discovery p-values: the stale
            # refinement p-value must not stay, and the right one is unknown.
            pv[key] = np.nan
            unknown.append(key)
    if unknown:
        warnings.warn(
            f"the discovery p-value of {len(unknown)} link(s) whose refinement the "
            "ancestral cleanup undid is unknown for this older prefix and was set "
            "to NaN; recompute it with run_cdnots_plus(..., return_prefix=True)",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    result.lag_refinements = kept
    result.pvalue_matrix = pv


def _report_ancestral_violations(violations):
    """Warn about path constraints the result does not satisfy."""
    if not violations:
        return
    unmet = [f"required_ancestor{p}" for p in violations.get("required", ())]
    unmet += [
        f"forbidden_ancestor path {a} -> {d}"
        for a, d in violations.get("forbidden", ())
    ]
    ignored = violations.get("ignored", ())
    stacklevel = external_stacklevel()
    if ignored:
        warnings.warn(
            "CausalKnowledge constraint(s) name unknown variables and were "
            "ignored: " + "; ".join(f"{k}({a}, {d})" for k, a, d in ignored),
            UserWarning,
            stacklevel=stacklevel,
        )
    if unmet:
        warnings.warn(
            "CausalKnowledge constraint(s) not satisfied by the result: "
            + "; ".join(unmet)
            + ". See result.ancestral_violations.",
            UserWarning,
            stacklevel=stacklevel,
        )
