# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Multiple-imputation CI testing: one base test per completed copy, then pooled.

A discovery algorithm that is given ``impute="mi"`` draws ``M`` completed copies
of the series (:func:`causalts.imputation.mi_impute`), passes each through its own
lag / C-node embedding, and hands the ``M`` embedded arrays to
:class:`MIPooledCIT`. Every query is then answered on all ``M`` copies and the
answers are combined, so the p-value reflects the imputation uncertainty
instead of treating filled values as observed, which is how a single fill
inflates false positives. The rule is ``impute_kwargs["pooling"]``
(:data:`POOLING_RULES`, checked by :func:`resolve_mi_pool`).

``"rubin"`` (the ``"auto"`` choice): Rubin's rules combine a point estimate
and its sampling variance, so only tests that expose both qualify:

- ``ParCorr``: the Fisher z of the partial correlation, within variance
  ``1/(n-k-3)``, Barnard-Rubin degrees of freedom from the residual df
  ``n-k-2`` of the partial-correlation t-test.
- ``GCM`` and ``PCM``: the mean residual product and its squared (HAC or
  i.i.d.) standard error, from :meth:`~causalts.ci_tests.gcm.GCM.mi_moment`;
  large-sample (normal) reference.

``"d2"`` and ``"licht_rubin"`` (both experimental): rules on the ``M``
per-copy p-values (:func:`pool_pvalues`) for the nonlinear tests in
:data:`P_POOLED_TESTS` (KCI, SplitKCI, RCoT, CMIknn, RAFT, DFCIT, WGCM), which
expose no estimate with a known variance. Neither rule has a validity theorem
for these statistics, and part of the apparent calibration of some tests is a
liberal base test cancelled by conservative pooling. ``"auto"`` picks D2 for
these tests (in RaFT / RCoT discovery simulations D2 was never worse than
Licht-Rubin and gave fewer spurious lag-0 edges; the other five tests have no
discovery-level evidence) and says so: every such wrapper emits an
:class:`ExperimentalMIPoolingWarning` (always shown) and records the resolved
rule in :attr:`MIPooledCIT.pooling`. ``"licht_rubin"`` overrides it. Other
tests raise ``NotImplementedError``.

References
----------
Rubin (1987), *Multiple Imputation for Nonresponse in Surveys*; Barnard & Rubin
(1999), "Small-sample degrees of freedom with multiple imputation", Biometrika
86(4):948-955; Li, Meng, Raghunathan & Rubin (1991), "Significance levels from
repeated p-values with multiply-imputed data", Statistica Sinica 1:65-92;
Licht (2010), *New methods for generating significance levels from
multiply-imputed data*, PhD thesis, University of Bamberg; Eekhout, van de Wiel
& Heymans (2017), BMC Medical Research Methodology 17:129.
"""

import copy
import hashlib
import math
import os
import sys
import warnings

import numpy as np
from scipy import stats

from .cit_test import CIT_Base, CIUntestableError, fresh_untestable, sample_adequate

__all__ = [
    "ExperimentalMIPoolingWarning",
    "MICopyError",
    "MIPooledCIT",
    "POOLING_RULES",
    "P_POOLED_TESTS",
    "mi_pooling_family",
    "pool_pvalues",
    "resolve_mi_pool",
    "rubin_pool",
]


class ExperimentalMIPoolingWarning(UserWarning):
    """An experimental multiple-imputation pooling rule is in use (``"d2"`` or
    ``"licht_rubin"`` for a nonlinear CI test, chosen by ``pooling="auto"`` or
    by name). Shown every time by default (an ``"always"`` filter is added for this
    class), so repeated discovery runs in one session are not silent. The
    filter is appended, so a user's own warning filters take precedence."""


def _always_show(cls):
    """Append an ``"always"`` filter for ``cls`` unless one is present.

    Appended, so any filter a user installs takes precedence; re-added before
    each warning because ``warnings.catch_warnings`` blocks (pytest wraps
    every test in one) drop filters added inside them.
    """
    if not any(f[2] is cls for f in warnings.filters):
        warnings.filterwarnings("always", category=cls, append=True)


_always_show(ExperimentalMIPoolingWarning)

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _user_stacklevel():
    """``stacklevel`` for ``warnings.warn`` called by this module's caller
    that points at the first frame outside the ``causalts`` package."""
    frame = sys._getframe(1)  # the function that will call warnings.warn
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        _PKG_DIR + os.sep
    ):
        frame = frame.f_back
        level += 1
    return level


def rubin_pool(
    estimates, within, df_complete=np.inf, one_sided=False, df_method="barnard_rubin"
):
    """Pool ``M`` estimates of one scalar with Rubin's rules.

    Parameters
    ----------
    estimates : array-like, shape (M,)
        Per-copy point estimates.
    within : float or array-like, shape (M,)
        Within-copy sampling variance: one value for every copy, or one per
        copy (their mean is used).
    df_complete : float
        Complete-data degrees of freedom; ``inf`` for a normal statistic. Used
        by the Barnard-Rubin small-sample adjustment.
    one_sided : bool
        Upper-tail p-value instead of two-sided.
    df_method : {"barnard_rubin", "rubin"}
        ``"barnard_rubin"``: the Barnard & Rubin (1999) degrees of freedom,
        which never exceed ``df_complete``. ``"rubin"``: Rubin's (1987)
        large-sample ``(M-1) / lambda^2``, ignoring ``df_complete``.

    Raises
    ------
    ValueError
        For fewer than 2 estimates, a non-finite estimate, a within variance
        that is not finite and positive, or ``df_complete <= 0``.

    Returns
    -------
    tuple
        ``(pooled estimate, p-value, fraction of missing information)``. The
        fraction of missing information is Rubin's finite-df
        ``(r + 2/(df+3)) / (1 + r)`` with ``r`` the relative increase in
        variance; 0 when the copies agree.
    """
    if df_method not in ("barnard_rubin", "rubin"):
        raise ValueError(
            f"df_method must be 'barnard_rubin' or 'rubin', got {df_method!r}"
        )
    q = np.asarray(estimates, dtype=float).ravel()
    M = len(q)
    if M < 2:
        raise ValueError(f"rubin_pool needs at least 2 estimates, got {M}")
    if not np.isfinite(q).all():
        raise ValueError(f"rubin_pool: estimates must be finite, got {q.tolist()}")
    w = np.asarray(within, dtype=float).ravel()
    if w.size not in (1, M):
        raise ValueError(
            f"rubin_pool: within must be one value or one per estimate ({M}), "
            f"got {w.size}"
        )
    if not (np.isfinite(w).all() and (w > 0).all()):
        raise ValueError(
            "rubin_pool: within-imputation variances must be finite and > 0, "
            f"got {w.tolist()}"
        )
    df_complete = float(df_complete)
    if np.isnan(df_complete) or df_complete <= 0:
        raise ValueError(
            f"rubin_pool: df_complete must be > 0 (or inf), got {df_complete!r}"
        )
    q_bar = float(q.mean())
    U = float(w.mean())
    B = float(q.var(ddof=1)) if M > 1 else 0.0
    total = U + (1.0 + 1.0 / M) * B
    t = q_bar / np.sqrt(total)
    if B > 0:
        lam = (1.0 + 1.0 / M) * B / total
        df_old = (M - 1) / lam**2
        if df_method == "barnard_rubin" and np.isfinite(df_complete):
            df_obs = (df_complete + 1) / (df_complete + 3) * df_complete * (1 - lam)
            df = 1.0 / (1.0 / df_old + 1.0 / df_obs)
        else:
            df = df_old
        r = (1.0 + 1.0 / M) * B / U if U > 0 else np.inf
        fmi = 1.0 if not np.isfinite(r) else (r + 2.0 / (df + 3.0)) / (1.0 + r)
    else:
        fmi = 0.0
        df = df_complete if df_method == "barnard_rubin" else np.inf
    if one_sided:
        p = stats.t.sf(t, df) if np.isfinite(df) else stats.norm.sf(t)
    else:
        p = 2 * (stats.t.sf(abs(t), df) if np.isfinite(df) else stats.norm.sf(abs(t)))
    return q_bar, float(min(max(p, 0.0), 1.0)), float(min(fmi, 1.0))


def mi_pooling_family(test):
    """Rubin pooling rule for ``test``: ``"fisher_z"`` or ``"moment"``.

    Raises ``NotImplementedError`` for a test without a valid Rubin analogue
    (see :func:`resolve_mi_pool` for the p-value rules).
    """
    from .gcm import GCM
    from .parcorr import ParCorr
    from .pcm import PCM

    if isinstance(test, ParCorr):
        return "fisher_z"
    if isinstance(test, (GCM, PCM)):
        return "moment"
    raise NotImplementedError(
        f"Rubin pooling is not available for {type(test).__name__}: it needs a "
        "point estimate and its sampling variance, which only ParCorr "
        "(Fisher z), GCM and PCM (mean residual product) expose."
    )


#: Values of ``pooling`` (``impute_kwargs["pooling"]``).
POOLING_RULES = ("auto", "rubin", "d2", "licht_rubin")

#: Test classes whose p-values may be pooled (``"d2"`` / ``"licht_rubin"``):
#: the ones the MINL calibration study ran, and ``CMIknn`` (registry name
#: ``"cmiknn"``), whose shuffle test is tigramite CMIknn's, the same p-value per
#: seed on CPU. Exact class names only, so a subclass that computes its p-values
#: differently (e.g. the discrete-aware ``CMIknnMixed``) is not accepted
#: unchecked.
P_POOLED_TESTS = (
    "KCI",
    "SplitKCI",
    "RCoT",
    "CMIknn",
    "RAFTCI",
    "DFCIT",
    "WGCM",
)


def resolve_mi_pool(test, pooling="auto"):
    """The pooling rule :class:`MIPooledCIT` applies to ``test``.

    ``"auto"`` gives ``"rubin"`` for ``ParCorr``, ``GCM`` and ``PCM``, and
    the experimental ``"d2"`` for ``KCI``, ``SplitKCI``, ``RCoT``,
    ``CMIknn``, ``RAFTCI``, ``DFCIT`` and ``WGCM`` (which
    can also take the experimental ``"licht_rubin"``); :class:`MIPooledCIT` warns with
    :class:`ExperimentalMIPoolingWarning` whenever a p-value rule is used. A
    pooled p-value is only as calibrated as the imputation model, see
    :func:`causalts.imputation.mi_impute`. Rubin-capable tests keep Rubin's
    rules: asking them for a p-value rule raises ``ValueError``, as does
    asking a nonlinear test for ``"rubin"``. Other tests raise
    ``NotImplementedError``: their pooled size has not been checked.
    """
    if pooling not in POOLING_RULES:
        raise ValueError(
            f"impute='mi': pooling must be one of {POOLING_RULES}, got {pooling!r}"
        )
    name = type(test).__name__
    try:
        mi_pooling_family(test)
        rubin_ok = True
    except NotImplementedError:
        rubin_ok = False
    if rubin_ok:
        if pooling not in ("auto", "rubin"):
            raise ValueError(
                f"impute='mi': {name} is pooled with Rubin's rules (pooling='auto' "
                f"or 'rubin'), not {pooling!r}"
            )
        return "rubin"
    # causal-ts classes only: tigramite has a CMIknn too, with another null
    module = type(test).__module__ or ""
    if name not in P_POOLED_TESTS or not module.startswith("causalts."):
        raise NotImplementedError(
            f"impute='mi' is not supported with {name}: its pooled size has not "
            "been checked. Supported: ParCorr, GCM, PCM (Rubin's rules), and "
            f"{', '.join(P_POOLED_TESTS)} (pooling='d2' or 'licht_rubin', "
            "experimental). Use one of those, or per-test complete case "
            "(impute=None, or impute='pairwise_complete' for PCMCI/PCMCI+)."
        )
    if pooling == "rubin":
        raise ValueError(
            f"impute='mi': {name} has no Rubin pooling rule (no estimate with a "
            "known variance); its p-values are pooled with pooling='d2' (the "
            "'auto' choice) or 'licht_rubin'"
        )
    return "d2" if pooling == "auto" else pooling


def pool_pvalues(pvalues, rule):
    """Combine ``M`` per-copy p-values of one hypothesis into one p-value.

    Parameters
    ----------
    pvalues : array-like, shape (M,)
        Per-copy p-values in ``[0, 1]``.
    rule : {"licht_rubin", "d2"}
        ``"licht_rubin"``: ``z_k = Phi^-1(1 - p_k)``, pooled with Rubin's rules
        (within variance 1, ``t`` reference with ``(M-1)/lambda^2`` degrees of
        freedom), upper-tail p-value (Licht 2010). Licht derives it for
        one-sided tests; the nonlinear CI tests are one-sided in that sense
        (they reject for large values of a nonnegative statistic).
        ``"d2"``: Li, Meng, Raghunathan & Rubin (1991) on ``d_k =
        chi2_1^-1(1 - p_k)``, the 1-df chi-square equivalent of each p-value,
        against ``F(1, nu)``. Neither rule has a validity theorem for the
        nonlinear CI tests (Licht shows his rule can fail for chi-square-type
        statistics; D2 assumes a chi-square statistic with known df); both are
        experimental and were checked only by simulation.

    Notes
    -----
    Every rule returns ``p`` itself when all ``p_k`` equal ``p``. An exact 0
    alongside positive p-values is treated as "below resolution" and floored at
    ``min(smallest positive p_k, 1e-3)`` before pooling; an exact 1 alongside
    smaller values is capped at ``max(largest p_k < 1, 1 - 1e-3)``.
    """
    if rule not in ("licht_rubin", "d2"):
        raise ValueError(f"unknown p-value pooling rule {rule!r}")
    raw = np.asarray(pvalues, dtype=float).ravel()
    if raw.size < 2:
        raise ValueError(f"pool_pvalues needs at least 2 p-values, got {raw.size}")
    if not np.all(np.isfinite(raw) & (raw >= 0.0) & (raw <= 1.0)):
        raise ValueError(
            f"pool_pvalues: p-values must be finite and in [0, 1], got {raw.tolist()}"
        )
    floored = raw.copy()
    if (floored == 0).any() and (floored > 0).any():
        # An exact 0 (a finite permutation null, e.g. CMIknn's shuffle test, or
        # an underflowed tail) means "below the test's resolution". Mapped to the
        # smallest float it would be an outlier that inflates the between-copy
        # spread, so copies that all reject could pool to a non-rejection.
        floored[floored == 0] = min(floored[floored > 0].min(), 1e-3)
    if (floored == 1).any() and (floored < 1).any():
        # Symmetric: an exact 1 (e.g. a shuffle null that never falls below the
        # statistic) would map to z ~ -8 under licht_rubin and inflate the spread.
        floored[floored == 1] = max(floored[floored < 1].max(), 1.0 - 1e-3)
    # Identity check before any transform, so it does not depend on input order.
    if np.all(floored == floored[0]):
        return float(floored[0])
    # Keep every representable positive p-value: a coarser floor (e.g. 1e-15)
    # changes the between-copy spread and can flip decisions. Only the exact
    # endpoints are moved off 0 and 1, where the z / chi-square transforms are
    # infinite.
    p = np.clip(floored, np.finfo(float).tiny, np.nextafter(1.0, 0.0))
    M = len(p)
    if rule == "licht_rubin":
        _, out, _ = rubin_pool(stats.norm.isf(p), 1.0, one_sided=True)
        return out
    if rule == "d2":
        d = stats.chi2.isf(p, 1)
        r = (1.0 + 1.0 / M) * float(np.var(np.sqrt(d), ddof=1))
        D2 = (d.mean() - (M + 1.0) / (M - 1.0) * r) / (1.0 + r)
        if D2 <= 0:
            return 1.0
        # k=1, so k^(-3/M) = 1; nu -> inf as the copies agree (r -> 0)
        nu = (M - 1.0) * (1.0 + 1.0 / r) ** 2 if r > 0 else np.inf
        # F(1, nu) tail as the two-sided t(nu) tail of sqrt(D2): scipy's F
        # survival function breaks down for nu above about 1e12
        return float(min(1.0, 2.0 * stats.t.sf(math.sqrt(D2), nu)))
    raise ValueError(f"unknown p-value pooling rule {rule!r}")


class MICopyError(RuntimeError):
    """A per-copy CI test failed, or returned an invalid answer, inside
    :class:`MIPooledCIT`. The message names the query, the copy, the test
    class and the data shape; the original exception is ``__cause__``."""


def _fingerprint(arrays):
    h = hashlib.blake2b(digest_size=8)
    for a in arrays:
        a = np.ascontiguousarray(a, dtype=float)
        h.update(repr(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


class MIPooledCIT(CIT_Base):
    """Run a CI test on ``M`` imputed copies and pool the answers.

    Parameters
    ----------
    base_test : CIT_Base
        The test to pool. Deep-copied ``M`` times; the original is not
        modified. Must be a test :func:`resolve_mi_pool` accepts for ``pooling``.
    m : int
        Number of imputed copies.
    seed : int
        Imputation seed; recorded in the cache key and ``param_hash``.
    pooling : str
        One of :data:`POOLING_RULES`, resolved by :func:`resolve_mi_pool`:
        ``"auto"`` / ``"rubin"`` for ``ParCorr``, ``GCM``, ``PCM``;
        ``"auto"`` (D2) / ``"d2"`` / ``"licht_rubin"`` (experimental, with an
        :class:`ExperimentalMIPoolingWarning`) for the nonlinear tests in
        :data:`P_POOLED_TESTS`. The resolved rule is :attr:`pooling`; its
        record name (``"rubin_fisher_z"``, ``"rubin_moment"``, ``"d2"``,
        ``"licht_rubin"``) is :attr:`pooling_name`. For RCoT and CMIknn
        ``M=20`` gave more power than 10.

    Notes
    -----
    Data are assigned with :meth:`set_mi_data`, never ``.data = ...``: the
    algorithm must build each copy with its own embedding, and a bare
    assignment would leave the copies out of step with the observed array.
    An algorithm that tests on more than one embedding (CDNOTS+ deepens the
    lag window for MCI) registers the others with :meth:`add_mi_data`; then
    ``.data = observed`` with one of the registered observed arrays switches
    to its copies, and any other array still raises.

    Pooling. When the ``M`` answers are identical (complete data, or no imputed
    cell in the tested columns) the result of copy 0 is returned unchanged, so
    the wrapper reproduces the base test exactly. For ``GCM`` / ``PCM`` the
    answers must agree in the estimate and its variance as well as in
    ``(p, stat)``: equal statistics do not imply equal moments. Otherwise
    with Rubin's rules ``ParCorr`` is pooled on Fisher z (within variance
    ``1/(n-k-3)``, Barnard-Rubin degrees
    of freedom from the residual df ``n-k-2``), and ``GCM`` / ``PCM`` on their
    mean residual product with its per-copy squared standard error (normal
    reference; ``PCM``'s ``one_sided`` is honoured). With a p-value rule the
    pooled p-value is :func:`pool_pvalues` of the copies' p-values and the
    returned statistic is the mean of their statistics.

    Untestable queries. Every copy must give a valid answer; survivors are
    never pooled, since which copies fail depends on the imputed values. A
    query is untestable when it fails the shared sample-adequacy rule
    (:func:`~causalts.ci_tests.cit_test.sample_adequate` on the embedded rows
    and the conditioning-set size) or when any copy's base test, which runs
    in strict mode, raises
    :class:`~causalts.ci_tests.cit_test.CIUntestableError`. The wrapper then
    raises ``CIUntestableError`` itself (cached, so a repeat raises again
    without recomputing) and counts the query once in :attr:`n_untestable`
    and :attr:`untestable_counts`; the discovery engine decides what to do
    (see :class:`~causalts.ci_tests.abstain.AbstainingCIT`).

    Invalid answers. Every copy's p-value must be finite and in ``[0, 1]``
    and its statistic finite; for ``GCM`` / ``PCM`` the estimate must be
    finite and the variance finite and positive (a zero variance is a
    numerical failure, so untestable). Anything else, and any exception other
    than ``CIUntestableError``, is re-raised as :class:`MICopyError` naming
    the query, the copy, the test class and the data shape. The pooled
    p-value is never NaN.

    The fraction of missing information of the last query is in
    :attr:`last_fmi` (``None`` when nothing was pooled). It is cached with the
    answer, so a repeated query restores its own value.
    """

    def __init__(self, base_test, m, seed=0, pooling="auto"):
        self.pooling = resolve_mi_pool(base_test, pooling)
        self.family = mi_pooling_family(base_test) if self.pooling == "rubin" else "p"
        if not _is_int(m) or m < 2:
            raise ValueError(f"MIPooledCIT: m must be an integer >= 2, got {m!r}")
        if self.pooling != "rubin":
            how = "pooling='auto' chose" if pooling == "auto" else "pooling uses"
            _always_show(ExperimentalMIPoolingWarning)
            warnings.warn(
                f"impute='mi' with {type(base_test).__name__}: {how} "
                f"{self.pooling!r}, an experimental rule on the {m} per-copy "
                "p-values with no validity result for this test. It is "
                "calibrated only where the imputation model fits (nonlinear "
                "value-dependent gaps can over-reject); evidence covers RaFT / "
                "RCoT discovery simulations only. Pass pooling='licht_rubin' "
                "for a sensitivity check; per-test complete case (impute=None, "
                "or 'pairwise_complete' for PCMCI/PCMCI+) needs no imputation "
                "model.",
                ExperimentalMIPoolingWarning,
                stacklevel=_user_stacklevel(),
            )
        if not _is_int(seed):
            raise ValueError(f"MIPooledCIT: seed must be an integer, got {seed!r}")
        self._data = None
        self._sets = []  # [(observed, copies, tag)], see add_mi_data
        self._active = None
        super().__init__(data=None, method=f"mi_{base_test.method}", seed=seed)
        self.m = int(m)
        self.mi_seed = int(seed)
        self._one_sided = bool(getattr(base_test, "one_sided", False))
        self._min_samples = getattr(base_test, "_min_samples", 30)
        self._bases = [self._clone(base_test) for _ in range(self.m)]
        self.param_hash = None
        self._data_tag = None
        self._lag_tag = ""
        self.last_fmi = None
        self.n_untestable = 0
        self.untestable_counts = {}
        self._fmi_cache = {}

    @staticmethod
    def _clone(test):
        clone = copy.deepcopy(test)
        clone.pvalue_cache = {}
        clone.pvalue_local = {}
        clone.cache_dir = None
        clone.cache_file = None
        clone._cache_buffer = []
        # Strict: an untestable copy raises instead of answering (1, 0).
        if hasattr(clone, "set_strict_untestable"):
            clone.set_strict_untestable(True)
        else:
            clone.strict_untestable = True
        return clone

    @property
    def data(self):
        """The observed (possibly NaN) array last given to :meth:`set_mi_data`."""
        return self._data

    @data.setter
    def data(self, d):
        if d is None and self._data is None:
            return  # CIT_Base.__init__
        if d is not None:
            arr = np.asarray(d, dtype=float)
            for i, (obs, _copies, _tag) in enumerate(self._sets):
                if arr is obs or (
                    arr.shape == obs.shape and np.array_equal(arr, obs, equal_nan=True)
                ):
                    if i != self._active:
                        self._activate(i)
                    return
        raise AttributeError(
            "MIPooledCIT data must be set with set_mi_data(observed, copies) so "
            "that every imputed copy goes through the same embedding (or be one "
            "of the observed arrays registered with add_mi_data)"
        )

    @property
    def pooling_name(self):
        """The resolved rule as recorded in ``impute_info``."""
        if self.pooling == "rubin":
            return {"fisher_z": "rubin_fisher_z", "moment": "rubin_moment"}[self.family]
        return self.pooling

    @property
    def bases(self):
        """The ``M`` per-copy base tests (read-only use)."""
        return list(self._bases)

    def _refresh_hash(self):
        if self._data_tag is not None:
            self.param_hash = (
                f"mi-{self.family}-{self.pooling}-M{self.m}-s{self.mi_seed}-strict-"
                f"{self._data_tag}{self._lag_tag}"
            )

    def set_mi_data(self, observed, copies):
        """Assign the observed array and its ``M`` completed counterparts.

        ``copies[k]`` must be the same embedding of imputed copy ``k`` that
        ``observed`` is of the data with gaps: same shape, and equal wherever
        ``observed`` is not NaN. Forgets any :meth:`add_mi_data` embeddings.
        """
        entry = self._checked(observed, copies)
        self._sets = [entry]
        self._active = None
        self._activate(0)

    def add_mi_data(self, observed, copies):
        """Register another embedding of the same imputed copies.

        Checked as in :meth:`set_mi_data` but not made active: assigning
        ``.data = observed`` later switches to it, and assigning the first
        observed array switches back. Each embedding has its own cache key,
        so answers are never shared between them.
        """
        if not self._sets:
            raise ValueError("call set_mi_data() before add_mi_data()")
        self._sets.append(self._checked(observed, copies))

    def _checked(self, observed, copies):
        """``(observed, copies, tag)`` after validating the pair."""
        if len(copies) != self.m:
            raise ValueError(f"expected {self.m} imputed copies, got {len(copies)}")
        observed = np.asarray(observed, dtype=float)
        if np.isinf(observed).any():
            raise ValueError("the observed array contains infinite values")
        obs = ~np.isnan(observed)
        out = []
        for c in copies:
            c = np.asarray(c, dtype=float)
            if c.shape != observed.shape:
                raise ValueError(
                    f"imputed copy shape {c.shape} != observed shape {observed.shape}"
                )
            if not np.isfinite(c).all():
                raise ValueError("an imputed copy contains NaN or infinite values")
            if not np.array_equal(c[obs], observed[obs]):
                raise ValueError(
                    "an imputed copy differs from the observed data at an "
                    "observed cell: the copies and the observed array were not "
                    "built by the same embedding"
                )
            out.append(np.ascontiguousarray(c, dtype=float))
        return observed, out, _fingerprint(copies)

    def _activate(self, i):
        """Point the observed array and every base test at embedding ``i``."""
        observed, copies, tag = self._sets[i]
        self._active = i
        self._data = observed
        self.sample_size, self.num_features = observed.shape
        self._has_nan = bool(np.isnan(observed).any())
        for base, c in zip(self._bases, copies):
            base.data = c
            # A ParCorr built on the data with gaps turned batching off;
            # the completed copies have none, so honour the original request.
            if getattr(base, "batching_requested", False):
                base.enable_batching = True
        self._data_tag = tag
        self._refresh_hash()

    def set_lag_structure(self, n_vars, lags):
        """Forward the lag layout to every base test (GCM / PCM size their
        embargo from it). The layout is part of the cache key, so answers
        cached under another layout are not reused."""
        for base in self._bases:
            if hasattr(base, "set_lag_structure"):
                base.set_lag_structure(n_vars=n_vars, lags=lags)
        lags = None if lags is None else [int(v) for v in lags]
        self._lag_tag = f"-lag{n_vars}:{lags}"
        self._refresh_hash()

    def _key(self, X, Y, condition_set):
        def norm(v):
            if isinstance(v, (int, np.integer)):
                return int(v)
            return tuple(int(i) for i in v)

        z = () if condition_set is None else tuple(sorted(norm(condition_set)))
        return (norm(X), norm(Y), z)

    def _run_base(self, base, X, Y, condition_set):
        """One copy's answer: ``(p, stat)`` or ``(p, stat, estimate, variance)``."""
        if self.family == "moment":
            return base.mi_moment(X, Y, condition_set)
        return base(X, Y, condition_set)

    def _context(self, k, X, Y, condition_set):
        return (
            f"query X={X!r}, Y={Y!r}, Z={condition_set!r}, copy {k} of {self.m}, "
            f"test {type(self._bases[k]).__name__}, data shape "
            f"{None if self._data is None else self._data.shape}"
        )

    def _adequacy(self, condition_set):
        """``CIUntestableError`` if the embedded rows fail the shared rule."""
        k = 0 if condition_set is None else len(condition_set)
        n = self.sample_size
        if sample_adequate(n, self._min_samples, k):
            return None
        return CIUntestableError(
            "insufficient_samples",
            f"MIPooledCIT: {n} embedded rows for a query with {k} conditioning "
            f"variable(s) (need {max(int(self._min_samples), k + 4)})",
            n,
        )

    def _validate(self, k, r, X, Y, condition_set):
        """Raise for an invalid per-copy answer; return it as floats."""

        def bad(what):
            return MICopyError(
                f"MIPooledCIT: {what} ({self._context(k, X, Y, condition_set)})"
            )

        p, stat = float(r[0]), float(r[1])
        if not (np.isfinite(p) and 0.0 <= p <= 1.0):
            raise bad(f"p-value {r[0]!r} is not a finite number in [0, 1]")
        # p-value rules pool only p; a test may report +inf for a perfect fit
        # (RAFTCI does), which the reported mean statistic carries through.
        if not (np.isfinite(stat) or (self.family == "p" and stat == np.inf)):
            raise bad(f"statistic {r[1]!r} is not finite")
        if self.family != "moment":
            return p, stat
        est, var = r[2], r[3]
        if est is None or var is None:
            raise bad("mi_moment returned no estimate / variance")
        est, var = float(est), float(var)
        if not np.isfinite(est):
            raise bad(f"estimate {est!r} is not finite")
        if not np.isfinite(var) or var < 0:
            raise bad(f"variance {var!r} is not finite and >= 0")
        if var == 0:
            raise CIUntestableError(
                "numerical_failure",
                f"zero within-copy variance ({self._context(k, X, Y, condition_set)})",
            )
        return p, stat, est, var

    def _collect(self, answers, X, Y, condition_set):
        """Validated per-copy answers, or a ``CIUntestableError``.

        ``answers[k]`` is copy ``k``'s result or the exception it raised.
        """
        # Every copy is checked before an untestable status is returned, so an
        # unexpected failure (raised, or an invalid answer) wins over an
        # untestable copy whatever the order of the copies.
        out, untestable = [], None
        for k, r in enumerate(answers):
            if isinstance(r, BaseException) and not isinstance(r, CIUntestableError):
                raise MICopyError(
                    f"MIPooledCIT: base test raised {type(r).__name__}: {r} "
                    f"({self._context(k, X, Y, condition_set)})"
                ) from r
            if isinstance(r, CIUntestableError):
                if untestable is None:
                    untestable = CIUntestableError(
                        r.reason, f"copy {k}: {r.detail or r.reason}", r.n_rows
                    )
                continue
            try:
                out.append(self._validate(k, r, X, Y, condition_set))
            except CIUntestableError as err:
                if untestable is None:
                    untestable = fresh_untestable(err)  # no traceback in the cache
        return out if untestable is None else untestable

    def _answer(self, base, X, Y, condition_set):
        try:
            return self._run_base(base, X, Y, condition_set)
        except Exception as err:  # classified in _collect
            return err

    def _count_untestable(self, err):
        self.n_untestable += 1
        self.untestable_counts[err.reason] = (
            self.untestable_counts.get(err.reason, 0) + 1
        )

    def _store(self, ck, res):
        """Cache a result (or an untestable status) and update counters."""
        if isinstance(res, CIUntestableError):
            self._count_untestable(res)
            self.last_fmi = None
        self.pvalue_cache[ck] = res
        self._fmi_cache[ck] = self.last_fmi

    def _from_cache(self, ck):
        res = self.pvalue_cache[ck]
        self.last_fmi = self._fmi_cache.get(ck)
        return res

    def __call__(self, X, Y, condition_set=None):
        if self.param_hash is None:
            raise ValueError("Data not set. Call set_mi_data() before testing.")
        self.n_tests += 1
        if isinstance(condition_set, (int, np.integer)):
            condition_set = [int(condition_set)]
        elif condition_set is not None:
            condition_set = [int(c) for c in condition_set]
        ck = (self._key(X, Y, condition_set), self.param_hash)
        if ck in self.pvalue_cache:
            res = self._from_cache(ck)
        else:
            self.n_actual_tests += 1
            res = self._adequacy(condition_set)
            if res is None:
                answers = [self._answer(b, X, Y, condition_set) for b in self._bases]
                res = self._finish(answers, X, Y, condition_set)
            self._store(ck, res)
        if isinstance(res, CIUntestableError):
            # a fresh instance: raising the cached one would attach (and keep
            # alive) this call's traceback and its imputed copies
            raise fresh_untestable(res)
        return res

    def _finish(self, answers, X, Y, condition_set):
        got = self._collect(answers, X, Y, condition_set)
        if isinstance(got, CIUntestableError):
            return got
        return self._pool(got, condition_set)

    def _pool(self, results, condition_set):
        """Pool validated per-copy answers (all ``m`` of them)."""
        # Identical copies: return copy 0 unchanged. For the moment family the
        # whole (p, stat, estimate, variance) tuple must agree, since one
        # statistic can come from different (estimate, variance) pairs.
        first = tuple(results[0])
        if all(tuple(r) == first for r in results[1:]):
            self.last_fmi = 0.0
            return first[0], first[1]
        if self.family == "p":
            self.last_fmi = None
            p = pool_pvalues([r[0] for r in results], self.pooling)
            return p, float(np.mean([r[1] for r in results]))
        if self.family == "fisher_z":
            stat = np.array([r[1] for r in results])
            k = 0 if condition_set is None else len(condition_set)
            n = self.sample_size  # n - k - 3 >= 1 by the adequacy rule
            z = np.arctanh(np.clip(stat, -1 + 1e-15, 1 - 1e-15))
            zbar, p, fmi = rubin_pool(z, 1.0 / (n - k - 3), df_complete=n - k - 2)
            self.last_fmi = fmi
            return p, float(np.tanh(zbar))
        est = np.array([r[2] for r in results])
        var = np.array([r[3] for r in results])
        qbar, p, fmi = rubin_pool(est, var, one_sided=self._one_sided)
        self.last_fmi = fmi
        # The reported statistic is the pooled estimate over its total
        # standard error, the scale of the base test's own statistic.
        B = float(est.var(ddof=1))
        total = float(var.mean()) + (1.0 + 1.0 / len(est)) * B
        return p, float(qbar / np.sqrt(total))

    #: The skeleton search may use :meth:`batch_test`.
    enable_batching = True

    def batch_test(self, tests, max_batch_size=2048):
        """Pooled answers for many queries; each base test runs its own batch.

        Raises :class:`~causalts.ci_tests.cit_test.CIUntestableError` if any
        query is untestable (after answering and caching all of them); use
        :meth:`batch_test_status` to get per-query statuses instead.
        Afterwards :attr:`last_fmi` belongs to the last query in ``tests``.
        """
        out = self.batch_test_status(tests, max_batch_size)
        for r in out:
            if isinstance(r, CIUntestableError):
                raise fresh_untestable(r)
        return out

    def batch_test_status(self, tests, max_batch_size=2048):
        """As :meth:`batch_test`, but an untestable query's entry is its
        ``CIUntestableError`` instead of a ``(p, stat)`` pair."""
        if self.param_hash is None:
            raise ValueError("Data not set. Call set_mi_data() before testing.")
        out = [None] * len(tests)
        todo = {}
        ck = None
        for i, (X, Y, cond) in enumerate(tests):
            cond = [] if cond is None else [int(c) for c in cond]
            self.n_tests += 1
            ck = (self._key(X, Y, cond), self.param_hash)
            if ck in self.pvalue_cache:
                out[i] = fresh_untestable(self.pvalue_cache[ck])  # not the cached one
            else:
                todo.setdefault(ck, (X, Y, cond, []))[3].append(i)
        last_ck = ck
        if todo:
            ready = {}
            queries = []
            for ck, (X, Y, cond, _idx) in todo.items():
                err = self._adequacy(cond)
                if err is not None:
                    ready[ck] = (err, None)
                else:
                    queries.append((ck, X, Y, cond))
            per_base = [
                self._base_batch(b, queries, max_batch_size) for b in self._bases
            ]
            for j, (ck, X, Y, cond) in enumerate(queries):
                res = self._finish([pb[j] for pb in per_base], X, Y, cond)
                ready[ck] = (res, self.last_fmi)
            for ck, (_x, _y, _c, idx) in todo.items():
                self.n_actual_tests += 1
                res, self.last_fmi = ready[ck]
                self._store(ck, res)
                for i in idx:
                    out[i] = fresh_untestable(res)
        if last_ck is not None:
            self.last_fmi = self._fmi_cache.get(last_ck)
        return out

    def _base_batch(self, base, queries, max_batch_size=2048):
        """One copy's answers to ``queries`` (``(ck, X, Y, cond)``); an entry
        is the exception the query raised, if any."""
        if (
            queries
            and self.family != "moment"
            and hasattr(base, "batch_test")
            and getattr(base, "enable_batching", True)
        ):
            try:
                # batch_test may rewrite its list in place; give each its own.
                return base.batch_test(
                    [(x, y, list(z)) for _ck, x, y, z in queries],
                    max_batch_size=max_batch_size,
                )
            except Exception:
                # One bad query fails the whole batch: answer one by one, so
                # an untestable query gets its status and any other failure
                # is re-raised by _collect with the query and copy context.
                pass
        return [self._answer(base, x, y, list(z)) for _ck, x, y, z in queries]
