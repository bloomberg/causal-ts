# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import json
import math
import os
import shlex
import sys
import time as _time
import warnings
from datetime import datetime

import click
import numpy as np
import pandas as pd
from click.core import ParameterSource

from .ci_tests import create_ci_test, list_ci_tests, resolve_ci_test


def _use_agg():
    """Select the non-interactive Agg backend before any command plots.

    matplotlib is not imported for ``--help``: if it is not loaded yet,
    ``MPLBACKEND`` makes it start on Agg when a command first imports it.
    """
    if "matplotlib" in sys.modules:
        sys.modules["matplotlib"].use("Agg")
    else:
        os.environ["MPLBACKEND"] = "Agg"


CI_TEST_CHOICES = list_ci_tests()
# Former CI-test names: accepted, not listed in --help.
_CI_TEST_ALIASES = sorted(set(list_ci_tests(aliases=True)) - set(CI_TEST_CHOICES))


class _NameChoice(click.Choice):
    """A ``click.Choice`` that also accepts the former CI-test names.

    The value is kept as typed (so a summary can say an alias was used);
    help and error messages list the current names only.
    """

    def convert(self, value, param, ctx):
        if value in _CI_TEST_ALIASES:
            return value
        return super().convert(value, param, ctx)


CI_TEST_GUIDE = """
Conditional Independence Test Selection Guide
=============================================

  parcorr      Linear partial correlation. Near-instant (analytic p-value).
               Works at any T and any d. Misses nonlinear edges.

  parcorr-hac  Partial correlation with a HAC (Bartlett, Andrews bandwidth)
               variance and an F(1, n - rank([1, Z]) - 1) reference. Linear dependence
               only. Use when residuals are autocorrelated or heteroskedastic,
               where parcorr's t-test is over-confident. Close to
               parcorr on i.i.d. data.

  gcmi         Gaussian Copula + Partial Correlation. Near-instant (analytic).
               Rank-normalises then runs partial correlation. Handles mild
               (monotone) nonlinearity only; misses non-monotone dependencies.

  kci          Kernel CI (RBF, HBE p-value). Uses all T points, no split bias.
               Most general kernel test. O(T^3) — slow at large T.

  splitkci     Bias-controlled kernel CI (train/test split, gamma p-value).
               Faster than kci at large T. Tests on half the rows, so it
               loses power at small T; performance improves with larger T.

  dfcit        Distribution-free CI (empirical CDFs, permutation p-value).
               Strong recall on nonlinear data; assumes continuous columns
               (CDNOTS wraps it in StratifiedCIT when discrete columns are
               found). Results vary by graph structure.

  rcot         Randomised conditional correlation (Random Fourier Features).
               Fast; full conditional independence, so it also sees
               dependence through the conditional variance. X/Y features
               sized to the sample; deterministic (seed=42).

  cmiknn       k-NN conditional mutual information. Nonparametric, no bandwidth.
               Sensitive to many dependency types but slow (O(T^2) k-NN search).

  cmiknn-mixed cmiknn for mixed discrete-continuous data: discrete columns
               are matched exactly (MSinf distances, Popescu et al. 2023).

  linsig       Linear-signature-kernel CI for path-valued data (SDEs,
               diffusions). Fast, dependency-free: a closed-form linear
               signature kernel + classic KCI (Zhang et al. 2011) + gamma/HBE
               null. Captures temporal structure that pointwise tests ignore.
               Its kernel is always linear, independent of whether 'sigkernel'
               is installed. See docs/ci_tests.md.

  gcm          Generalised covariance measure (Shah & Peters 2020). Fast,
               analytic p-value. Residual moment, not full CI: blind to
               variance-only edges.

  wgcm         Weighted GCM (Scheidegger et al. 2022). Adds weights w(Z) to
               recover alternatives where the conditional covariance changes
               sign across Z.

  pcm          Projected covariance measure (Lundborg et al. 2024). Learns the
               alternative's direction; tests conditional-MEAN independence
               only.

  raft         Random-feature Additive F-test: partial F of X's random
               Fourier features for Y given an additive adjustment for Z
               (linear terms plus a GCV-ridge random-feature dictionary),
               dependent-wild-bootstrap p-value. About 2-10 ms per cold
               call; bootstrap memory grows as T x n_boot (~1.6 kB per row).
               Mean-only; liberal when X and Y share an interaction of
               conditioning variables. By default Huber-clipped residuals,
               a Cauchy combination and, up to 512 rows, a linear-only
               channel for power at small T.

  rift         Random-feature Interaction-adjusted F-test: raft with
               multi-scale sine/cosine and spline tensor terms added to its
               ridge-penalized adjustment, for interactions among, and wiggly
               effects of, conditioning variables. Same defaults as raft;
               about 2x raft per graph. Rough interactions only partly
               absorbed.

  fisherz      Fisher-z test of the partial correlation (causal-learn).
               Analytic p-value, linear dependence only; an alternative to
               parcorr for Gaussian data.

  chisq        Chi-squared test of conditional independence for categorical
               data (causal-learn), on the contingency table of X and Y in
               each stratum of Z. Statistic: plug-in conditional mutual
               information. Needs enough rows per stratum; continuous
               columns must be discretised first.

  gsquared     G-squared (likelihood-ratio) test for categorical data
               (causal-learn). Same statistic and data needs as chisq; only
               the p-value differs.

When to use what
----------------
  (causal-ts inspect applies the first four rows automatically.)
  Linear data, any T               -> parcorr (recommended), then gcmi
  Nonlinear mean effects           -> raft (fast; conditional mean only)
  Dependence through the variance  -> rcot (full CI), or kci (slow, robust)
  Mixed discrete-continuous        -> cmiknn-mixed (CDNOTS wraps other
                                       tests in StratifiedCIT)
  All columns categorical          -> gsquared or chisq
  Linear, autocorrelated residuals -> parcorr-hac
  Interacting or wiggly cond. vars -> rift (adaptive-adjustment raft)
  Nonlinear, high collinearity     -> kci (uses all data, most robust)
  Nonlinear, large T, full CI      -> splitkci
  Monotone nonlinear, fast needed  -> gcmi (analytic, near-instant)
  Stochastic processes / SDEs      -> linsig (fast)
  Runtime-constrained              -> parcorr or gcmi

Key tradeoffs
-------------
  - Large variable sets: kernel tests lose power as conditioning sets grow;
    parcorr and gcmi scale better.
  - Weak edges: nonlinear tests need more data than linear tests to detect
    low-coefficient edges.
  - Near-collinear conditioning: kci is most robust; dfcit can over-discover;
    splitkci can be noisy.
    Use seed averaging if results look unstable.
  - gcmi is NOT a true MI estimator: cannot detect non-monotone relationships.

With --algorithm pcmci / pcmciplus / lpcmci
-------------------------------------------
  These names run the causal-ts test through an adapter. tigramite's own
  tests are tigramite:<name> (tigramite:parcorr, tigramite:cmiknn,
  tigramite:gpdc, ...); names only tigramite has (gpdc, robust_parcorr, ...)
  work without the prefix. Left unset, --ci-test is the causal-ts parcorr.
"""
from .algorithms import list_algorithms as _list_algorithms  # noqa: E402

ALGORITHM_CHOICES = _list_algorithms()
# Everything else in ALGORITHM_CHOICES is a third-party plugin (see .algorithms).
from .baselines import BASELINE_ALGORITHMS as _BASELINE_ALGORITHMS  # noqa: E402
from .tigramite_result import TIGRAMITE_ALGORITHMS as _TIGRAMITE_ALGORITHMS  # noqa

_BUILTIN_ALGORITHMS = (
    "cdnots",
    "cdnots+",
    "cedar",
    "grace",
    "grace-ss",
    "reap",
) + _BASELINE_ALGORITHMS
_BUILTIN_ALGORITHMS += _TIGRAMITE_ALGORITHMS
# Tigramite-native CI tests causal-ts does not register (discover only, with
# --algorithm pcmci/pcmciplus/lpcmci).
from .tigramite_result import TIGRAMITE_CI_TESTS as _TIG_CI  # noqa: E402

# cmiknn_mixed is left out: it needs a data-type mask the wrappers do not pass.
_TIGRAMITE_ONLY_CI_TESTS = [
    t for t in _TIG_CI if t not in CI_TEST_CHOICES and t != "cmiknn_mixed"
]
# tigramite's own test of any name, e.g. tigramite:parcorr
_TIGRAMITE_PREFIXED_CI_TESTS = [
    "tigramite:" + t for t in _TIG_CI if t != "cmiknn_mixed"
]


class _PcmciNameChoice(_NameChoice):
    """``_NameChoice`` that also takes ``tigramite:<name>`` in any case, with
    hyphens or underscores (stored as ``tigramite:<name_with_underscores>``)."""

    def convert(self, value, param, ctx):
        if isinstance(value, str) and value.strip().lower().startswith("tigramite:"):
            rest = value.strip()[len("tigramite:") :].strip()
            value = "tigramite:" + rest.lower().replace("-", "_")
        return super().convert(value, param, ctx)


from .synthetic_data.synthetic_datasets import DATASET_FUNCS  # noqa: E402

PLOT_FORMAT_CHOICES = ["png", "pdf", "svg"]
DATASET_CHOICES = sorted(DATASET_FUNCS)
LAG_SEL_CHOICES = ["partial_dcor", "dcor", "dcor_biased", "pearson", "lasso"]
LAG_PVALUE_CHOICES = ["t_test", "circular_shift"]
DENSITY_CHOICES = ["sparse", "dense"]


def _make_ci_test(name, data, device, seed=None, alpha=None, backend=None):
    """Build a CI test, passing ``device`` and the global ``-s`` seed when given.

    ``dfcit`` also gets the run's ``alpha``: it sizes its block-shuffle null so
    that p-values below it are reachable. ``backend`` (``--ci-backend``) is
    passed to tests that take one; ``None`` or ``"auto"`` leaves the default.

    A test whose constructor does not take one of them (CPU-only tests take no
    device; some tests have no seed or fix it themselves) is built without it.
    """
    from .ci_tests import ci_test_class

    kwargs = {"device": device}
    if seed is not None:
        kwargs["seed"] = seed
    spec = resolve_ci_test(name)
    if spec.name == "dfcit" and spec.builtin and alpha is not None:
        kwargs["alpha"] = alpha
    if backend not in (None, "auto"):
        known = getattr(ci_test_class(name), "_known_kwargs", None)
        if known is not None and "backend" in known():
            kwargs["backend"] = backend
        else:
            warnings.warn(
                f"CI test '{name}' has no backend choice; --ci-backend {backend} "
                "is not applied to it.",
                stacklevel=2,
            )
    while True:
        try:
            return create_ci_test(name, data, **kwargs)
        except ImportError as e:  # e.g. --ci-backend torch without torch
            raise click.ClickException(str(e)) from e
        except TypeError as e:
            # Not taken at all, or already fixed by the class (CPU ParCorr's seed).
            bad = [
                k
                for k in kwargs
                if f"unexpected keyword argument '{k}'" in str(e)
                or f"multiple values for keyword argument '{k}'" in str(e)
            ]
            if not bad:
                raise
            if "seed" in bad:
                warnings.warn(
                    f"CI test '{name}' does not take a seed; -s {seed} is not "
                    "applied to it.",
                    stacklevel=2,
                )
            for k in bad:
                kwargs.pop(k)


def _align_graphs(gt, pred, ctx=None):
    """Bring a ground-truth and a discovered graph to one shape for scoring.

    The variable axis follows the ground truth: a discovered graph's extra
    variables (e.g. C rows and columns) are cut, and variables it lacks are
    zero-padded, so their true edges count as false negatives. The lag axis is
    zero-padded to the larger count, so an edge at a lag the other graph does not
    have still counts as a false positive or a false negative.
    """
    n = gt.shape[0]
    tau = max(gt.shape[2], pred.shape[2])
    if pred.shape[0] < n and ctx is not None:
        _log(
            ctx,
            f"Warning: the discovered graph has {pred.shape[0]} variables, the "
            f"ground truth {n}; true edges on the missing variables count as "
            "false negatives.",
        )

    def _fit(g):
        g = g[:n, :n]
        k = n - g.shape[0]
        return np.pad(g, ((0, k), (0, k), (0, tau - g.shape[2])))

    return _fit(gt), _fit(pred)


def _make_output_dir(base, prefix):
    """Create and return a new, empty output directory for one run.

    The name is ``<prefix>_<YYYYmmdd_HHMMSS>``. If that directory already exists
    (another run started in the same second), ``_1``, ``_2``, ... is appended.
    The leaf is created with ``os.mkdir``, so two processes never get the same
    directory.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(base, exist_ok=True)
    name = f"{prefix}_{ts}"
    path = os.path.join(base, name)
    n = 0
    while True:
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            n += 1
            path = os.path.join(base, f"{name}_{n}")


def _save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def _parse_comma_list(value, cast=str):
    if value is None:
        return None
    return [cast(x.strip()) for x in value.split(",") if x.strip()]


def _check_var_names(names, n_vars, hint=None):
    """Validate a ``--var-names`` list against ``n_vars`` variables.

    ``hint`` is appended to the count-mismatch message.
    """
    if not names:
        return
    if len(names) != n_vars:
        raise click.BadParameter(
            f"got {len(names)} names for {n_vars} variables."
            + (f" {hint}" if hint else ""),
            param_hint="--var-names",
        )
    if len(set(names)) != len(names):
        raise click.BadParameter(
            "duplicate names are not allowed.",
            param_hint="--var-names",
        )


#: ``discover --algorithm`` ids that take ``--knowledge``, mapped to their
#: ``causalts.knowledge_support.SUPPORTS`` key.
_KNOWLEDGE_ALGORITHMS = {
    "cdnots": "CDNOTS",
    "cdnots+": "CDNOTS+",
    "cedar": "Cedar",
    "pcmci": "PCMCI",
    "pcmciplus": "PCMCI+",
    "lges": "LGES / TGES / GES",
    "tges": "LGES / TGES / GES",
    "ges": "LGES / TGES / GES",
    "grace": "GRACE",
    "reap": "REAP",
}


def _load_knowledge(path, algorithm, allowed_lags=None):
    """The ``CausalKnowledge`` in the JSON file at ``path`` with
    ``--allowed-lags`` merged in (None without either), refused before any
    data is read when ``algorithm`` takes no knowledge or does not enforce one
    of its constraint kinds."""
    if path is None and allowed_lags is None:
        return None
    if algorithm not in _KNOWLEDGE_ALGORITHMS:
        hint = "--knowledge" if path is not None else "--allowed-lags"
        raise click.BadParameter(
            f"--algorithm {algorithm} does not take background knowledge"
            + (" (--allowed-lags is a knowledge constraint)" if path is None else "")
            + f"; use one of {', '.join(_KNOWLEDGE_ALGORITHMS)}.",
            param_hint=hint,
        )
    from .cdnots.ancestral import CausalKnowledge
    from .knowledge_support import check_supported

    kn = CausalKnowledge()
    if path is not None:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
            raise click.BadParameter(
                f"cannot read {path} as JSON: {err}", param_hint="--knowledge"
            ) from None
        try:
            kn = CausalKnowledge.from_dict(data)
        except (TypeError, ValueError) as err:
            raise click.BadParameter(
                f"{path}: {err}", param_hint="--knowledge"
            ) from None
    if allowed_lags is not None:
        try:
            kn.allowed_lags(allowed_lags)
        except (TypeError, ValueError) as err:
            raise click.BadParameter(str(err), param_hint="--allowed-lags") from None
    try:
        check_supported(kn, _KNOWLEDGE_ALGORITHMS[algorithm])
    except NotImplementedError as err:
        raise click.UsageError(str(err)) from None
    return kn


def _check_knowledge_names(kn, columns, lags=None, algorithm=None, include_lag0=True):
    """Refuse knowledge naming a variable the data does not have, or that the
    chosen algorithm would reject (a lag outside the searched ``lags``,
    contradictory constraints, or what PCMCI cannot express at lag 0), before
    any output is written."""
    if kn is None:
        return
    known = set(map(str, columns))
    unknown = [v for v in kn.variable_names() if v not in known]
    if unknown:
        raise click.BadParameter(
            f"unknown variable(s) {unknown}; the data has {list(map(str, columns))}",
            param_hint="--knowledge",
        )
    if lags is None:
        return
    names = [str(c) for c in columns]
    try:
        if algorithm in ("pcmci", "pcmciplus"):
            # The engine's own translation, with the CLI's settings (tau_min=0,
            # default fdr_method), so its lag-0 refusals surface here.
            from .tigramite_discovery import _knowledge_link_assumptions

            _knowledge_link_assumptions(
                kn, names, 0, max(lags), algorithm == "pcmciplus", {}, "none"
            )
        else:
            any_lag0 = True
            if algorithm == "cedar" and not include_lag0:
                # Cedar searches lag 0 only with --include-lag0.
                any_lag0, lags = False, [lag for lag in lags if lag > 0]
            kn.compile(names, lags, any_lag0=any_lag0)
    except ValueError as err:
        raise click.BadParameter(str(err), param_hint="--knowledge") from None


def _aligned_domain(mask, shape):
    """A result's ``search_domain_mask`` brought to the scored ``shape`` the
    way :func:`_align_graphs` brings the graph: extra variables (C rows) and
    lags cut, missing ones padded with False (never searched)."""
    mask = np.asarray(mask, dtype=bool)
    n, tau = shape[0], shape[2]
    out = np.zeros(shape, dtype=bool)
    m = mask[:n, :n, :tau]
    out[: m.shape[0], : m.shape[1], : m.shape[2]] = m
    return out


def _cli_search_domain(kn, names, max_lag, shape):
    """Fallback search-domain mask when no result object is at hand: False at
    a lag-0 self-loop, at cells ``kn`` forbids (``--allowed-lags`` included)
    and at lags beyond ``max_lag`` (padding from aligning to the truth)."""
    names = [str(v) for v in names]
    mask = np.ones(shape, dtype=bool)
    n = min(shape[0], shape[1])
    mask[np.arange(n), np.arange(n), 0] = False
    mask[:, :, max_lag + 1 :] = False
    try:
        plan = kn.compile(names, range(max_lag + 1))
    except (TypeError, ValueError):
        return mask
    for c, e, lag in plan.forbidden:
        if c < n and e < n and lag < shape[2]:
            mask[c, e, lag] = False
    return mask


def _metrics_domain(result, kn, names, max_lag, shape):
    """The cells ``metrics_search_domain`` scores: those the priors left open.

    The result's ``search_domain_mask`` (which already leaves out a
    data-driven searched mask such as GRACE / REAP's candidate skeleton),
    cropped or padded to ``shape``; without a result, the domain ``kn``
    leaves open.
    """
    res_mask = getattr(result, "search_domain_mask", None)
    if res_mask is not None:
        return _aligned_domain(res_mask, shape)
    return _cli_search_domain(kn, names, max_lag, shape)


def _knowledge_check_summary(result, kn):
    """Counts of ``result.check_knowledge(kn)`` and the violated constraints,
    for summary.json."""
    check = result.check_knowledge(kn)
    out = {
        key: len(getattr(check, key))
        for key in ("satisfied", "violated", "unresolved", "not_evaluated")
    }
    out["violations"] = [str(c) for c in check.violated]
    return out


def _apply_var_names(df, names):
    """Assign ``--var-names`` to a dataframe's columns, validating them first."""
    if not names:
        return
    _check_var_names(names, df.shape[1])
    df.columns = names


def _load_positions(path, var_names, n):
    """``node_pos`` for plot_graph from a JSON ``{node: [x, y]}`` file.

    Nodes are named as in *var_names*, or by index ("0", "1", ...). The
    coordinates may use any units; they are rescaled to about -1..1.
    """
    try:
        with open(path) as fh:
            raw = json.load(fh)
    except (OSError, ValueError) as exc:
        raise click.BadParameter(f"cannot read {path}: {exc}", param_hint="--positions")
    if not isinstance(raw, dict):
        raise click.BadParameter(
            "must be a JSON object mapping nodes to [x, y].", param_hint="--positions"
        )
    names = [str(v) for v in var_names] if var_names else [str(i) for i in range(n)]
    xs, ys = [], []
    for i, name in enumerate(names):
        xy = raw.get(name, raw.get(str(i)))
        if xy is None:
            raise click.BadParameter(
                f"no position for node {name!r}.", param_hint="--positions"
            )
        try:
            if not isinstance(xy, (list, tuple)) or any(
                isinstance(v, bool) for v in xy
            ):
                raise TypeError(xy)
            x, y = (float(v) for v in xy)
            # json accepts NaN / Infinity; one would make every position NaN
            if not (np.isfinite(x) and np.isfinite(y)):
                raise ValueError(xy)
        except (TypeError, ValueError):
            raise click.BadParameter(
                f"position of {name!r} must be [x, y] with finite numbers, "
                f"got {xy!r}.",
                param_hint="--positions",
            )
        xs.append(x)
        ys.append(y)
    from .plotting._core import normalize_positions_to_unit_square

    # Node sizes are in layout units (positions span about -1..1); rescale,
    # keeping the aspect, so any coordinate scale gives the same picture.
    pos = normalize_positions_to_unit_square(dict(enumerate(zip(xs, ys))))
    return {
        "x": np.array([pos[i][0] for i in range(n)]),
        "y": np.array([pos[i][1] for i in range(n)]),
    }


def _parse_figsize(value):
    if value is None:
        return None
    parts = value.split(",")
    if len(parts) != 2:
        raise click.BadParameter("figsize must be two numbers: e.g. 10,8")
    try:
        size = (float(parts[0]), float(parts[1]))
    except ValueError:
        raise click.BadParameter(
            f"figsize must be two numbers: e.g. 10,8 (got {value!r})"
        ) from None
    # matplotlib fails on these too, with a traceback instead of a usage error.
    if not all(math.isfinite(s) and s > 0 for s in size):
        raise click.BadParameter(
            f"figsize must be two positive, finite numbers: e.g. 10,8 (got {value!r})"
        )
    return size


class _AlphaType(click.FloatRange):
    """Open unit interval (0, 1) that also rejects NaN (it slips past range checks)."""

    def __init__(self):
        super().__init__(0, 1, min_open=True, max_open=True)

    def convert(self, value, param, ctx):
        rv = super().convert(value, param, ctx)
        if rv is not None and np.isnan(rv):
            raise click.BadParameter(
                f"{value} is not in the range 0<x<1.", ctx=ctx, param=param
            )
        return rv


_ALPHA_TYPE = _AlphaType()


def _parse_gate_threshold(ctx, param, value):
    if value.strip().lower() in ("auto", "li"):
        return value.strip().lower()
    try:
        return float(value)
    except ValueError:
        raise click.BadParameter("must be a number, 'auto' or 'li'")


# Shared by the commands that read a data file (inspect, discover, deconfound, dowhy).
_index_col_option = click.option(
    "--index-col",
    metavar="NAME_OR_POSITION",
    default=None,
    help=(
        "Column to read as the index (e.g. a date column) instead of a variable: "
        "a column name or a 0-based position."
    ),
)


def _read_data(path, index_col):
    """Read a data file; an ``--index-col`` the file lacks, or an unsupported
    file format, is a usage error."""
    from .utils.io import IndexColumnError, UnsupportedFormatError, read_dataframe

    try:
        return read_dataframe(path, index_col=index_col)
    except IndexColumnError as e:
        raise click.BadParameter(str(e), param_hint="--index-col")
    except UnsupportedFormatError as e:
        raise click.UsageError(str(e)) from None


def _read_numeric_data(path, index_col, entity_col=None):
    """Read a data file for the engines, which need every column numeric.

    Booleans become 0/1 (``numeric_frame``); any other non-numeric column, such
    as a date, is a usage error naming it, raised before any engine runs.
    With ``entity_col`` the column is removed first and ``(df, entity_id)`` is
    returned (the entity labels may be non-numeric).
    """
    from .inspection import non_numeric_columns, numeric_frame

    raw = _read_data(path, index_col)
    entity_id = None
    if entity_col is not None:
        if entity_col not in raw.columns:
            raise click.BadParameter(
                f"{entity_col!r} is not a column of the data (columns: "
                f"{[str(c) for c in raw.columns]})",
                param_hint="--entity-col",
            )
        entity_id = raw[entity_col].to_numpy(dtype=object)
        raw = raw.drop(columns=[entity_col])
        # The panel calendar orders the time labels: CSV dates arrive as
        # strings, which would sort as text. Parse them as dates.
        if not pd.api.types.is_numeric_dtype(
            raw.index.dtype
        ) and not pd.api.types.is_datetime64_any_dtype(raw.index.dtype):
            try:
                raw.index = pd.to_datetime(raw.index)
            except (ValueError, TypeError) as e:
                raise click.BadParameter(
                    "with --entity-col the --index-col labels must be dates or "
                    f"integer periods ({e})",
                    param_hint="--index-col",
                ) from None
    df = numeric_frame(raw)
    bad = [str(c) for c in non_numeric_columns(df)]
    if bad:
        # --index-col takes one column; once it is set, dropping is the only fix.
        if index_col is not None:
            hint = "drop them"
        elif len(bad) == 1:
            hint = f"drop it or pass --index-col {shlex.quote(bad[0])}"
        else:
            hint = "drop them; one of them can be --index-col instead (e.g. a date)"
        raise click.UsageError(f"column(s) {bad} are not numeric; {hint}")
    if entity_col is not None:
        return df, entity_id
    return df


def _discover_summary(graph_path):
    """The ``summary.json`` ``discover`` wrote next to ``graph_path``.

    ``None`` unless the summary names that file as its graph (or as its
    edge marks, which share the graph's layout) and lists its variables.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(graph_path)), "summary.json")
    try:
        with open(path) as f:
            summary = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(summary, dict) or not isinstance(
        summary.get("output_files"), dict
    ):
        return None
    files = summary["output_files"]
    var_names = summary.get("var_names")
    if os.path.basename(graph_path) not in (
        files.get("graph"),
        files.get("edge_marks"),
    ) or not isinstance(var_names, list):
        return None
    return summary


def _c_labels(res):
    """``res.c_node_names`` as a JSON-able list, or ``None``."""
    names = getattr(res, "c_node_names", None)
    return [str(n) for n in names] if names else None


def _refuse_slot_graph(graph, graph_path):
    """Refuse a graph saved by an older ``discover --lag-list`` run with a
    non-contiguous list.

    Its lag axis held window slots (``[0] + lag_list``), not real lags, and
    nothing can recover the lags discovery did not test. A contiguous
    ``1..L`` list put each lag in its own slot, so that graph is already
    indexed by real lag and is accepted. ``--lag-list`` is removed; graphs
    are always indexed by real lag ``0..max_lag``.

    The provenance is the ``summary.json`` next to the graph (naming it as
    its graph), and the graph's lag axis must hold exactly the summary's
    ``1 + len(lag_list)`` slots: a stale summary beside a newer graph is not
    a reason to refuse it. A graph copied away from its summary cannot be
    recognised.
    """
    from .cdnots.ancestral import slot_indexed_lags

    found = _discover_summary(graph_path)
    old = slot_indexed_lags(found.get("lag_list")) if found else None
    shape = np.shape(graph)
    if old is not None and len(shape) == 3 and shape[2] == len(old) + 1:
        raise click.UsageError(
            f"{os.path.basename(graph_path)} is from an older discover --lag-list "
            f"run (lag_list={old}): its lag axis holds window slots, not lags. "
            "Re-run discover with --max-lag (and --allowed-lags to restrict the "
            "lags of cross-variable edges)."
        )


def _warn_excluded_lag(graph_path, treatment, outcome, treatment_lag):
    """Warn when the direct edge of an effect query was outside ``discover``'s
    search domain: estimation still runs under the constrained graph, where the
    total effect can only flow through indirect paths, and it is valid only if
    that exclusion is right.

    Reads the run's ``search_domain_mask.npy`` (listed in the summary next to
    the graph), which covers ``--allowed-lags`` / ``--knowledge`` and the
    algorithm's settings; for older outputs without one, the ``--knowledge``
    recorded in the summary."""
    found = _discover_summary(graph_path)
    if not found:
        return
    names = [str(v) for v in found["var_names"]]
    if treatment not in names or outcome not in names:
        return
    max_lag = found.get("max_lag")
    if not isinstance(max_lag, int) or not 0 <= treatment_lag <= max_lag:
        return
    if treatment == outcome and treatment_lag == 0:
        return
    cell = (names.index(treatment), names.index(outcome), int(treatment_lag))
    forbidden = set()
    if found.get("knowledge"):
        from .cdnots.ancestral import CausalKnowledge

        try:
            forbidden = set(
                CausalKnowledge.from_dict(found["knowledge"])
                .compile(names, range(max_lag + 1))
                .forbidden
            )
        except (TypeError, ValueError):
            pass
    excluded = cell in forbidden
    mask_file = found["output_files"].get("search_domain_mask")
    if not excluded and isinstance(mask_file, str):
        path = os.path.join(os.path.dirname(os.path.abspath(graph_path)), mask_file)
        try:
            mask = np.load(path)
        except (OSError, ValueError):
            mask = None
        if mask is not None and mask.ndim == 3:
            excluded = all(c < n for c, n in zip(cell, mask.shape)) and not bool(
                mask[cell]
            )
    if excluded:
        why = (
            "--allowed-lags / --knowledge in summary.json"
            if cell in forbidden
            else "the algorithm's settings, search_domain_mask.npy"
        )
        warnings.warn(
            f"the direct edge {treatment}(t-{treatment_lag}) -> {outcome}(t) was "
            f"excluded from discovery's search domain ({why}), so this estimate "
            "covers only indirect paths; the missing direct edge is the prior, "
            "not a finding, and the estimate is valid only if that exclusion is "
            "right.",
            UserWarning,
            stacklevel=2,
        )


def _load_graph(path):
    """Load a saved graph or mark array without unpickling.

    ``discover`` saves 0/1 graphs and ``<U3`` mark arrays, neither of which needs
    pickle. Unpickling a ``.npy`` file can run arbitrary code, so object arrays
    are refused.
    """
    try:
        loaded = np.load(path, allow_pickle=False)
    except EOFError as exc:  # a 0-byte file
        raise click.UsageError(
            f"could not read {path} as a saved graph (.npy): the file is empty"
        ) from exc
    except ValueError as exc:
        if "Object arrays" in str(exc):
            raise click.UsageError(
                f"{path} holds an object array, which would need unpickling to "
                "load (unsafe for files from elsewhere); save a 0/1 graph as "
                "np.save(path, graph.astype(int)), or edge marks such as '-->' "
                "as np.save(path, graph.astype('<U3'))"
            ) from exc
        # numpy reads anything that is not .npy/.npz (a CSV, a JSON summary) as
        # a pickle, and a corrupt header raises its own ValueError.
        raise click.UsageError(
            f"could not read {path} as a saved graph (.npy): {exc}"
        ) from exc
    if not isinstance(loaded, np.ndarray):  # an .npz archive
        loaded.close()
        raise click.UsageError(
            f"{path} is an .npz archive; pass the graph as a single .npy array"
        )
    return loaded


def _check_graph_matches_data(graph, df, graph_path):
    """Refuse a graph whose variables do not line up with the data's columns.

    The usual cause is an ``--index-col`` (e.g. a date) used at discovery but
    not here, which turns the index into a spurious variable and shifts every
    column against the graph.
    """
    _refuse_slot_graph(graph, graph_path)
    # C-node rows only ever make the graph larger than the data, never smaller.
    if graph.shape[0] < df.shape[1]:
        raise click.UsageError(
            f"graph has {graph.shape[0]} variables but the data has {df.shape[1]} "
            f"columns {[str(c) for c in df.columns]}; pass the --index-col you "
            "discovered with"
        )
    # A larger graph may be C-node rows or a column discovery read as a
    # variable; the summary discover writes next to the graph tells them apart.
    found = _discover_summary(graph_path)
    if found is not None and len(found["var_names"]) != df.shape[1]:
        if "index_col" not in found:
            hint = "pass the --index-col you discovered with"
        elif found["index_col"] is None:
            hint = "discover used no --index-col; drop it"
        else:
            hint = f"discover used --index-col {shlex.quote(str(found['index_col']))}"
        raise click.UsageError(
            f"the graph was discovered on {len(found['var_names'])} variables but "
            f"the data has {df.shape[1]} columns {[str(c) for c in df.columns]}; "
            f"{hint}"
        )


def _plot_var_names(graph_path, n_rows, names):
    """Node labels for ``plot``: ``--var-names`` or the names ``discover`` saved.

    The ``summary.json`` next to the graph gives the observed variables and, when
    its ``include_C`` is true and the graph has more rows than variables, the
    number of C-node rows after them. Explicit names cover every graph row or, with
    such C rows, just the observed variables (C labels are appended). Without
    usable metadata the plot keeps its numeric default labels.
    """
    from .inspection import c_node_labels

    found = _discover_summary(graph_path)
    saved, n_c, c_names = None, 0, None
    if found is not None:
        observed = [str(v) for v in found["var_names"]]
        extra = n_rows - len(observed)
        if observed and len(set(observed)) == len(observed):
            if extra == 0:
                saved = observed
            elif extra > 0 and found.get("include_C") is True:
                saved, n_c = observed, extra
                recorded = found.get("c_node_names")
                if isinstance(recorded, list) and len(recorded) == extra:
                    c_names = [str(c) for c in recorded]
    if not names:
        if saved is None:
            return None
        return saved + c_node_labels(saved, n_c, c_names)
    if n_c and len(names) == len(saved):
        _check_var_names(names, len(names))
        return names + c_node_labels(names, n_c, c_names)
    hint = None
    if len(names) < n_rows:
        hint = (
            "The graph may include time-index (C) nodes after the data variables; "
            "name those rows too"
        )
        if n_c:
            hint += f", or give just the {len(saved)} observed variables"
        hint += "."
    _check_var_names(names, n_rows, hint=hint)
    return names


def _log(ctx, msg):
    if not ctx.obj.get("quiet"):
        # With --json, stdout carries only the JSON document; progress goes to stderr.
        click.echo(msg, err=bool(ctx.obj.get("json_stdout")))


def _parse_explain(specs, algorithm):
    """``discover --explain`` edges as ``(spec, source, target, lag)``."""
    if not specs:
        return []
    if algorithm not in ("cdnots", "cdnots+", "cedar"):
        raise click.BadParameter(
            f"--explain is supported for --algorithm cdnots, cdnots+ and cedar "
            f"only (got --algorithm {algorithm}).",
            param_hint="--explain",
        )
    from .explain import parse_edge_spec

    out = []
    for spec in specs:
        try:
            out.append((spec, *parse_edge_spec(spec)))
        except ValueError as err:
            raise click.BadParameter(str(err), param_hint="--explain") from None
    return out


def _check_explain_names(specs, columns, include_c, c_preset):
    """Refuse an ``--explain`` edge naming an unknown variable before discovery.

    The C nodes are named by the ``--c-preset`` labels (``C_lin``, ...), as
    discovery names them.
    """
    if not specs:
        return
    known = list(columns)
    if include_c:
        from .cdnots._prep import _C_PRESET_LABELS

        known += list(_C_PRESET_LABELS.get(c_preset or "linear", []))
    for spec, src, tgt, lag in specs:
        if src == tgt and lag == 0:
            raise click.BadParameter(
                f"{spec}: lag-0 self-loops are not edges", param_hint="--explain"
            )
        for name in (src, tgt):
            if name not in known:
                raise click.BadParameter(
                    f"{spec}: unknown variable {name!r}; variables are {known}",
                    param_hint="--explain",
                )


def _explain(ctx, result, specs, outdir, summary):
    """Print ``result.explain_edge`` for each ``--explain`` edge and save them.

    Names were checked before discovery; an edge that still cannot be
    explained is reported and skipped, so the rest of the run's output is
    still written.
    """
    if not specs:
        return
    texts = []
    for spec, src, tgt, lag in specs:
        try:
            text = str(result.explain_edge(src, tgt, lag))
        except Exception as err:  # a debugging aid must not sink the run
            click.echo(
                f"Warning: --explain {spec}: {err}; skipped",
                err=True,
            )
            summary.setdefault("explanations", []).append(
                {"edge": spec, "error": str(err)}
            )
            continue
        texts.append(text)
        summary.setdefault("explanations", []).append({"edge": spec, "text": text})
    if not texts:
        return
    with open(os.path.join(outdir, "explanations.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(texts) + "\n")
    summary["output_files"]["explanations"] = "explanations.txt"
    # Asked for explicitly, so shown even with --quiet; stderr under --json.
    click.echo("\n\n".join(texts), err=bool(ctx.obj.get("json_stdout")))


def _json_only_stdout(ctx):
    """Send everything but the final JSON document to stderr; return the real stdout.

    Library code (e.g. GRACE/REAP progress, plugin algorithms) may ``print`` to
    stdout, so redirect ``sys.stdout`` for the rest of the command and restore it
    when the click context closes, also on errors.
    """
    import sys

    ctx.obj["json_stdout"] = True
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    ctx.call_on_close(lambda: setattr(sys, "stdout", real_stdout))
    return real_stdout


def _grace_attr(name, neural=True):
    """A GRACE entry point; for the neural paths (``neural``) without
    torch a clean CLI error, not a traceback (the ImportError already says
    what to install). REAP (``neural=False``) does not need it."""
    try:
        import causalts.grace as grace

        if neural:
            grace.gated_discovery._require_neural()
    except ImportError as err:
        raise click.ClickException(str(err)) from err
    return getattr(grace, name)


def _seed_all(seed):
    if seed is not None:
        np.random.seed(seed)
        # Through the backend's cached import: a missing or broken torch (e.g. an
        # OSError from a shared library) must not stop a NumPy-backend run, and a
        # broken torch is tried only once per process.
        from .ci_tests._backend import _import_torch, torch_available

        if torch_available() and _import_torch() is None:
            import torch

            torch.manual_seed(seed)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "-o",
    "--output-dir",
    default="./causal_ts_output",
    type=click.Path(),
    help="Base output directory.",
)
@click.option(
    "-s",
    "--seed",
    type=click.IntRange(0, 2**32 - 1),
    default=None,
    help="Random seed (0 to 2**32 - 1).",
)
@click.option(
    "-d",
    "--device",
    type=str,
    default=None,
    help="Torch device: cpu, cuda, cuda:0, mps or auto. If omitted, each CI test "
    "picks CPU or CUDA from the data size (see docs/ci_tests.md).",
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Verbose logging (repeating it, e.g. -vv, adds nothing more).",
)
@click.option("-q", "--quiet", is_flag=True, help="Suppress non-error output.")
@click.version_option(package_name="causalts")
@click.pass_context
def main(ctx, output_dir, seed, device, verbose, quiet):
    """Causal discovery for nonstationary time series."""
    _use_agg()
    ctx.ensure_object(dict)
    ctx.obj["output_dir"] = output_dir
    ctx.obj["seed"] = seed
    ctx.obj["device"] = device
    ctx.obj["verbose"] = verbose
    ctx.obj["quiet"] = quiet
    # The base output dir is created lazily by _make_output_dir, only by the
    # subcommands that write files (inspect / ci-test-info write nothing).
    _seed_all(seed)


# ---------------------------------------------------------------------------
# ci-test-info
# ---------------------------------------------------------------------------
@main.command("ci-test-info")
@click.option(
    "--test",
    type=_NameChoice(CI_TEST_CHOICES + ["all"]),
    default="all",
    help="Show info for a specific test or all (default).",
)
def ci_test_info(test):
    """Print the CI test selection guide and per-test summaries."""
    if test == "all":
        click.echo(CI_TEST_GUIDE)
        return
    spec = resolve_ci_test(test)
    if spec.is_alias:
        click.echo(f"'{test}' is a former name of '{spec.name}'.")
    test = spec.name
    entry = _ci_test_guide_entry(test)
    if entry is None:
        click.echo(
            f"No guide entry for '{test}'. Run 'causal-ts ci-test-info' for the "
            "full guide, or see docs/ci_tests.md."
        )
    else:
        click.echo(entry)


def _ci_test_guide_entry(test):
    """Return the per-test paragraph of CI_TEST_GUIDE for ``test``, or None."""
    lines = CI_TEST_GUIDE.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"  {test} ") and line[2:].split()[0] == test:
            block = [line]
            for nxt in lines[i + 1 :]:
                if not nxt.startswith("   "):
                    break
                block.append(nxt)
            return "\n".join(block)
    return None


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------
@main.command("inspect")
@click.argument("data", type=click.Path(exists=True))
@click.option(
    "--var-names", type=str, default=None, help="Comma-separated variable names."
)
@_index_col_option
@click.option(
    "--max-lag",
    type=click.IntRange(min=0),
    default=None,
    help="Override the suggested max lag.",
)
def inspect(data, var_names, index_col, max_lag):
    """Inspect a time series (CSV/parquet/feather): data health + recommended config.

    Emits a JSON report {schema_version, data, facts, recommendation, cost_class,
    warnings} to stdout — the pre-flight for `discover`.
    """
    import json as _json

    from .inspection import NoNumericColumnsError, inspect_df

    df = _read_data(data, index_col)
    var_name_list = _parse_comma_list(var_names)
    _apply_var_names(df, var_name_list)
    try:
        report = inspect_df(df, max_lag=max_lag)
    except NoNumericColumnsError as e:
        raise click.ClickException(str(e))
    click.echo(_json.dumps(report, indent=2, default=str))


# ---------------------------------------------------------------------------
# discover
# ---------------------------------------------------------------------------
@main.command()
@click.argument("data", type=click.Path(exists=True))
@click.option(
    "--algorithm",
    "-a",
    type=click.Choice(ALGORITHM_CHOICES),
    default="cdnots",
    help="Discovery algorithm (default: cdnots).",
)
@click.option(
    "--ci-test",
    type=_PcmciNameChoice(
        CI_TEST_CHOICES + _TIGRAMITE_ONLY_CI_TESTS + _TIGRAMITE_PREFIXED_CI_TESTS
    ),
    default="parcorr",
    help="Conditional independence test. Run 'ci-test-info' for selection guidance. "
    "tigramite:<name> (and "
    f"{', '.join(_TIGRAMITE_ONLY_CI_TESTS)}): tigramite's own tests, "
    "--algorithm pcmci/pcmciplus/lpcmci only. With those algorithms the other "
    "names, the default parcorr included, run the causal-ts test.",
)
@click.option(
    "--ci-backend",
    type=click.Choice(["auto", "numpy", "torch"]),
    default="auto",
    show_default=True,
    help="Array library of the CI test: auto (NumPy on the CPU, torch on a GPU), "
    "numpy or torch. Tests without a backend choice ignore it.",
)
@click.option(
    "--max-lag", type=click.IntRange(min=0), default=3, help="Maximum time lag."
)
@click.option(
    "--alpha",
    type=_ALPHA_TYPE,
    default=None,
    help="Significance level for cdnots, cdnots+ and grace/grace-ss/reap (default: 0.01 "
    "for cdnots+, 0.05 otherwise). Cedar uses --alpha-cond1/--alpha-cond2.",
)
@click.option(
    "--allowed-lags",
    type=str,
    default=None,
    help="Comma-separated lags (e.g. 1,5,10) at which lagged edges between "
    "different variables may exist; every other lag >= 1 is forbidden for them "
    "(self-lags and lag 0 are not affected). A hard prior, compiled to "
    "knowledge: accepted by algorithms whose knowledge support includes "
    "fixed-lag edge constraints, refused by the others. The search "
    "window stays 0..--max-lag (default: the largest allowed lag).",
)
@click.option("--lag-list", type=str, default=None, hidden=True)
@click.option(
    "--include-c/--no-c",
    default=True,
    help="Include nonstationarity variable C (CDNOTS and CEDAR).",
)
@click.option(
    "--c-preset",
    "c_preset",
    type=click.Choice(
        ["linear", "step", "step+linear", "linear+sin", "linear+exp", "linear+quad"]
    ),
    default="linear",
    help="C node basis preset for nonstationarity (CDNOTS and CEDAR, default: linear).",
)
@click.option("--stable", is_flag=True, help="Stable skeleton discovery (CDNOTS).")
@click.option(
    "--max-degree", type=int, default=None, help="Max degree constraint (CDNOTS)."
)
@click.option(
    "--lag-method",
    "--lag-sel-algo",
    "lag_method",
    type=click.Choice(LAG_SEL_CHOICES),
    default="partial_dcor",
    show_default=True,
    help="CEDAR lag importance method. --lag-sel-algo accepted for legacy.",
)
@click.option(
    "--lag-pvalue-method",
    type=click.Choice(LAG_PVALUE_CHOICES),
    default="t_test",
    help="CEDAR lag significance test: t_test (default, ~200x faster) or circular_shift (permutation, more accurate for AR data).",
)
@click.option(
    "--lag-alpha",
    type=_ALPHA_TYPE,
    default=0.05,
    help="CEDAR p-value threshold for lag significance (default: 0.05).",
)
@click.option(
    "--alpha-cond1",
    "--p-cond1",
    "alpha_cond1",
    type=_ALPHA_TYPE,
    default=0.05,
    help="CEDAR significance threshold for dependence test / Condition 1 (default: 0.05). --p-cond1 accepted for legacy.",
)
@click.option(
    "--alpha-cond2",
    "--p-cond2",
    "alpha_cond2",
    type=_ALPHA_TYPE,
    default=0.05,
    help="CEDAR significance threshold for independence test / Condition 2 (default: 0.05). --p-cond2 accepted for legacy.",
)
@click.option(
    "--include-lag0",
    is_flag=True,
    help="CEDAR include contemporaneous (lag-0) effects.",
)
@click.option(
    "--normalize",
    "--normalization",
    "normalize",
    type=click.Choice(["minmax", "zscore", "none"]),
    default="minmax",
    help="CEDAR data normalization before lag importance (default: minmax). --normalization accepted for legacy.",
)
@click.option(
    "--filter-children/--no-filter-children",
    "filter_children",
    default=True,
    help="CEDAR skip candidates whose dcor asymmetry indicates they are effects, not causes (default: on).",
)
@click.option(
    "--multi-lag/--no-multi-lag",
    "multi_lag",
    default=True,
    help="CEDAR test all significant lags per pair in importance order (default: on). --no-multi-lag restricts to top lag only.",
)
@click.option(
    "--multi-lag-keep",
    type=click.Choice(["first", "all"]),
    default="first",
    help="CEDAR multi-lag policy: first (stop at first accepted lag, default) or all (report every accepted lag, max recall).",
)
@click.option(
    "--target-var",
    type=str,
    default=None,
    help="CEDAR discover causes of a single target variable only (O(d) tests instead of O(d²)).",
)
@click.option(
    "--no-prune", is_flag=True, help="CEDAR skip MCI pruning pass after discovery."
)
@click.option(
    "--include-autoreg/--no-autoreg",
    "include_autoreg",
    default=True,
    help="CEDAR add autoregressive self-loops Xi(t-k)→Xi(t) for the detected AR order of each variable (default: on).",
)
@click.option(
    "--assume-ar1",
    "assume_ar1",
    is_flag=True,
    help="CEDAR skip AR order estimation and use standard AR(1) Cond2 for all variables — backward-compatible with original SyPI (Mastakouri et al. 2021) behavior.",
)
@click.option(
    "--gate-threshold",
    type=str,
    default="auto",
    callback=_parse_gate_threshold,
    help="Gate threshold for GRACE: 'auto' (default), 'li', or a number.",
)
@click.option(
    "--grow-rounds",
    type=int,
    default=None,
    help="GRACE/REAP grow rounds: re-test lagged pairs the candidate graph missed and "
    "refine again (0 = off; default 1 for GRACE, 3 for REAP).",
)
@click.option(
    "--effect-floor",
    type=float,
    default=None,
    help="GRACE minimum edge effect (adjusted partial R^2) on grow admission and final "
    "edges; default the library's EFFECT_FLOOR (~0.0198); 0 turns it off.",
)
@click.option(
    "--ar-path/--no-ar-path",
    default=None,
    help="GRACE (--refine gates): ungated autoregressive head, self-loops decided by an "
    "F-test. Default on when --max-lag >= 1.",
)
@click.option(
    "--lambda-rule",
    type=click.Choice(["xcorr", "density", "dT"]),
    default=None,
    help="GRACE (--refine gates): closed-form rule for the L0 strength. Default xcorr.",
)
@click.option(
    "--refine",
    type=click.Choice(["gates", "shrink"]),
    default=None,
    help="GRACE refinement: 'gates' (neural gated model, default) or 'shrink' "
    "(regression-based backward elimination, i.e. REAP; same as --algorithm reap).",
)
@click.option(
    "--shrink-effect-floor",
    type=str,
    default=None,
    help="REAP: prune lagged cross edges with a small unique effect "
    "after the shrink: 'adaptive' (per target, below max(0.01, 0.2 x its strongest "
    "edge's adjusted partial R^2); for long series) or a fixed floor in [0, 1).",
)
@click.option(
    "--contemporaneous",
    is_flag=True,
    default=False,
    help="REAP: also find contemporaneous (lag-0) edges with "
    "CDNOTS+, lagged edges pinned to REAP's selection. Unoriented lag-0 "
    "edges stay 'o-o' in edge_marks.npy (estimated_graph.npy drops them).",
)
@click.option(
    "--stability-threshold",
    type=float,
    default=0.6,
    help="Stability threshold for GRACE-SS.",
)
@click.option(
    "--lambda-value",
    type=float,
    default=None,
    help="BIC penalty, larger = sparser. LGES and TGES: the absolute penalty per "
    "parameter (default 0.5*log(n)). GES: a multiplier on log(n) (default 0.5).",
)
@click.option(
    "--lges-mode",
    type=click.Choice(["lges", "lges-safe", "ges"]),
    default=None,
    help="LGES and TGES: insert strategy (default lges).",
)
@click.option(
    "--cv-folds",
    type=int,
    default=None,
    help="LASSO-VAR: cross-validation folds for the LASSO penalty (default 5).",
)
@click.option(
    "--coef-threshold",
    type=float,
    default=None,
    help="VARLiNGAM and Granger: minimum absolute coefficient for an edge "
    "(default 0.05 for VARLiNGAM; any non-zero coefficient for Granger).",
)
@click.option("--max-epochs", type=int, default=150, help="Training epochs (GRACE).")
@click.option(
    "--batch-size", type=int, default=None, help="Batch size (GRACE, auto if omitted)."
)
@click.option(
    "--patience", type=int, default=20, help="Early stopping patience (GRACE)."
)
@click.option(
    "--ground-truth",
    type=click.Path(exists=True),
    default=None,
    help="Path to ground truth .npy for instant evaluation.",
)
@click.option("--save-plot/--no-plot", default=True, help="Save plot images.")
@click.option(
    "--plot-format",
    type=click.Choice(PLOT_FORMAT_CHOICES),
    default="png",
    help="Plot format.",
)
@click.option(
    "--var-names", type=str, default=None, help="Comma-separated variable names."
)
@_index_col_option
@click.option(
    "--impute",
    type=click.Choice(["pairwise_complete", "var_em", "causal_iterative", "mi"]),
    default=None,
    help=(
        "Missing-value strategy. Works with cdnots, cdnots+, cedar, grace, grace-ss "
        "and reap; pcmci and pcmciplus take pairwise_complete, mi and var_em; "
        "lpcmci, lges, tges, ges, lasso-var, granger and varlingam take var_em "
        "only. 'pairwise_complete': CI tests drop NaN rows per test. "
        "'mi': multiple imputation (Bayesian VAR), every CI test pooled "
        "over m imputed copies (cdnots, cdnots+, pcmci, pcmciplus; cedar "
        "experimental; parcorr, or gcm / "
        "pcm experimental; nonlinear tests with experimental pooled p-values; "
        "assumes MAR and a roughly stationary linear-Gaussian "
        "series, also with a nonlinear test; measured cost at m=10 ~14x complete "
        "case with parcorr, 3-26x with raft, 12-65x with rcot). With gaps, a "
        "CI query with too few complete rows is skipped (kept as an "
        "adjacency), not read as independence. 'var_em': fill via VAR-EM "
        "before discovery. "
        "'causal_iterative': VAR-EM + Markov-blanket Ridge (cdnots only)."
    ),
)
@click.option(
    "--impute-kwargs",
    type=str,
    default=None,
    help=(
        'JSON dict of kwargs for the imputer, e.g. \'{"p": 2, "max_iter": 5}\' '
        "for var_em; causal_iterative takes e.g. '{\"n_iter\": 3}'; mi takes "
        '\'{"m": 10, "seed": 0, "n_lags": 2, "n_sweeps": 50, "ridge": 1.0}\' '
        '(seed defaults to the global --seed); "pooling" defaults to "auto" '
        "(Rubin's rules for parcorr/gcm/pcm; experimental D2 with a warning for "
        'the nonlinear tests, "licht_rubin" by name). The resolved values are '
        "written to summary.json as impute_info."
    ),
)
@click.option(
    "--json",
    "output_json",
    is_flag=True,
    default=False,
    help="Echo the run summary (incl. an edge list) as JSON to stdout.",
)
@click.option(
    "--report",
    "report_path",
    type=click.Path(dir_okay=False),
    default=None,
    help=(
        "Also write a one-file HTML report (settings, data health, graph, edge "
        "table, and a p-value plot when p-values were saved: --pvalues, or "
        "REAP's edge_pvalue) to this path, e.g. out.html."
    ),
)
@click.option(
    "--report-interactive",
    "report_interactive",
    default=None,
    metavar="offline|cdn|PATH",
    help=(
        "Also embed the interactive graph viewer in the --report page. "
        "'offline' inlines Cytoscape.js (downloaded once and cached), so the "
        "report stays one file that opens without a network; 'cdn' loads it "
        "from the CDN when the page is opened; a PATH to a local "
        "cytoscape.min.js inlines that file. Off by default."
    ),
)
@click.option(
    "--report-preview",
    "report_preview",
    is_flag=True,
    default=False,
    help=(
        "Also show the data's first and last 5 rows in the --report page. Off "
        "by default: the report's data summary is aggregates only, and the "
        "preview puts raw values in the file."
    ),
)
@click.option(
    "--pvalues/--no-pvalues",
    "want_pvalues",
    default=False,
    help=(
        "Return per-edge p-values (CDNOTS family and CEDAR). Off by default "
        "as a memory safeguard for very high-dimensional data; safe to enable "
        "on low/moderate d."
    ),
)
@click.option(
    "--explain",
    "explain_edges",
    multiple=True,
    metavar="EDGE",
    help=(
        "Explain why an edge is present or absent and how it was oriented, "
        'e.g. --explain "X->Y@1" (or "X->Y" for every lag); repeatable. '
        "CDNOTS, CDNOTS+ and CEDAR only. For the CDNOTS family the CI-test "
        "p-values are recorded (as with --pvalues), but pvalues.npy is only "
        "written with --pvalues. Printed and written to explanations.txt."
    ),
)
@click.option(
    "--validate",
    "do_validate",
    is_flag=True,
    default=False,
    help=(
        "After discovery, run a contiguous-window bootstrap-stability check and "
        "annotate each edge with its persistence (fraction of windows it recurs). "
        "Not supported for GRACE. Measures sampling robustness, not correctness."
    ),
)
@click.option(
    "--n-bootstrap",
    type=int,
    default=20,
    help="Number of bootstrap windows for --validate (default 20).",
)
@click.option(
    "--window-frac",
    type=float,
    default=0.6,
    help="Window size as a fraction of T for --validate (default 0.6).",
)
@click.option(
    "--knowledge",
    "knowledge_path",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "JSON file of background knowledge (forbidden/required edges, "
        "exogenous/sink variables, tiers, ancestor constraints), read with "
        "CausalKnowledge.from_dict. Supported by cdnots, cdnots+, cedar, pcmci, "
        "pcmciplus, lges, tges, ges, grace and reap; constraint kinds an "
        "algorithm does not enforce are refused. Recorded in summary.json with a "
        "check of the result against it."
    ),
)
@click.pass_context
def discover(
    ctx,
    data,
    algorithm,
    ci_test,
    ci_backend,
    max_lag,
    alpha,
    allowed_lags,
    lag_list,
    include_c,
    c_preset,
    stable,
    max_degree,
    lag_method,
    lag_pvalue_method,
    lag_alpha,
    alpha_cond1,
    alpha_cond2,
    include_lag0,
    normalize,
    filter_children,
    multi_lag,
    multi_lag_keep,
    target_var,
    no_prune,
    include_autoreg,
    assume_ar1,
    gate_threshold,
    grow_rounds,
    effect_floor,
    ar_path,
    lambda_rule,
    refine,
    shrink_effect_floor,
    contemporaneous,
    stability_threshold,
    lambda_value,
    lges_mode,
    cv_folds,
    coef_threshold,
    max_epochs,
    batch_size,
    patience,
    ground_truth,
    save_plot,
    plot_format,
    var_names,
    index_col,
    impute,
    impute_kwargs,
    output_json,
    report_path,
    report_interactive,
    report_preview,
    want_pvalues,
    explain_edges,
    do_validate,
    n_bootstrap,
    window_frac,
    knowledge_path,
):
    """Run causal discovery on a time series file (CSV, TSV, parquet, or feather)."""
    json_stdout = _json_only_stdout(ctx) if output_json else None
    if lag_list is not None:
        raise click.UsageError(
            "--lag-list was removed: the search window is always the contiguous "
            "0..--max-lag and graphs are indexed by real lag. Use --allowed-lags "
            f"{lag_list} to allow cross-variable lagged edges only at those lags "
            "(--max-lag defaults to the largest)."
        )
    allowed_parsed = None
    if allowed_lags is not None:
        try:
            allowed_parsed = _parse_comma_list(allowed_lags, int)
        except ValueError:
            raise click.BadParameter(
                f"expected comma-separated integers, got {allowed_lags!r}",
                param_hint="--allowed-lags",
            ) from None
        if not allowed_parsed:
            raise click.BadParameter(
                "give at least one lag", param_hint="--allowed-lags"
            )
    if report_path is not None:
        # Fail now, not after a long run whose report could not be written.
        parent = os.path.dirname(os.path.abspath(report_path))
        if not os.path.isdir(parent):
            raise click.BadParameter(
                f"directory {parent!r} does not exist", param_hint="--report"
            )
    if report_preview and report_path is None:
        raise click.UsageError("--report-preview needs --report PATH.")
    report_js = None
    if report_interactive is not None:
        if report_path is None:
            raise click.UsageError("--report-interactive needs --report PATH.")
        from .report import _viewer_js

        # Resolved (and, offline, downloaded) before the run, so a missing
        # library stops here rather than after a long run.
        try:
            report_js = _viewer_js(report_interactive)
        except (RuntimeError, FileNotFoundError) as e:
            raise click.BadParameter(str(e), param_hint="--report-interactive")
    explain_specs = _parse_explain(explain_edges, algorithm)
    if algorithm == "reap":
        # REAP is GRACE's regression-based refinement (run_reap = refine="shrink").
        if refine == "gates":
            raise click.BadParameter(
                "--refine gates contradicts --algorithm reap (REAP is the "
                "regression-based refinement); use --algorithm grace for the gates.",
                param_hint="--refine",
            )
        refine = "shrink"
    elif refine is None:
        refine = "gates"
    is_grace = algorithm in ("grace", "reap")
    kn = _load_knowledge(knowledge_path, algorithm, allowed_parsed)
    # --max-lag defaults to the largest allowed lag, wherever allowed_lags came
    # from (--allowed-lags, --knowledge, or both intersected), as in the API.
    eff_allowed = kn.get_allowed_lags() if kn is not None else None
    if eff_allowed:
        top = max(eff_allowed)
        if ctx.get_parameter_source("max_lag") == click.core.ParameterSource.DEFAULT:
            max_lag = top
        elif top > max_lag:
            raise click.BadParameter(
                f"lag {top} exceeds --max-lag {max_lag}; raise --max-lag or drop "
                "the lag",
                param_hint="--allowed-lags" if allowed_parsed else "--knowledge",
            )
    if impute == "mi" and algorithm not in (
        "cdnots",
        "cdnots+",
        "cedar",
        "pcmci",
        "pcmciplus",
    ):
        raise click.BadParameter(
            f"--impute mi is supported for --algorithm cdnots, cdnots+, cedar, "
            f"pcmci and pcmciplus only "
            f"(got --algorithm {algorithm}).",
            param_hint="--impute",
        )
    if algorithm == "cedar" and lag_pvalue_method == "t_test":
        from .cedar.lag_selection import T_TEST_LAG_METHODS

        if lag_method not in T_TEST_LAG_METHODS:
            raise click.BadParameter(
                f"--lag-method {lag_method} has no t-test null distribution; "
                "use --lag-pvalue-method circular_shift.",
                param_hint="--lag-pvalue-method",
            )
    if alpha is None:
        # Each engine's own default: CDNOTS+ runs at 0.01, like run_cdnots_plus.
        alpha = 0.01 if algorithm == "cdnots+" else 0.05
    # dfcit sizes its shuffle null for the threshold its unconditional tests
    # face; in Cedar those are Cond1 only (Cond2 accepts on p >= alpha_cond2).
    ci_alpha = alpha_cond1 if algorithm == "cedar" else alpha
    if algorithm in _TIGRAMITE_ALGORITHMS:
        # Tigramite tests at its wrapper's levels (PCMCI+: pc_alpha=0.01 unless
        # --alpha), not the generic 0.05 above: size dfcit for the smallest.
        from . import tigramite_discovery as _tdm
        from .tigramite_result import _TIGRAMITE_METHODS as _TM
        from .tigramite_result import _min_threshold

        _given = ctx.get_parameter_source("alpha") != click.core.ParameterSource.DEFAULT
        _fn, _key = _TM[algorithm]
        ci_alpha = _min_threshold(
            _tdm, _fn, algorithm, _key, alpha if _given else None, {}
        )
    # Checked before the run: temporal_bootstrap and the ground-truth scoring
    # used to raise these only after discovery had finished.
    if do_validate and n_bootstrap < 1:
        raise click.BadParameter(
            f"must be a positive integer, got {n_bootstrap}.",
            param_hint="--n-bootstrap",
        )
    if do_validate and not (np.isfinite(window_frac) and 0.0 < window_frac < 1.0):
        raise click.BadParameter(
            f"must be a finite number in the open interval (0, 1), got {window_frac}.",
            param_hint="--window-frac",
        )
    if ground_truth is not None:
        try:
            try:
                # Memory-mapped, so only the header of a real .npy is read here;
                # the scoring after the run loads it again.
                _gt_check = np.load(ground_truth, mmap_mode="r")
            except ValueError:
                # e.g. an empty array, which cannot be memory-mapped
                _gt_check = np.load(ground_truth)
        except Exception as exc:
            raise click.BadParameter(
                f"could not read {ground_truth!r} as a NumPy .npy array "
                f"({type(exc).__name__}: {exc})",
                param_hint="--ground-truth",
            ) from None
        if not isinstance(_gt_check, np.ndarray):
            # np.load returns an NpzFile for a .npz archive; close its handle.
            if hasattr(_gt_check, "close"):
                _gt_check.close()
            raise click.BadParameter(
                f"{ground_truth!r} is a .npz archive (or not a single array); "
                "save the graph alone with np.save(path, graph) and pass that "
                ".npy file.",
                param_hint="--ground-truth",
            )
        _gt_shape = _gt_check.shape
        del _gt_check
        if len(_gt_shape) != 3:
            raise click.BadParameter(
                "must be a (N, N, max_lag + 1) graph array, got shape " f"{_gt_shape}.",
                param_hint="--ground-truth",
            )
    if do_validate and algorithm in ("grace", "grace-ss", "reap"):
        raise click.BadParameter(
            "--validate is not supported for GRACE or REAP (re-running the "
            "refinement over many windows is impractical). Re-run the stability "
            "check with --algorithm cdnots or cedar.",
            param_hint="--validate",
        )
    if do_validate and algorithm not in _BUILTIN_ALGORITHMS:
        # The bootstrap re-discovery closure below only special-cases
        # cdnots/cdnots+ and otherwise re-runs CEDAR -- correct for the
        # built-in fallback (nothing else reaches it), but wrong for a
        # plugin: it would silently annotate the plugin's edges with CEDAR's
        # persistence values instead of the plugin's own.
        raise click.BadParameter(
            f"--validate is not supported for third-party algorithm {algorithm!r} "
            "(the stability bootstrap only knows how to re-run the built-in "
            "algorithms). Re-run the stability check with --algorithm cdnots or "
            "cedar, or bootstrap the plugin directly with "
            "causalts.bootstrap.temporal_bootstrap.",
            param_hint="--validate",
        )
    if want_pvalues and algorithm in ("grace", "grace-ss", "reap"):
        raise click.BadParameter(
            "--pvalues is not supported for GRACE or REAP (gates emit continuous "
            "gate values; REAP always writes edge_pvalue.npy). Re-run "
            "with --algorithm cdnots or cedar for CI-test p-values.",
            param_hint="--pvalues",
        )
    if refine != "gates" and not is_grace:
        raise click.BadParameter(
            f"--refine {refine} applies only to --algorithm grace "
            f"(got --algorithm {algorithm}).",
            param_hint="--refine",
        )
    if contemporaneous and (not is_grace or refine != "shrink"):
        raise click.BadParameter(
            "--contemporaneous applies only to --algorithm reap (or --algorithm grace "
            "--refine shrink) "
            f"(got --algorithm {algorithm} --refine {refine}).",
            param_hint="--contemporaneous",
        )
    if grow_rounds and not is_grace:
        raise click.BadParameter(
            f"--grow-rounds applies only to --algorithm grace or reap "
            f"(got --algorithm {algorithm}).",
            param_hint="--grow-rounds",
        )
    for flag, value in (("--ar-path", ar_path), ("--lambda-rule", lambda_rule)):
        if value is not None and not is_grace:
            raise click.BadParameter(
                f"{flag} applies only to --algorithm grace (got --algorithm {algorithm}).",
                param_hint=flag,
            )
    if effect_floor is not None and not is_grace:
        raise click.BadParameter(
            f"--effect-floor applies only to --algorithm grace "
            f"(got --algorithm {algorithm}).",
            param_hint="--effect-floor",
        )
    if shrink_effect_floor is not None:
        if not is_grace or refine != "shrink":
            raise click.BadParameter(
                "--shrink-effect-floor applies only to --algorithm reap (or --algorithm "
                "grace --refine shrink) "
                f"(got --algorithm {algorithm} --refine {refine}).",
                param_hint="--shrink-effect-floor",
            )
        if shrink_effect_floor != "adaptive":
            try:
                shrink_effect_floor = float(shrink_effect_floor)
            except ValueError:
                shrink_effect_floor = -1.0
            if not 0 <= shrink_effect_floor < 1:
                raise click.BadParameter(
                    "--shrink-effect-floor must be 'adaptive' or a number in [0, 1).",
                    param_hint="--shrink-effect-floor",
                )
    if algorithm == "reap" and effect_floor is not None:
        # run_reap's effect_floor is REAP's own floor; the CLI keeps the two flags.
        raise click.BadParameter(
            "--effect-floor is GRACE's floor; REAP's floor is --shrink-effect-floor "
            "('adaptive' or a number in [0, 1)).",
            param_hint="--effect-floor",
        )
    if is_grace and refine == "shrink":
        # --device is not listed: the CDNOTS skeleton's CI test still uses it.
        ignored = [
            flag
            for flag, value, default in (
                ("--gate-threshold", gate_threshold, "auto"),
                ("--max-epochs", max_epochs, 150),
                ("--batch-size", batch_size, None),
                ("--patience", patience, 20),
                ("--effect-floor", effect_floor, None),
                ("--ar-path", ar_path, None),
                ("--lambda-rule", lambda_rule, None),
            )
            if value != default
        ]
        if ignored:
            _log(
                ctx,
                f"Warning: {', '.join(ignored)} {'has' if len(ignored) == 1 else 'have'} "
                "no effect with REAP (nothing is trained); ignoring."
                + (
                    " REAP's floor is --shrink-effect-floor."
                    if "--effect-floor" in ignored
                    else ""
                ),
            )
    is_baseline = algorithm in _BASELINE_ALGORITHMS
    baseline_kw = {}
    for flag, value, owners, key in (
        ("--lambda-value", lambda_value, ("lges", "tges", "ges"), "lambda_value"),
        ("--lges-mode", lges_mode, ("lges", "tges"), "mode"),
        ("--cv-folds", cv_folds, ("lasso-var",), "cv_folds"),
        ("--coef-threshold", coef_threshold, ("varlingam", "granger"), "threshold"),
    ):
        if value is None:
            continue
        if algorithm not in owners:
            raise click.BadParameter(
                f"{flag} applies only to --algorithm {' or '.join(owners)} "
                f"(got --algorithm {algorithm}).",
                param_hint=flag,
            )
        baseline_kw[key] = value
    if is_baseline:
        # Score-based methods: no CI test, no C node, no alpha.
        explicit = [
            flag
            for flag, param in (
                ("--ci-test", "ci_test"),
                ("--c-preset", "c_preset"),
                ("--alpha", "alpha"),
            )
            if ctx.get_parameter_source(param) != click.core.ParameterSource.DEFAULT
        ]
        if (
            include_c
            and ctx.get_parameter_source("include_c")
            != click.core.ParameterSource.DEFAULT
        ):
            explicit.append("--include-c")
        if want_pvalues:
            explicit.append("--pvalues")
        if impute in ("pairwise_complete", "causal_iterative"):
            explicit.append(f"--impute {impute}")
        if explicit:
            raise click.BadParameter(
                f"{', '.join(explicit)} {'does' if len(explicit) == 1 else 'do'} not "
                f"apply to --algorithm {algorithm}: it takes no CI test, C node, "
                "significance level or p-values, and needs complete "
                "data (use --impute var_em to fill missing values). Drop "
                f"{'it' if len(explicit) == 1 else 'them'}.",
                param_hint=explicit[0],
            )
        if algorithm in ("lasso-var", "granger") and max_lag < 1:
            raise click.BadParameter(
                f"--algorithm {algorithm} finds lagged edges only and needs "
                f"--max-lag >= 1 (got {max_lag}).",
                param_hint="--max-lag",
            )
        if algorithm == "varlingam" and max_lag < 1:
            raise click.BadParameter(
                "--algorithm varlingam fits a VAR and needs at least one lag "
                f"(--max-lag >= 1, got {max_lag}).",
                param_hint="--max-lag",
            )
        include_c = False
    # Algorithm-specific flags the chosen algorithm never reads: warn, as
    # generate does, instead of dropping them silently (the run is unchanged).
    # REAP's untrained GRACE flags are reported above.
    _cedar = ("cedar",)
    _trained = ("grace", "reap", "grace-ss")
    flag_owners = (
        ("--lag-method", "lag_method", _cedar),
        ("--lag-pvalue-method", "lag_pvalue_method", _cedar),
        ("--lag-alpha", "lag_alpha", _cedar),
        ("--alpha-cond1", "alpha_cond1", _cedar),
        ("--alpha-cond2", "alpha_cond2", _cedar),
        ("--include-lag0", "include_lag0", _cedar),
        ("--normalize", "normalize", _cedar),
        ("--filter-children/--no-filter-children", "filter_children", _cedar),
        ("--multi-lag/--no-multi-lag", "multi_lag", _cedar),
        ("--multi-lag-keep", "multi_lag_keep", _cedar),
        ("--target-var", "target_var", _cedar),
        ("--no-prune", "no_prune", _cedar),
        ("--include-autoreg/--no-autoreg", "include_autoreg", _cedar),
        ("--assume-ar1", "assume_ar1", _cedar),
        ("--stable", "stable", ("cdnots",)),
        ("--max-degree", "max_degree", ("cdnots", "cdnots+")),
        ("--gate-threshold", "gate_threshold", ("grace", "reap")),
        ("--max-epochs", "max_epochs", _trained),
        ("--batch-size", "batch_size", _trained),
        ("--patience", "patience", _trained),
        ("--stability-threshold", "stability_threshold", ("grace-ss",)),
    )
    unused = [
        flag
        for flag, param, owners in flag_owners
        if algorithm not in owners
        and ctx.get_parameter_source(param) != click.core.ParameterSource.DEFAULT
    ]
    if not do_validate:
        unused += [
            flag
            for flag, param in (
                ("--n-bootstrap", "n_bootstrap"),
                ("--window-frac", "window_frac"),
            )
            if ctx.get_parameter_source(param) != click.core.ParameterSource.DEFAULT
        ]
    if unused:
        owner_of = {flag: owners for flag, _, owners in flag_owners}
        detail = "; ".join(
            (
                f"{flag} is for --algorithm {' / '.join(owner_of[flag])}"
                if flag in owner_of
                else f"{flag} is for --validate"
            )
            for flag in unused
        )
        _log(
            ctx,
            f"Warning: {', '.join(unused)} {'has' if len(unused) == 1 else 'have'} "
            f"no effect with --algorithm {algorithm} ({detail}); ignoring.",
        )
    is_tigramite = algorithm in _TIGRAMITE_ALGORITHMS
    if (
        ci_test in _TIGRAMITE_ONLY_CI_TESTS or ci_test.startswith("tigramite:")
    ) and not is_tigramite:
        raise click.BadParameter(
            f"{ci_test} is a tigramite CI test; it runs only with --algorithm "
            f"{'/'.join(_TIGRAMITE_ALGORITHMS)}.",
            param_hint="--ci-test",
        )
    tigramite_kw = {}
    if is_tigramite:
        # Tigramite: no C node; complete data only.
        explicit = [
            flag
            for flag, param in (("--c-preset", "c_preset"),)
            if ctx.get_parameter_source(param) != click.core.ParameterSource.DEFAULT
        ]
        if (
            include_c
            and ctx.get_parameter_source("include_c")
            != click.core.ParameterSource.DEFAULT
        ):
            explicit.append("--include-c")
        # run_pcmci / run_pcmciplus handle pairwise_complete and mi themselves;
        # run_lpcmci has no impute= (var_em is applied before it runs).
        if impute == "causal_iterative" or (
            impute == "pairwise_complete" and algorithm == "lpcmci"
        ):
            explicit.append(f"--impute {impute}")
        if explicit:
            raise click.BadParameter(
                f"{', '.join(explicit)} {'does' if len(explicit) == 1 else 'do'} not "
                f"apply to --algorithm {algorithm} (no C node; "
                "missing values: --impute var_em, or for pcmci / pcmciplus also "
                "pairwise_complete or mi).",
                param_hint=explicit[0],
            )
        if ctx.get_parameter_source("alpha") != click.core.ParameterSource.DEFAULT:
            tigramite_kw["alpha"] = alpha
        include_c = False
    if is_grace and refine == "shrink" and impute == "pairwise_complete":
        raise click.BadParameter(
            "REAP needs complete data; use --impute var_em.",
            param_hint="--impute",
        )
    from matplotlib import pyplot as plt

    t0 = _time.time()
    device = ctx.obj["device"]
    var_name_list = _parse_comma_list(var_names)

    if kn is not None:
        if is_baseline:
            baseline_kw["knowledge"] = kn
        elif is_tigramite:
            tigramite_kw["knowledge"] = kn

    _log(ctx, f"Reading data from {data}")
    # Checked before the output directory exists, so a bad file leaves nothing.
    df = _read_numeric_data(data, index_col)
    _apply_var_names(df, var_name_list)
    # The data as loaded: --report describes it, not a var_em-imputed copy.
    df_input = df
    _check_explain_names(explain_specs, list(df.columns), include_c, c_preset)
    if target_var is not None and algorithm == "cedar" and target_var not in df.columns:
        raise click.BadParameter(
            f"{target_var!r} is not a column of the data; columns: {list(df.columns)}.",
            param_hint="--target-var",
        )
    # temporal_bootstrap's own minimum window, checked on the same row count
    # (the imputation before the bootstrap keeps every row).
    if do_validate and int(len(df) * window_frac) < 10:
        raise click.BadParameter(
            f"int({len(df)} * {window_frac}) = {int(len(df) * window_frac)} rows per "
            "window is below the minimum of 10; increase it or use more data.",
            param_hint="--window-frac",
        )
    if target_var is not None and algorithm != "cedar":
        _log(
            ctx,
            f"Warning: --target-var applies only to --algorithm cedar; it is "
            f"ignored with --algorithm {algorithm}.",
        )
    _check_knowledge_names(
        kn,
        df.columns,
        range(max_lag + 1),
        algorithm=algorithm,
        include_lag0=include_lag0,
    )
    outdir = _make_output_dir(ctx.obj["output_dir"], f"discover_{algorithm}")
    var_name_list = list(df.columns)

    _log(ctx, f"Data shape: {df.shape}, variables: {var_name_list}")
    _log(
        ctx,
        f"Algorithm: {algorithm}, CI test: {None if is_baseline else ci_test}, "
        f"max_lag: {max_lag}"
        + (
            f" (cross-variable lags {allowed_parsed})"
            if allowed_parsed is not None
            else ""
        ),
    )

    from .tigramite_result import TIGRAMITE_PARCORR, is_tigramite_ci_test

    # With a PCMCI algorithm a causal-ts name (the default parcorr included)
    # runs the causal-ts test; tigramite:<name> or a tigramite-only name runs
    # tigramite's own.
    tigramite_native_ci = is_tigramite and is_tigramite_ci_test(ci_test)
    tigramite_ci_name = ci_test
    # With --impute mi on data with gaps, run_pcmci / run_pcmciplus swap
    # tigramite's parcorr for a Rubin-pooled causal-ts ParCorr.
    tigramite_mi_pooled = (
        tigramite_native_ci
        and tigramite_ci_name == TIGRAMITE_PARCORR
        and impute == "mi"
        and bool(df.isna().any().any())
    )
    if tigramite_native_ci and not tigramite_mi_pooled and device is not None:
        _log(ctx, f"Note: --device {device} does not apply to tigramite's CI tests.")

    def _mi_pooled_parcorr(data):
        # impute="mi" runs tigramite's ParCorr as pooled causal-ts ParCorr copies:
        # built here (main run and --validate windows) so --device and
        # --ci-backend reach it. The built-in class, not the registry entry: a
        # test registered over "parcorr" is not tigramite's ParCorr.
        from .ci_tests.parcorr import ParCorr

        try:
            return ParCorr(data, device=device, backend=ci_backend or "auto")
        except ImportError as e:  # --ci-backend torch without torch
            raise click.ClickException(str(e)) from e

    if tigramite_mi_pooled:
        ci = _mi_pooled_parcorr(df.to_numpy(dtype=float))
    elif is_baseline or tigramite_native_ci:
        ci = None
    elif resolve_ci_test(ci_test).auto_discrete_cols:
        if algorithm in ("cedar", "grace-ss"):
            raise click.BadParameter(
                f"{ci_test} is not supported with --algorithm {algorithm} "
                "(it does not track which columns are discrete); use cdnots, "
                "cdnots+, grace or reap.",
                param_hint="--ci-test",
            )
        # Discrete columns are detected from the real data.
        ci = _make_ci_test(
            ci_test,
            df.to_numpy(dtype=float),
            device,
            seed=ctx.obj["seed"],
            alpha=ci_alpha,
            backend=ci_backend,
        )
    else:
        placeholder = np.zeros((2, 2))
        ci = _make_ci_test(
            ci_test,
            placeholder,
            device,
            seed=ctx.obj["seed"],
            alpha=ci_alpha,
            backend=ci_backend,
        )

    import json as _json

    _impute_kwargs = {}
    if impute_kwargs:
        try:
            _impute_kwargs = _json.loads(impute_kwargs)
        except _json.JSONDecodeError as e:
            raise click.BadParameter(
                f"--impute-kwargs must be valid JSON: {e}", param_hint="--impute-kwargs"
            )
        if not isinstance(_impute_kwargs, dict):
            raise click.BadParameter(
                "--impute-kwargs must be a JSON object", param_hint="--impute-kwargs"
            )
    if impute in ("var_em", "mi", "causal_iterative"):
        # Every imputer refuses a column with no observed value; say so here
        # instead of letting each engine's ValueError surface as a traceback.
        _all_nan = df.columns[df.isna().all().to_numpy()]
        if len(_all_nan):
            raise click.ClickException(
                f"--impute {impute}: no observed values in column(s) "
                f"{list(_all_nan)}; drop or fill them before imputing."
            )
    if impute == "mi" and "seed" not in _impute_kwargs and ctx.obj["seed"] is not None:
        # The global --seed seeds the imputation too, unless overridden.
        _impute_kwargs = {**_impute_kwargs, "seed": ctx.obj["seed"]}

    _audited = None  # the result checked against --knowledge
    # The result object of whichever branch runs; its to_marks() becomes
    # edge_marks.npy and the per-edge "mark" in --json (#276).
    _marks_res = None
    ran_execution = None  # device record of the copy an engine ran, if it kept one
    summary = {
        "algorithm": algorithm,
        "ci_test": None if is_baseline else ci_test,
        # --ci-backend does not reach tigramite's own tests
        "ci_backend": (
            None
            if is_baseline or (tigramite_native_ci and not tigramite_mi_pooled)
            else ci_backend
        ),
        "data_file": os.path.abspath(data),
        "data_shape": list(df.shape),
        "index_col": index_col,
        "var_names": var_name_list,
        "max_lag": max_lag,
        "allowed_lags": None if kn is None else kn.get_allowed_lags(),
        "alpha": None if is_baseline else alpha,
        "seed": ctx.obj["seed"],
        "device": str(device),
        "timestamp": datetime.now().isoformat(),
        "output_files": {},
    }

    # GRACE builds the candidate-graph test itself, on its transformed data: pass
    # an explicit --ci-test / --device / --ci-backend through, else let it pick
    # (and record that it did).
    grace_ci_kw = {}
    grace_built = []  # the tests GRACE built through the factory below
    if is_grace or algorithm == "grace-ss":
        if (
            ctx.get_parameter_source("ci_test") == click.core.ParameterSource.DEFAULT
            and device is None
            and ci_backend == "auto"
        ):
            summary["ci_test"] = "parcorr"

            def _grace_ci(data, **kw):
                # GRACE's own default (the registry's "parcorr", built with
                # GRACE's arguments), kept so the summary can record it
                built = create_ci_test("parcorr", data, **kw)
                grace_built.append(built)
                return built

            grace_ci_kw["ci_test_class"] = _grace_ci
        else:

            def _grace_ci(data, **_):
                built = _make_ci_test(
                    ci_test,
                    data,
                    device,
                    seed=ctx.obj["seed"],
                    alpha=ci_alpha,
                    backend=ci_backend,
                )
                grace_built.append(built)
                return built

            grace_ci_kw["ci_test_class"] = _grace_ci
        # ``ci`` is not the test GRACE ran; record the one it built, if any.
        ci = None

    if impute is not None and algorithm not in (
        "cdnots",
        "cdnots+",
        "cedar",
        "grace",
        "grace-ss",
        "reap",
        *_BASELINE_ALGORITHMS,
        *_TIGRAMITE_ALGORITHMS,
    ):
        _log(
            ctx,
            f"Warning: --impute is not supported for {algorithm}; ignoring.",
        )
        impute = None

    # C-node names of the branch's result graph; None when it has no C columns
    # (GRACE and the others export the observed variables only).
    c_node_names = None
    # What --report needs beyond the saved files: lossless marks, REAP's cut.
    report_ctx = {}
    if algorithm in ("cdnots", "cdnots+"):
        label = "CDNOTS+" if algorithm == "cdnots+" else "CDNOTS"
        _log(ctx, f"Running {label}...")
        if impute is not None and impute != "pairwise_complete":
            _log(ctx, f"Imputation strategy: {impute}")
        from .cdnots.phase3_utils import run_cdnots, run_cdnots_plus

        fn = run_cdnots if algorithm == "cdnots" else run_cdnots_plus
        extra_kwargs = {"stable": stable} if algorithm == "cdnots" else {}
        res = fn(
            df=df,
            indep_test=ci,
            num_lags=max_lag,
            include_C=include_c,
            c_preset=c_preset,
            alpha=alpha,
            max_degree=max_degree,
            return_pvals=want_pvalues or bool(explain_specs),
            verbose=ctx.obj["verbose"] > 0,
            show_progress=not ctx.obj["quiet"],
            impute=impute,
            impute_kwargs=_impute_kwargs,
            knowledge=kn,
            **extra_kwargs,
        )
        _audited = res
        _marks_res = res

        np.save(os.path.join(outdir, "estimated_graph.npy"), res.cg_tig)
        summary["output_files"]["graph"] = "estimated_graph.npy"
        if report_path is not None:
            # cg_tig leaves out unoriented lag-0 pairs (CDNOTS+ drops them).
            try:
                report_ctx["marks"] = res.to_marks()
            except Exception as e:  # the report falls back to the saved graph
                _log(ctx, f"Warning: report uses the binary graph ({e})")
        if res.cg_tig.shape[0] > len(var_name_list):
            c_node_names = list(res.c_node_names or [])
        summary["include_C"] = include_c
        summary["c_node_names"] = _c_labels(res)
        if algorithm == "cdnots":
            summary["stable"] = stable
        summary["impute"] = impute
        summary["impute_kwargs"] = _impute_kwargs
        summary["impute_info"] = getattr(res, "impute_info", None)

        if res.pvalue_matrix is not None and want_pvalues:
            np.save(os.path.join(outdir, "pvalues.npy"), res.pvalue_matrix)
            summary["output_files"]["pvalues"] = "pvalues.npy"
        _explain(ctx, res, explain_specs, outdir, summary)

        if save_plot:
            try:
                # CdnotsResult.plot labels the C rows itself.
                plot_result = res.plot(
                    var_names=list(var_name_list), exclude_C=not include_c
                )
                fig = plot_result[0] if isinstance(plot_result, tuple) else plot_result
                if fig is not None:
                    fname = f"network.{plot_format}"
                    fig.savefig(
                        os.path.join(outdir, fname), dpi=150, bbox_inches="tight"
                    )
                    plt.close(fig)
                    summary["output_files"]["network_plot"] = fname
            except Exception as e:
                _log(ctx, f"Warning: could not save network plot: {e}")

        n_edges = int(res.cg_tig.astype(bool).sum())
        elapsed = _time.time() - t0
        summary["elapsed_seconds"] = round(elapsed, 1)
        summary["n_edges"] = n_edges
        _log(
            ctx,
            f"{label} complete. Graph shape: {res.cg_tig.shape}, {n_edges} edges, {elapsed:.1f}s",
        )

    elif algorithm == "cedar":
        _log(
            ctx,
            f"Running CEDAR (lag_method={lag_method}, alpha_cond1={alpha_cond1}, "
            f"alpha_cond2={alpha_cond2}, lag_pvalue_method={lag_pvalue_method})...",
        )
        from .cedar.discovery import run_cedar

        cedar_result = run_cedar(
            df=df,
            ci_test=ci,
            knowledge=kn,
            max_lag=max_lag,
            alpha_cond1=alpha_cond1,
            alpha_cond2=alpha_cond2,
            lag_method=lag_method,
            lag_pvalue_method=lag_pvalue_method,
            lag_alpha=lag_alpha,
            normalize=None if normalize == "none" else normalize,
            filter_children=filter_children,
            include_lag0=include_lag0,
            prune=not no_prune,
            multi_lag=multi_lag,
            multi_lag_keep=multi_lag_keep,
            target_var=target_var,
            verbose=ctx.obj["verbose"] > 0,
            impute=impute,
            impute_kwargs=_impute_kwargs,
            include_C=include_c,
            c_preset=c_preset,
            include_autoreg=include_autoreg,
            assume_ar1=assume_ar1,
        )
        _audited = cedar_result
        _marks_res = cedar_result

        graph = cedar_result.cg_tig
        np.save(os.path.join(outdir, "estimated_graph.npy"), graph)
        summary["output_files"]["graph"] = "estimated_graph.npy"
        if graph.shape[0] > len(var_name_list):
            c_node_names = list(cedar_result.c_node_names or [])

        if cedar_result.val_matrix is not None:
            np.save(os.path.join(outdir, "val_matrix.npy"), cedar_result.val_matrix)
            summary["output_files"]["val_matrix"] = "val_matrix.npy"

        if want_pvalues and cedar_result.pvalue_matrix is not None:
            np.save(os.path.join(outdir, "pvalues.npy"), cedar_result.pvalue_matrix)
            summary["output_files"]["pvalues"] = "pvalues.npy"
        # pvalue_matrix holds a placeholder 1.0 where CEDAR kept no edge and
        # outside searched_mask: the report reads those cells as untested.
        report_ctx["pvalue_mask"] = getattr(cedar_result, "searched_mask", None)
        report_ctx["cedar_pvalues"] = True
        _explain(ctx, cedar_result, explain_specs, outdir, summary)

        summary["lag_method"] = lag_method
        summary["lag_pvalue_method"] = lag_pvalue_method
        summary["lag_alpha"] = lag_alpha
        summary["alpha_cond1"] = alpha_cond1
        summary["alpha_cond2"] = alpha_cond2
        summary["include_lag0"] = include_lag0
        summary["normalize"] = normalize
        summary["filter_children"] = filter_children
        summary["multi_lag"] = multi_lag
        summary["multi_lag_keep"] = multi_lag_keep
        summary["pruned"] = not no_prune
        summary["impute"] = impute
        summary["impute_kwargs"] = _impute_kwargs
        summary["impute_info"] = getattr(cedar_result, "impute_info", None)
        summary["include_C"] = include_c
        summary["c_preset"] = c_preset
        summary["include_autoreg"] = include_autoreg
        summary["c_node_names"] = _c_labels(cedar_result)
        summary["assume_ar1"] = assume_ar1
        if cedar_result.ar_violations:
            summary["ar_violations"] = cedar_result.ar_violations
        if cedar_result.ar_order:
            summary["ar_order"] = {
                cedar_result.var_names[k]: v for k, v in cedar_result.ar_order.items()
            }

        if save_plot:
            try:
                result = cedar_result.plot()
                fig = result[0] if isinstance(result, tuple) else result
                if fig is not None:
                    fname = f"network.{plot_format}"
                    fig.savefig(
                        os.path.join(outdir, fname), dpi=150, bbox_inches="tight"
                    )
                    plt.close(fig)
                    summary["output_files"]["network_plot"] = fname
            except Exception as e:
                _log(ctx, f"Warning: could not save network plot: {e}")

        n_edges = int(graph.astype(bool).sum())
        elapsed = _time.time() - t0
        summary["elapsed_seconds"] = round(elapsed, 1)
        summary["n_edges"] = n_edges
        _log(
            ctx,
            f"CEDAR complete. Graph: {graph.shape}, {n_edges} edges, "
            f"n_tests={cedar_result.n_tests}, {elapsed:.1f}s",
        )

    elif is_grace:
        _log(
            ctx,
            (
                "Running REAP (regression-based refinement)..."
                if refine == "shrink"
                else "Running GRACE (gated refinement)..."
            ),
        )
        run_cdnots_gated = _grace_attr("run_cdnots_gated", neural=refine == "gates")
        grace_res = run_cdnots_gated(
            df=df,
            knowledge=kn,
            max_lag=max_lag,
            alpha=alpha,
            include_C=include_c,
            c_preset=c_preset,
            gate_threshold=gate_threshold,
            **({} if grow_rounds is None else {"grow_rounds": grow_rounds}),
            refine=refine,
            **({} if effect_floor is None else {"effect_floor": effect_floor}),
            shrink_effect_floor=shrink_effect_floor,
            **({} if ar_path is None or refine != "gates" else {"ar_path": ar_path}),
            **(
                {}
                if lambda_rule is None or refine != "gates"
                else {"lambda_rule": lambda_rule}
            ),
            contemporaneous=contemporaneous,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            device=device,
            verbose=not ctx.obj["quiet"],
            model_seed=ctx.obj["seed"],
            impute=impute,
            impute_kwargs=_impute_kwargs,
            **grace_ci_kw,
        )
        _audited = grace_res
        _marks_res = grace_res

        np.save(os.path.join(outdir, "estimated_graph.npy"), grace_res.cg_tig)
        summary["output_files"]["graph"] = "estimated_graph.npy"
        report_ctx["shrink_alpha"] = getattr(grace_res, "shrink_alpha", None)
        report_ctx["searched_mask"] = getattr(grace_res, "searched_mask", None)
        report_ctx["shrink_candidates"] = getattr(grace_res, "skeleton", None)
        if grace_res.gate_values is not None:
            np.save(os.path.join(outdir, "gate_values.npy"), grace_res.gate_values)
            summary["output_files"]["gate_values"] = "gate_values.npy"
        if getattr(grace_res, "effect_pruned", None) is not None:
            # edges the gates or the shrink kept that the effect floor removed
            np.save(os.path.join(outdir, "effect_pruned.npy"), grace_res.effect_pruned)
            summary["output_files"]["effect_pruned"] = "effect_pruned.npy"
        edge_strength = getattr(grace_res, "edge_strength", None)
        if edge_strength is not None:
            np.save(os.path.join(outdir, "edge_strength.npy"), edge_strength)
            np.save(os.path.join(outdir, "edge_pvalue.npy"), grace_res.edge_pvalue)
            summary["output_files"]["edge_strength"] = "edge_strength.npy"
            summary["output_files"]["edge_pvalue"] = "edge_pvalue.npy"
        if contemporaneous:
            np.save(os.path.join(outdir, "edge_marks.npy"), grace_res.to_marks())
            summary["output_files"]["edge_marks"] = "edge_marks.npy"
            summary["contemporaneous"] = True
            # --ci-test sets the candidate graph's test; lag-0 edges use this one
            summary["contemporaneous_test"] = "spline"
        summary["refine"] = refine
        if shrink_effect_floor is not None:
            summary["shrink_effect_floor"] = shrink_effect_floor
            summary["n_effect_pruned"] = grace_res.n_effect_pruned
        summary["gate_threshold"] = grace_res.gate_threshold
        summary["gate_threshold_rule"] = grace_res.gate_threshold_rule
        if getattr(grace_res, "grow_history", None):
            summary["grow_history"] = grace_res.grow_history
        summary["include_C"] = include_c
        summary["c_node_names"] = _c_labels(grace_res)
        if refine == "gates":
            summary["max_epochs"] = max_epochs
            summary["ar_path"] = getattr(grace_res, "ar_path", None)
            summary["lambda_rule"] = getattr(grace_res, "lambda_rule", None)

        if save_plot:
            try:
                result = grace_res.plot(var_names=var_name_list)
                fig = result[0] if isinstance(result, tuple) else result
                fname = f"network.{plot_format}"
                fig.savefig(os.path.join(outdir, fname), dpi=150, bbox_inches="tight")
                plt.close(fig)
                summary["output_files"]["network_plot"] = fname
            except Exception as e:
                _log(ctx, f"Warning: could not save network plot: {e}")

        n_edges = int(grace_res.cg_tig.astype(bool).sum())
        elapsed = _time.time() - t0
        summary["elapsed_seconds"] = round(elapsed, 1)
        summary["n_edges"] = n_edges
        _log(
            ctx,
            f"{'REAP' if refine == 'shrink' else 'GRACE'} complete. Graph shape: "
            f"{grace_res.cg_tig.shape}, {n_edges} edges, {elapsed:.1f}s",
        )

    elif algorithm == "grace-ss":
        _log(ctx, "Running GRACE with stability selection...")
        run_stability_selection = _grace_attr("run_stability_selection")
        grace_ss_res = run_stability_selection(
            df=df,
            max_lag=max_lag,
            use_ci_skeleton=True,
            ci_alpha=alpha,
            include_C=include_c,
            c_preset=c_preset,
            stability_threshold=stability_threshold,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            device=device,
            verbose=not ctx.obj["quiet"],
            model_seed=ctx.obj["seed"],
            impute=impute,
            impute_kwargs=_impute_kwargs,
            **grace_ci_kw,
        )
        _marks_res = grace_ss_res

        report_ctx["result"] = grace_ss_res
        np.save(os.path.join(outdir, "estimated_graph.npy"), grace_ss_res.cg_tig)
        np.save(
            os.path.join(outdir, "stability_scores.npy"), grace_ss_res.stability_scores
        )
        summary["output_files"]["graph"] = "estimated_graph.npy"
        summary["output_files"]["stability_scores"] = "stability_scores.npy"
        summary["stability_threshold"] = stability_threshold
        summary["include_C"] = include_c
        summary["c_node_names"] = _c_labels(grace_ss_res)
        summary["max_epochs"] = max_epochs

        if save_plot:
            try:
                result = grace_ss_res.plot(var_names=var_name_list)
                fig = result[0] if isinstance(result, tuple) else result
                fname = f"network.{plot_format}"
                fig.savefig(os.path.join(outdir, fname), dpi=150, bbox_inches="tight")
                plt.close(fig)
                summary["output_files"]["network_plot"] = fname
            except Exception as e:
                _log(ctx, f"Warning: could not save network plot: {e}")

        n_edges = int(grace_ss_res.cg_tig.astype(bool).sum())
        elapsed = _time.time() - t0
        summary["elapsed_seconds"] = round(elapsed, 1)
        summary["n_edges"] = n_edges
        _log(
            ctx,
            f"GRACE-SS complete. Graph shape: {grace_ss_res.cg_tig.shape}, {n_edges} edges, {elapsed:.1f}s",
        )

    elif is_baseline:
        _log(ctx, f"Running {algorithm}...")
        from .baselines import run_baseline

        if impute == "var_em":
            if df.isna().any().any():
                from .imputation import var_em_impute

                _log(ctx, "Imputation strategy: var_em")
                # Impute once; the --validate windows reuse this frame.
                df = var_em_impute(df, **_impute_kwargs)
            else:
                _log(ctx, "Warning: --impute var_em set but no NaN values; skipping.")
        summary["impute"] = impute
        summary["impute_kwargs"] = _impute_kwargs
        try:
            base_res = run_baseline(algorithm, df, max_lag, **baseline_kw)
            _audited = base_res
            _marks_res = base_res
        except ValueError as e:
            raise click.ClickException(str(e))
        np.save(os.path.join(outdir, "estimated_graph.npy"), base_res.cg_tig)
        summary["output_files"]["graph"] = "estimated_graph.npy"
        if base_res.coefficients is not None:
            np.save(os.path.join(outdir, "coefficients.npy"), base_res.coefficients)
            summary["output_files"]["coefficients"] = "coefficients.npy"
        if base_res.contemporaneous:
            # Unoriented CPDAG edges at lag 0 sit in both directions in
            # estimated_graph.npy (and the edge list); the marks keep them 'o-o'.
            np.save(os.path.join(outdir, "edge_marks.npy"), base_res.to_marks())
            summary["output_files"]["edge_marks"] = "edge_marks.npy"
        summary["include_C"] = False
        summary["contemporaneous"] = base_res.contemporaneous
        # knowledge is recorded as plain data in summary["knowledge"].
        summary["method_params"] = {
            k: v for k, v in baseline_kw.items() if k != "knowledge"
        }
        score = base_res.info.get("score")
        if score is not None and np.isfinite(score):
            summary["score"] = float(score)  # BIC score (LGES, TGES, GES)

        if save_plot:
            try:
                result = base_res.plot()
                fig = result[0] if isinstance(result, tuple) else result
                fname = f"network.{plot_format}"
                fig.savefig(os.path.join(outdir, fname), dpi=150, bbox_inches="tight")
                plt.close(fig)
                summary["output_files"]["network_plot"] = fname
            except Exception as e:
                _log(ctx, f"Warning: could not save network plot: {e}")

        n_edges = int(base_res.cg_tig.astype(bool).sum())
        elapsed = _time.time() - t0
        summary["elapsed_seconds"] = round(elapsed, 1)
        summary["n_edges"] = n_edges
        _log(
            ctx,
            f"{algorithm} complete. Graph shape: {base_res.cg_tig.shape}, "
            f"{n_edges} edges, {elapsed:.1f}s",
        )

    elif is_tigramite:
        _log(ctx, f"Running {algorithm} (tigramite)...")
        import inspect as _inspect

        from . import tigramite_discovery as _td
        from .tigramite_result import _TIGRAMITE_METHODS, run_tigramite_algorithm

        if impute == "var_em":
            if df.isna().any().any():
                from .imputation import var_em_impute

                _log(ctx, "Imputation strategy: var_em")
                df = var_em_impute(df, **_impute_kwargs)
            else:
                _log(ctx, "Warning: --impute var_em set but no NaN values; skipping.")
        elif impute in ("pairwise_complete", "mi"):
            # pcmci / pcmciplus only (checked above): the wrapper's impute=.
            tigramite_kw["impute"] = impute
            tigramite_kw["impute_kwargs"] = _impute_kwargs
        summary["impute"] = impute
        summary["impute_kwargs"] = _impute_kwargs
        # tigramite:<name>, or a name only tigramite has: tigramite's own test.
        if tigramite_native_ci and not tigramite_mi_pooled:
            tigramite_kw["ci_test"] = tigramite_ci_name
            if ctx.obj["seed"] is not None and impute != "mi":
                # Every tigramite CI test takes seed= (its shuffle tests); with
                # impute="mi" the wrapper pools a ParCorr (analytic) and
                # refuses ci_kwargs, while --seed already seeds the imputation.
                tigramite_kw["ci_kwargs"] = {"seed": ctx.obj["seed"]}
        else:
            tigramite_kw["ci_test"] = ci
        if tigramite_mi_pooled:
            summary["ci_test"] = "parcorr (causal-ts, MI-pooled)"
            summary["ci_test_provider"] = "causal-ts"
        elif tigramite_native_ci:
            summary["ci_test"] = tigramite_ci_name
            summary["ci_test_provider"] = "tigramite"
        else:
            summary["ci_test"] = ci_test
            summary["ci_test_provider"] = "causal-ts"
        fn_name, alpha_key = _TIGRAMITE_METHODS[algorithm]
        summary["alpha"] = tigramite_kw.get(
            "alpha",
            _inspect.signature(getattr(_td, fn_name)).parameters[alpha_key].default,
        )
        summary["alpha_parameter"] = alpha_key
        try:
            tig_res = run_tigramite_algorithm(algorithm, df, max_lag, **tigramite_kw)
            _audited = tig_res
            _marks_res = tig_res
            # the wrapper records the copy of the test tigramite ran, and who
            # implemented it ("user" for a class registered over a built-in)
            ran_ci = tig_res.info.get("ci_test") or {}
            ran_execution = ran_ci.get("execution")
            if ran_ci.get("provider"):
                summary["ci_test_provider"] = ran_ci["provider"]
            if ran_ci.get("class"):
                summary["ci_test_class"] = ran_ci["class"]
        except ImportError as e:
            # gpdc_torch's gpytorch is not in the tigramite extra.
            hint = (
                ""
                if getattr(e, "name", None) == "gpytorch"
                else " (or pip install 'causal-ts[tigramite]')"
            )
            raise click.ClickException(f"{e}{hint}")
        except (ValueError, NotImplementedError) as e:
            # NotImplementedError: e.g. --impute mi with a test MI cannot pool.
            raise click.ClickException(str(e))
        # The wrapper's imputation record (counts of untested queries) and the
        # links it kept only because their CI queries were untestable.
        summary["impute_info"] = tig_res.info.get("impute_info")
        np.save(os.path.join(outdir, "estimated_graph.npy"), tig_res.cg_tig)
        summary["output_files"]["graph"] = "estimated_graph.npy"
        # Tigramite's own marks (o-o, x-x, o->, <->): cg_tig leaves out lag-0
        # o-o / x-x links.
        np.save(os.path.join(outdir, "edge_marks.npy"), tig_res.to_marks())
        summary["output_files"]["edge_marks"] = "edge_marks.npy"
        if want_pvalues:
            np.save(os.path.join(outdir, "pvalues.npy"), tig_res.p_matrix)
            summary["output_files"]["pvalues"] = "pvalues.npy"
        summary["include_C"] = False
        # p_matrix holds 1.0 in cells the run never considered: the report
        # leaves them out of the histogram.
        report_ctx["pvalue_mask"] = getattr(tig_res, "searched_mask", None)

        if save_plot:
            try:
                result = tig_res.plot()
                fig = result[0] if isinstance(result, tuple) else result
                fname = f"network.{plot_format}"
                fig.savefig(os.path.join(outdir, fname), dpi=150, bbox_inches="tight")
                plt.close(fig)
                summary["output_files"]["network_plot"] = fname
            except Exception as e:
                _log(ctx, f"Warning: could not save network plot: {e}")

        n_edges = int(tig_res.cg_tig.astype(bool).sum())
        elapsed = _time.time() - t0
        summary["elapsed_seconds"] = round(elapsed, 1)
        summary["n_edges"] = n_edges
        _log(
            ctx,
            f"{algorithm} complete. Graph shape: {tig_res.cg_tig.shape}, "
            f"{n_edges} edges, {elapsed:.1f}s",
        )

    else:
        # Third-party algorithm from the plugin registry. The built-ins get
        # bespoke branches above because each saves extra artifacts (gate values,
        # stability scores, ...); a plugin only has to return a CausalResult.
        from .algorithms import run_algorithm

        _log(ctx, f"Running {algorithm} (registered plugin)...")
        plugin_res = run_algorithm(algorithm, df=df, ci_test=ci, max_lag=max_lag)
        _marks_res = plugin_res
        from .result import _numeric_graph

        # An object array of numbers is saved as numbers, so it loads without pickle.
        plugin_graph = _numeric_graph(plugin_res.cg_tig)
        np.save(os.path.join(outdir, "estimated_graph.npy"), plugin_graph)
        summary["output_files"]["graph"] = "estimated_graph.npy"

        n_edges = int(_adjacency(plugin_graph).sum())
        elapsed = _time.time() - t0
        summary["elapsed_seconds"] = round(elapsed, 1)
        summary["n_edges"] = n_edges
        _log(
            ctx,
            f"{algorithm} complete. Graph shape: {plugin_graph.shape}, "
            f"{n_edges} edges, {elapsed:.1f}s",
        )

    # Every run writes its marks, so an unoriented lag-0 edge (o-o) is not
    # mistaken for a two-cycle. Branches that already saved them keep theirs.
    _marks = None
    if _marks_res is not None and hasattr(_marks_res, "to_marks"):
        try:
            _marks = np.asarray(_marks_res.to_marks())
        except Exception as e:
            # A plugin result may not support marks; a built-in failing is a bug.
            if algorithm in _BUILTIN_ALGORITHMS:
                raise
            _log(ctx, f"Warning: could not compute edge marks: {e}")
        if _marks is not None and algorithm not in _BUILTIN_ALGORITHMS:
            # A plugin's marks must be valid mark strings shaped like its saved
            # graph: anything else would be pickled, or misread by the report
            # and effect-report, which prefer edge_marks.npy to the graph.
            from .convert import _check_marks

            _gshape = np.load(os.path.join(outdir, "estimated_graph.npy")).shape
            try:
                if _marks.dtype.kind not in "US":
                    raise ValueError(f"dtype {_marks.dtype}, not strings")
                _marks = _marks.astype(str)  # bytes decode to text
                if _marks.shape != _gshape:
                    raise ValueError(f"shape {_marks.shape}, not the graph's {_gshape}")
                _check_marks(_marks)
            except ValueError as e:
                _log(ctx, f"Warning: edge marks not saved: {e}")
                _marks = None
        if _marks is not None and "edge_marks" not in summary["output_files"]:
            np.save(os.path.join(outdir, "edge_marks.npy"), _marks)
            summary["output_files"]["edge_marks"] = "edge_marks.npy"

    # Named edge list for interpretation (agent-legible). Load the graph back
    # from disk so this works regardless of which algorithm branch ran.
    _graph_path = os.path.join(outdir, "estimated_graph.npy")
    if os.path.exists(_graph_path):
        from .inspection import diagnostics_from_graph, edges_from_graph

        _g = _adjacency(np.load(_graph_path))
        _pv_path = os.path.join(outdir, "pvalues.npy")
        _pv = np.load(_pv_path) if os.path.exists(_pv_path) else None
        # Edges touching a C node are labelled and flagged; the diagnostics
        # cover the edges between data variables. A plugin result may have
        # C rows without naming them: label them the same way everywhere.
        _c_names = c_node_names
        if _c_names is None and _g.shape[0] > len(var_name_list):
            _c_names = []
        summary["edges"] = edges_from_graph(_g, var_name_list, _pv, c_names=_c_names)
        summary["diagnostics"] = diagnostics_from_graph(
            _g, var_name_list, c_names=_c_names
        )
        if _c_names is not None and _g.shape[0] > len(var_name_list):
            # The names `edges` uses: `c_node_names` stays the result's own.
            from .inspection import c_node_labels

            summary["c_node_labels"] = c_node_labels(
                var_name_list, _g.shape[0] - len(var_name_list), _c_names
            )
        # Each edge gets its mark by numeric index, in the np.where(_g) order
        # edges_from_graph uses, so C-node rows and labels that collide with
        # data columns stay attached to the right edge. An o-o edge stays
        # listed in both directions (n_edges counts graph cells, as before);
        # where the result keeps its own marks (CDNOTS, tigramite), the mark
        # tells it apart from a two-cycle.
        _marks_ok = _marks is not None and _marks.shape == _g.shape
        if _marks_ok:
            for e, (i, j, k) in zip(summary["edges"], zip(*np.where(_g))):
                e["mark"] = str(_marks[i, j, k])
        if _marks_ok and not is_tigramite:
            # Marks the binary graph does not hold (an x-x orientation
            # conflict, or an o-o that cg_tig dropped) are listed the way
            # tigramite runs list theirs; nothing is added when there are none.
            from .result import unresolved_marks

            _names = [str(v) for v in var_name_list]
            _names += list(summary.get("c_node_labels") or [])
            _unres = [
                {
                    "source": u["a"],
                    "target": u["b"],
                    "lag": u["lag"],  # the lag axis is real lags
                    "mark": u["mark"],
                }
                for u in unresolved_marks(_marks, _names, present=_g)
            ]
            if _unres:
                summary["unresolved_links"] = _unres
                summary["diagnostics"]["n_unresolved"] = len(_unres)
                # As for tigramite: unresolved adjacencies are still findings.
                summary["diagnostics"]["empty"] = False
        if is_tigramite:
            # cg_tig renders LPCMCI's o-> (a possible cause) as directed, keeps
            # lagged o-o / x-x, and leaves out lag-0 o-o / x-x, <-> and conflict
            # marks: each edge carries tigramite's mark (above) and the links
            # cg_tig does not hold are listed.
            _marks = tig_res.to_marks()
            from .result import unresolved_marks

            # The shared rule; keys renamed to match
            # the edge records.
            summary["unresolved_links"] = [
                {"source": u["a"], "target": u["b"], "lag": u["lag"], "mark": u["mark"]}
                for u in unresolved_marks(
                    _marks, [str(v) for v in var_name_list], present=_g
                )
            ]
            # `empty` counts the binary graph only: links tigramite left
            # unresolved still mean it found adjacencies.
            _n_unres = len(summary["unresolved_links"])
            summary["diagnostics"]["n_unresolved"] = _n_unres
            # Links kept only because every deciding CI query was untestable
            # (too few complete rows): adjacencies, not discoveries.
            _untested = sorted(
                {
                    tuple(int(x) for x in t)
                    for t in tig_res.info.get("untested_links", [])
                }
            )
            _untested_keys = set(_untested)
            summary["untested_links"] = [
                {
                    "source": str(var_name_list[i]),
                    "target": str(var_name_list[j]),
                    "lag": tau,
                }
                for i, j, tau in _untested
                # A lag-0 link is one adjacency: list it once.
                if not (tau == 0 and i > j and (j, i, 0) in _untested_keys)
            ]
            _untested_set = {
                (u["source"], u["target"], u["lag"]) for u in summary["untested_links"]
            }

            def _is_untested(rec):
                key = (rec["source"], rec["target"], rec["lag"])
                rev = (rec["target"], rec["source"], rec["lag"])
                # A lag-0 link is one adjacency: either direction counts.
                return key in _untested_set or (
                    rec["lag"] == 0 and rev in _untested_set
                )

            _n_untested = 0
            for rec in summary["edges"] + summary["unresolved_links"]:
                if _is_untested(rec):
                    rec["untested"] = True
                    _n_untested += 1
            summary["diagnostics"]["n_untested"] = _n_untested
            summary["diagnostics"]["empty"] = bool(
                summary["diagnostics"]["empty"] and _n_unres == 0
            )

        if do_validate:
            _log(ctx, f"Validating: bootstrap stability over {n_bootstrap} windows...")
            from .bootstrap import temporal_bootstrap

            def _disc(sub):
                if is_baseline:
                    from .baselines import run_baseline

                    return run_baseline(algorithm, sub, max_lag, **baseline_kw).cg_tig
                if is_tigramite:
                    from .tigramite_result import run_tigramite_algorithm

                    _kw = dict(tigramite_kw)
                    if tigramite_mi_pooled:
                        _kw["ci_test"] = _mi_pooled_parcorr(sub.values)
                    elif not tigramite_native_ci:
                        # Fresh causal-ts test per window (no full-sample state
                        # or caches), at the main run's alpha.
                        _kw["ci_test"] = _make_ci_test(
                            ci_test,
                            sub.values,
                            device,
                            seed=ctx.obj["seed"],
                            alpha=ci_alpha,
                            backend=ci_backend,
                        )
                    return run_tigramite_algorithm(
                        algorithm, sub, max_lag, **_kw
                    ).cg_tig
                # Fresh CI test per window; mirror the main run's exact config
                # by closing over this command's parameters.
                _ci = _make_ci_test(
                    ci_test,
                    sub.values,
                    device,
                    seed=ctx.obj["seed"],
                    alpha=ci_alpha,
                    backend=ci_backend,
                )
                if algorithm in ("cdnots", "cdnots+"):
                    from .cdnots.phase3_utils import run_cdnots, run_cdnots_plus

                    fn = run_cdnots if algorithm == "cdnots" else run_cdnots_plus
                    _extra = {"stable": stable} if algorithm == "cdnots" else {}
                    return fn(
                        df=sub,
                        indep_test=_ci,
                        num_lags=max_lag,
                        include_C=include_c,
                        c_preset=c_preset,
                        alpha=alpha,
                        max_degree=max_degree,
                        verbose=False,
                        show_progress=False,
                        impute=impute,
                        impute_kwargs=_impute_kwargs,
                        knowledge=kn,
                        **_extra,
                    ).cg_tig
                # cedar
                from .cedar.discovery import run_cedar

                return run_cedar(
                    df=sub,
                    ci_test=_ci,
                    knowledge=kn,
                    max_lag=max_lag,
                    alpha_cond1=alpha_cond1,
                    alpha_cond2=alpha_cond2,
                    lag_method=lag_method,
                    lag_pvalue_method=lag_pvalue_method,
                    lag_alpha=lag_alpha,
                    normalize=None if normalize == "none" else normalize,
                    filter_children=filter_children,
                    include_lag0=include_lag0,
                    prune=not no_prune,
                    multi_lag=multi_lag,
                    multi_lag_keep=multi_lag_keep,
                    target_var=target_var,
                    verbose=False,
                    include_C=include_c,
                    c_preset=c_preset,
                    include_autoreg=include_autoreg,
                    assume_ar1=assume_ar1,
                    impute=impute,
                    impute_kwargs=_impute_kwargs,
                ).cg_tig

            boot = temporal_bootstrap(
                df,
                _disc,
                n_bootstrap=n_bootstrap,
                window_frac=window_frac,
                seed=ctx.obj["seed"] or 0,
                show_progress=not ctx.obj["quiet"],
            )
            P = boot["persistence"]
            np.save(os.path.join(outdir, "persistence.npy"), P)
            summary["output_files"]["persistence"] = "persistence.npy"
            # annotate each edge (same np.where order as edges_from_graph)
            for e, (i, j, k) in zip(summary["edges"], zip(*np.where(_g))):
                try:
                    e["persistence"] = round(float(P[i, j, k]), 3)
                except (IndexError, ValueError):
                    e["persistence"] = None
            summary["stability"] = {
                "n_bootstrap": n_bootstrap,
                "window_frac": window_frac,
                "stable_threshold": 0.6,
                "note": (
                    "persistence = fraction of windows an edge recurs; measures "
                    "robustness to sampling, NOT correctness (a systematic "
                    "artifact can be stable yet wrong)."
                ),
            }
            if is_tigramite:
                summary["stability"]["note"] += (
                    " Computed on the binary graph (estimated_graph.npy): o-> "
                    "counts as directed; lag-0 o-o / x-x, <-> and conflict "
                    "links are not covered."
                )
            if impute in (None, "pairwise_complete", "mi") and bool(
                df.isna().any().any()
            ):
                # Windows are shorter than the series, so more of their CI
                # queries are untestable; such links are kept, not dropped.
                summary["stability"]["note"] += (
                    " With missing values, a link a window could not test (too "
                    "few complete rows) is kept in that window and counts as "
                    "recurring, so persistence can overstate stability"
                    + (
                        "; edges flagged untested could not be tested even on "
                        "the full series, and an unflagged edge may still have "
                        "been untestable in some windows."
                        if is_tigramite
                        else "; impute_info['untested_queries'] counts the full "
                        "run only, not the windows."
                    )
                )

    if kn is not None:
        summary["knowledge"] = kn.to_dict()
        try:
            summary["knowledge_check"] = _knowledge_check_summary(_audited, kn)
        except (TypeError, ValueError) as err:
            # An audit failure must not lose the summary of a finished run.
            _log(ctx, f"Warning: could not check the result against --knowledge: {err}")
            summary["knowledge_check"] = {"error": str(err)}

    if grace_built:
        ci = grace_built[-1]
    if ci is not None:
        from .ci_tests import device_record

        # the registry name, backend and device of the test that ran
        rec = device_record(ci)
        name = rec.pop("ci_test", None)
        requested = rec.pop("ci_test_requested", None)
        if ran_execution is not None:
            # tigramite deep-copies the test it is given; the copy ran (and,
            # under device "auto", chose its device), not this template
            rec.update(
                {k: ran_execution[k] for k in ("device", "device_probe", "backend")}
            )
        if name is not None and not tigramite_mi_pooled:
            summary["ci_test"] = name
            if requested is not None:
                summary["ci_test_requested"] = requested
        if impute == "mi" and bool(df.isna().any().any()):
            # The engine pooled per-imputation copies of the test; this one
            # never ran, so its device says nothing about theirs.
            rec["device"] = rec["device_probe"] = None
            rec["note"] = (
                "impute='mi': the test ran as per-imputation copies, whose "
                "device is not recorded"
            )
        summary["ci_execution"] = rec

    if report_path is not None:
        # The run's result object draws the report's figure (and viewer) as
        # result.report does.
        report_ctx.setdefault("result", _audited)
        report_ctx["js"] = report_js
        report_ctx["preview"] = report_preview
        # Any failure here must not cost the run its summary.json.
        try:
            _write_discover_report(
                ctx,
                report_path,
                outdir,
                summary,
                df_input,  # as loaded, before any var_em imputation
                var_name_list,
                c_preset,
                report_ctx,
            )
        except Exception as e:
            _log(ctx, f"Warning: could not write the HTML report: {e}")

    _domain = getattr(_audited, "search_domain_mask", None)
    if _domain is not None:
        # The effect commands read it to warn at an excluded direct edge.
        np.save(os.path.join(outdir, "search_domain_mask.npy"), np.asarray(_domain))
        summary["output_files"]["search_domain_mask"] = "search_domain_mask.npy"
    _save_json(summary, os.path.join(outdir, "summary.json"))
    _log(ctx, f"Results saved to {outdir}")

    # Instant evaluation against ground truth if provided
    if ground_truth is not None:
        from .utils.helpers import evaluate_graph

        gt = np.load(ground_truth)
        graph_path = os.path.join(outdir, "estimated_graph.npy")
        pred = np.load(graph_path)
        gt, pred = _align_graphs(gt, pred, ctx)
        # Main metrics: the full real-lag axis, so a true edge at a lag
        # --allowed-lags / --knowledge excluded counts as a miss.
        metrics = evaluate_graph(pred, gt)
        _save_json(
            {k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            os.path.join(outdir, "metrics.json"),
        )
        summary["output_files"]["metrics"] = "metrics.json"
        summary["metrics"] = {
            k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()
        }
        domain = None
        if kn is not None or getattr(_audited, "search_domain_mask", None) is not None:
            domain = _metrics_domain(_audited, kn, var_name_list, max_lag, pred.shape)
        # Every scored cell open (lag-0 self-loops and lags past max_lag aside)
        full = np.ones(pred.shape, dtype=bool)
        full[np.arange(pred.shape[0]), np.arange(pred.shape[0]), 0] = False
        full[:, :, max_lag + 1 :] = False
        if domain is not None and (kn is not None or not np.array_equal(domain, full)):
            # Named second view: only the cells the priors and the algorithm's
            # settings (e.g. Cedar without lag 0) left open.
            dm = evaluate_graph(pred, gt, search_domain_mask=domain)
            dm = {k: round(v, 6) if isinstance(v, float) else v for k, v in dm.items()}
            _save_json(dm, os.path.join(outdir, "metrics_search_domain.json"))
            summary["output_files"][
                "metrics_search_domain"
            ] = "metrics_search_domain.json"
            summary["metrics_search_domain"] = dm
        click.echo(
            f"  Precision={metrics['Precision']:.3f}  Recall={metrics['TPR']:.3f}"
            f"  F1={metrics['F1']:.3f}  SHD={metrics['SHD']}",
            err=output_json,
        )

    if output_json:
        import json as _json

        click.echo(_json.dumps(summary, indent=2, default=str), file=json_stdout)


def _adjacency(graph):
    """A saved graph as edges (see :func:`causalts.result.edge_cells`)."""
    from .result import edge_cells

    return edge_cells(graph)


def _write_discover_report(
    ctx,
    report_path,
    outdir,
    summary,
    df,
    var_name_list,
    c_preset,
    report_ctx=None,
):
    """Write the ``discover --report`` HTML file from the run's saved outputs.

    Reads ``estimated_graph.npy`` (or tigramite's ``edge_marks.npy``) and
    ``pvalues.npy`` (REAP: ``edge_pvalue.npy``) back from ``outdir``, so it
    works whichever algorithm ran; ``report_ctx`` holds what the files lack
    (``marks``: the CDNOTS family's lossless marks, ``shrink_alpha``: REAP's
    cut, ``searched_mask``: the cells GRACE/REAP considered,
    ``shrink_candidates``: the skeleton REAP's shrink refined, ``pvalue_mask``:
    the cells tigramite or CEDAR considered, the rest of ``pvalues.npy`` read
    as untested; ``cedar_pvalues``: CEDAR's placeholder 1.0 cells without an
    edge also read as untested; ``result``: the run's result object, which
    draws the figure and the viewer as :meth:`CausalResult.report` does when
    its marks are the saved graph; ``js``: the viewer's resolved Cytoscape.js
    source, ``None`` for no viewer). A failure is logged as a warning: the
    discovery outputs are saved.
    """
    from .report import (
        _as_marks,
        _cedar_pvalues,
        _mask_unsearched,
        _reap_pvalues,
        write_report,
    )

    report_ctx = report_ctx or {}

    graph_file = os.path.join(outdir, "estimated_graph.npy")
    marks_file = os.path.join(outdir, "edge_marks.npy")
    if not os.path.exists(graph_file):
        _log(ctx, "Warning: no estimated_graph.npy was written; no report.")
        return
    saved = np.load(marks_file if os.path.exists(marks_file) else graph_file)
    graph = report_ctx.get("marks")
    if graph is None or np.shape(graph) != saved.shape:
        graph = saved
        graph = _adjacency(graph)
    pv_file = os.path.join(outdir, "pvalues.npy")
    reap_file = os.path.join(outdir, "edge_pvalue.npy")
    line = summary.get("alpha")
    pv = None
    if os.path.exists(pv_file):
        pv = np.load(pv_file)
        if report_ctx.get("cedar_pvalues"):
            pv = _cedar_pvalues(pv, saved, report_ctx.get("pvalue_mask"))
        else:
            pv = _mask_unsearched(pv, report_ctx.get("pvalue_mask"))
    elif os.path.exists(reap_file):
        pv = _reap_pvalues(
            np.load(reap_file),
            report_ctx.get("searched_mask"),
            report_ctx.get("shrink_candidates"),
        )
        line = report_ctx.get("shrink_alpha")
    names = [str(v) for v in var_name_list] + list(summary.get("c_node_labels") or [])
    include = summary.get("include_C")
    settings = {
        "algorithm": summary.get("algorithm"),
        "ci_test": summary.get("ci_test"),
        "alpha": summary.get("alpha"),
        "max_lag": summary.get("max_lag"),
        "c_preset": summary.get("c_preset", c_preset if include else None),
        "include_C": include,
        "runtime_seconds": summary.get("elapsed_seconds"),
    }
    if summary.get("allowed_lags") is not None:
        settings["allowed_lags"] = summary["allowed_lags"]
    if include is False:
        settings["c_preset"] = "none (no C node)"
    settings["data_file"] = os.path.basename(summary.get("data_file") or "")
    settings["data_shape"] = summary.get("data_shape")
    settings["seed"] = summary.get("seed")
    if summary.get("impute") is not None:
        settings["impute"] = summary["impute"]
    if summary.get("alpha_cond1") is not None:
        # CEDAR: alpha is unused; its pvalue_matrix holds the Cond1 p-values.
        settings["alpha"] = "not used (CEDAR: alpha_cond1, alpha_cond2)"
        settings["alpha_cond1"] = summary["alpha_cond1"]
        settings["alpha_cond2"] = summary.get("alpha_cond2")
        line = summary["alpha_cond1"]
    if report_ctx.get("shrink_alpha") is not None:
        settings["shrink_alpha"] = report_ctx["shrink_alpha"]
    title = f"Causal discovery report: {settings['data_file']}"
    js = report_ctx.get("js")
    figure = viewer = None
    result = report_ctx.get("result")
    try:
        same = result is not None and np.array_equal(
            _as_marks(result.to_marks()), _as_marks(graph)
        )
    except Exception:
        same = False
    if same and len(names) == np.shape(graph)[0]:
        # The figure (C-node fill, CEDAR's strengths, ...) and viewer that
        # result.report draws; otherwise write_report draws the saved graph.
        figure = result._report_figure(names)
        if js is not None:
            try:
                viewer = result.plot_interactive(var_names=names, title=title)
            except Exception:
                viewer = None
    try:
        write_report(
            report_path,
            graph,
            names,
            pvalue_matrix=pv,
            settings=settings,
            df=df,
            title=title,
            figure=figure,
            alpha=line,
            c_nodes=list(range(len(var_name_list), len(names))),
            interactive=js if js is not None else False,
            viewer=viewer,
            preview=bool(report_ctx.get("preview", False)),
        )
    except Exception as e:
        _log(ctx, f"Warning: could not write the HTML report: {e}")
        return
    summary["output_files"]["report"] = os.path.abspath(report_path)
    _log(ctx, f"Report written to {report_path}")


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------
@main.command()
@click.option(
    "--dataset",
    type=click.Choice(DATASET_CHOICES),
    default=None,
    help="Built-in dataset (omit for a random SCP network).",
)
@click.option(
    "-n",
    "--n-vars",
    type=int,
    default=5,
    help="Number of variables (random generation).",
)
@click.option(
    "--n-links", type=int, default=None, help="Number of cross-links (auto if omitted)."
)
@click.option("--max-lag", type=click.IntRange(min=0), default=3, help="Maximum lag.")
@click.option("-T", "--samples", type=int, default=500, help="Time series length.")
@click.option(
    "--density",
    type=click.Choice(DENSITY_CHOICES),
    default="sparse",
    help="Link density: sparse or dense.",
)
@click.option(
    "--dep-funcs",
    type=str,
    default="lin,lin,nl1,nl2",
    help="Comma-separated dependency functions.",
)
@click.option(
    "--bounded-start",
    is_flag=True,
    default=False,
    help="henon only: start from U(-0.1, 0.1) so the series stays finite. The "
    "default standard-normal start diverges to -inf for some seeds.",
)
@click.pass_context
def generate(
    ctx, dataset, n_vars, n_links, max_lag, samples, density, dep_funcs, bounded_start
):
    """Generate synthetic time series data with known causal structure."""
    seed = 42 if ctx.obj["seed"] is None else ctx.obj["seed"]

    if bounded_start and dataset != "henon":
        what = dataset or "random generation"
        _log(ctx, f"Warning: --bounded-start has no effect with {what}; ignoring.")
        bounded_start = False
    if dataset is not None:
        _log(ctx, f"Loading built-in dataset: {dataset}")
        from .synthetic_data.synthetic_datasets import load_dataset

        # Options the dataset's generator accepts, as {option name: load_dataset
        # keyword}. Explicitly supplied options outside this map get the same
        # warning --bounded-start prints, instead of being dropped silently.
        topology_presets = (
            "scale_free",
            "scale_free_dense",
            "erdos_renyi",
            "erdos_renyi_dense",
            "small_world",
            "small_world_dense",
        )
        if dataset in topology_presets:
            accepts = {
                "n_vars": "n_vars",
                "max_lag": "max_lag",
                "dep_funcs": "dependency_funcs",
            }
        elif dataset == "ercot_weather":
            accepts = {"max_lag": "max_lag"}
        elif dataset == "henon":
            accepts = {"n_vars": "M"}
        elif dataset == "lorenz96":
            accepts = {"n_vars": "N"}
        else:
            accepts = {}
        option_values = {"n_vars": n_vars, "max_lag": max_lag, "dep_funcs": dep_funcs}
        extra = {"bounded_start": True} if bounded_start else {}
        forwarded = {}
        forwarded_opts = []
        for opt in ("n_vars", "n_links", "max_lag", "density", "dep_funcs"):
            if ctx.get_parameter_source(opt) != ParameterSource.COMMANDLINE:
                continue
            keyword = accepts.get(opt)
            if keyword is None:
                _log(
                    ctx,
                    f"Warning: --{opt.replace('_', '-')} has no effect with"
                    f" {dataset}; ignoring.",
                )
                continue
            if opt == "dep_funcs":
                from .synthetic_data.synthetic_datasets import (
                    DEFAULT_FUNC_MAP,
                    _check_dependency_funcs,
                )

                names = dep_funcs.split(",") if dep_funcs else []
                try:
                    forwarded[keyword] = _check_dependency_funcs(
                        names, DEFAULT_FUNC_MAP
                    )
                except ValueError as err:
                    raise click.BadParameter(
                        str(err), param_hint="--dep-funcs"
                    ) from None
            else:
                forwarded[keyword] = option_values[opt]
            forwarded_opts.append(f"--{opt.replace('_', '-')}")
        extra.update(forwarded)
        from networkx import NetworkXError

        try:
            result = load_dataset(dataset, seed=seed, T=samples, **extra)
        except (ValueError, NetworkXError) as err:
            if not forwarded:
                raise
            opts = ", ".join(forwarded_opts)
            raise click.UsageError(
                f"{dataset} rejected the forwarded options ({opts}): {err}"
            ) from None
        df = result["df"]
        gt = result["ground_truth"]
        var_names = list(result.get("var_names") or df.columns)
        meta = {
            "dataset": dataset,
            "seed": seed,
            "T": samples,
            "n_vars": df.shape[1],
            "max_lag": int(result["max_lag"]),
            "var_names": var_names,
        }
        if bounded_start:
            meta["bounded_start"] = True
        if forwarded:
            meta["forwarded"] = forwarded
        if result.get("name") is not None:
            meta["name"] = result["name"]
        if "include_C" in result:
            meta["include_C"] = bool(result["include_C"])
        if "discrete_cols" in result:
            meta["discrete_cols"] = list(result["discrete_cols"])
        if "stations" in result:
            meta["stations"] = list(result["stations"])
        if isinstance(result.get("meta"), dict):
            meta["generator_meta"] = result["meta"]
    else:
        _log(
            ctx,
            f"Generating random SCP: {n_vars} vars, max_lag={max_lag}, density={density}",
        )
        from .synthetic_data.structural_causal_processes import check_link_budget
        from .synthetic_data.synthetic_datasets import (
            DEFAULT_FUNC_MAP,
            SCPGraphGenerator,
            _check_dependency_funcs,
        )

        names = dep_funcs.split(",") if dep_funcs else []
        try:
            funcs = _check_dependency_funcs(names, DEFAULT_FUNC_MAP)
        except ValueError as err:
            raise click.BadParameter(str(err), param_hint="--dep-funcs") from None
        gen = SCPGraphGenerator(
            n_vars=n_vars,
            max_lag=max_lag,
            density=density,
            dependency_funcs=funcs,
        )
        if n_links is not None:
            # The generator's own limit, checked before sampling so it reaches
            # the user as a usage error rather than a traceback.
            try:
                check_link_budget(n_vars, n_links, max_lag, "--n-vars", "--n-links")
            except ValueError as err:
                raise click.BadParameter(str(err), param_hint="--n-links") from None
        result = gen.sample(seed=seed, T=samples, n_links=n_links)
        df = result["df"]
        gt = result["ground_truth"]
        meta = {
            "seed": seed,
            "T": samples,
            "n_vars": n_vars,
            "n_links": result["meta"]["n_links"],
            "max_lag": max_lag,
            "density": density,
            "dep_funcs": dep_funcs,
            "var_names": result["var_names"],
            "funcs_count": result["meta"]["funcs_count"],
            "attempts": result["meta"]["attempt"],
        }

    if not np.isfinite(df.to_numpy(dtype=float)).all():
        _log(
            ctx,
            "Warning: the generated data contains non-finite values"
            + (" (use --bounded-start for henon)." if dataset == "henon" else "."),
        )
    # Created only now, so a rejected option or a failed generation leaves no
    # empty output directory behind.
    outdir = _make_output_dir(ctx.obj["output_dir"], "generate")
    df.to_csv(os.path.join(outdir, "data.csv"), index=False)
    np.save(os.path.join(outdir, "ground_truth.npy"), gt)
    _save_json(meta, os.path.join(outdir, "meta.json"))

    n_edges = int(gt.sum())
    _log(
        ctx,
        f"Generated {df.shape[0]} samples, {df.shape[1]} variables, {n_edges} edges",
    )
    _log(ctx, f"Saved to {outdir}")


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------
@main.command()
@click.argument("graph_true", type=click.Path(exists=True))
@click.argument("graph_discovered", type=click.Path(exists=True))
@click.option(
    "--var-names", type=str, default=None, help="Comma-separated variable names."
)
@click.option(
    "--exclude-self-loops",
    is_flag=True,
    help="Exclude autodependencies from metrics.",
)
@click.option("--save-plot/--no-plot", default=True, help="Save comparison plot.")
@click.option(
    "--plot-format",
    type=click.Choice(PLOT_FORMAT_CHOICES),
    default="png",
    help="Plot format.",
)
@click.pass_context
def evaluate(
    ctx,
    graph_true,
    graph_discovered,
    var_names,
    exclude_self_loops,
    save_plot,
    plot_format,
):
    """Compare discovered graph against ground truth.

    Computes TPR, FPR, Precision, Recall, F1, SHD, and pair-level metrics.
    """
    from matplotlib import pyplot as plt

    from .utils.helpers import evaluate_graph

    var_name_list = _parse_comma_list(var_names)

    gt = np.load(graph_true)
    pred = np.load(graph_discovered)
    for label, path, arr in (
        ("GRAPH_TRUE", graph_true, gt),
        ("GRAPH_DISCOVERED", graph_discovered, pred),
    ):
        if arr.ndim < 3:
            # Scoring indexes a lag axis, so these always failed with an
            # IndexError traceback; say what shape is expected instead.
            raise click.UsageError(
                f"{label} ({path}) has shape {arr.shape}; evaluate needs a 3-D "
                "graph array of shape (n_vars, n_vars, max_lag + 1), as saved "
                "by `causal-ts discover` or `causal-ts generate`."
            )
    _refuse_slot_graph(pred, graph_discovered)

    if gt.shape != pred.shape:
        shapes = f"gt={gt.shape}, pred={pred.shape}"
        gt, pred = _align_graphs(gt, pred, ctx)
        _log(ctx, f"Shape mismatch ({shapes}), aligned to {gt.shape}")

    _check_var_names(var_name_list, gt.shape[0])

    _log(ctx, f"Ground truth shape: {gt.shape}, Discovered shape: {pred.shape}")

    try:
        metrics = evaluate_graph(pred, gt, exclude_self_loops=exclude_self_loops)
    except (TypeError, ValueError) as err:
        # Non-binary or string graphs: report evaluate_graph's message without
        # a traceback, and before an output directory is created.
        msg = str(err).replace("G_est", "GRAPH_DISCOVERED")
        msg = msg.replace("G_true", "GRAPH_TRUE")
        if isinstance(err, TypeError) and "to_marks" in msg:
            # The likely file is the edge_marks.npy that discover writes; a
            # shell user cannot call result.to_binary(...).
            msg += (
                " From the CLI, pass the estimated_graph.npy that `causal-ts "
                "discover` writes next to edge_marks.npy."
            )
        raise click.UsageError(msg) from None
    outdir = _make_output_dir(ctx.obj["output_dir"], "evaluate")

    display_keys = [
        "Precision",
        "TPR",
        "F1",
        "SHD",
        "FPR",
        "TP",
        "FP",
        "FN",
        "Precision_pair",
        "TPR_pair",
        "F1_pair",
        "SHD_pair",
    ]
    click.echo("\n  Evaluation Metrics")
    click.echo("  " + "-" * 36)
    for k in display_keys:
        if k in metrics:
            v = metrics[k]
            if isinstance(v, float):
                click.echo(f"  {k:<18s}  {v:.4f}")
            else:
                click.echo(f"  {k:<18s}  {v}")
    click.echo()

    serializable = {
        k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()
    }
    _save_json(serializable, os.path.join(outdir, "metrics.json"))

    if save_plot:
        from .plotting.compare import compare_graphs, plot_metrics_summary

        try:
            fig, ax = compare_graphs(gt, pred, var_names=var_name_list)
            fname = f"comparison.{plot_format}"
            fig.savefig(os.path.join(outdir, fname), dpi=150, bbox_inches="tight")
            plt.close(fig)
            _log(ctx, f"Saved comparison plot: {fname}")
        except Exception as e:
            _log(ctx, f"Warning: could not save comparison plot: {e}")

        try:
            fig, ax = plot_metrics_summary(gt, pred)
            fname = f"metrics_bar.{plot_format}"
            fig.savefig(os.path.join(outdir, fname), dpi=150, bbox_inches="tight")
            plt.close(fig)
            _log(ctx, f"Saved metrics bar chart: {fname}")
        except Exception as e:
            _log(ctx, f"Warning: could not save metrics bar chart: {e}")

    _log(ctx, f"Results saved to {outdir}")


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
@main.command()
@click.argument("graph", type=click.Path(exists=True))
@click.option(
    "--type",
    "plot_type",
    type=click.Choice(["network", "time-series"]),
    default="network",
    help="Plot type.",
)
@click.option(
    "--val-matrix",
    type=click.Path(exists=True),
    default=None,
    help="Path to val_matrix.npy.",
)
@click.option(
    "--var-names", type=str, default=None, help="Comma-separated variable names."
)
@click.option(
    "--figsize", type=str, default=None, help="Figure size as W,H (e.g. 10,8)."
)
@click.option(
    "--plot-format",
    type=click.Choice(PLOT_FORMAT_CHOICES),
    default="png",
    help="Plot format.",
)
@click.option(
    "--save-name",
    type=str,
    default=None,
    help="Custom output filename (without extension).",
)
@click.option(
    "--node-size",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    help="Node diameter in layout units (positions span about -1..1). "
    "Default: fit the longest variable name (network); 0.1 for time-series.",
)
@click.option(
    "--positions",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="JSON file mapping each node (name, or index) to [x, y], in any "
    "units (rescaled to -1..1, keeping the aspect), e.g. "
    '{"X": [0, 0], "Y": [1, 0.5]}. Network plots only.',
)
@click.option(
    "--self-loops/--no-self-loops",
    default=False,
    help="Draw lagged self-links as loops on the nodes. Network plots only.",
)
@click.pass_context
def plot(
    ctx,
    graph,
    plot_type,
    val_matrix,
    var_names,
    figsize,
    plot_format,
    save_name,
    node_size,
    positions,
    self_loops,
):
    """Plot a saved causal graph."""
    from matplotlib import pyplot as plt

    from .plotting._core import plot_graph, plot_time_series_graph

    var_name_list = _parse_comma_list(var_names)
    figsize_parsed = _parse_figsize(figsize)

    g = _load_graph(graph)
    vm = np.load(val_matrix) if val_matrix else None

    var_name_list = _plot_var_names(graph, g.shape[0], var_name_list)
    if vm is not None and np.shape(vm) != g.shape:
        raise click.BadParameter(
            f"shape {np.shape(vm)} does not match the graph's {g.shape}.",
            param_hint="--val-matrix",
        )

    _log(ctx, f"Graph shape: {g.shape}")

    if save_name is None:
        save_name = plot_type

    kwargs = {}
    if var_name_list:
        kwargs["var_names"] = var_name_list
    if figsize_parsed:
        kwargs["figsize"] = figsize_parsed
    if vm is not None:
        kwargs["val_matrix"] = vm
    if node_size is not None:
        kwargs["node_size"] = node_size
    if plot_type != "network":
        for flag, used in (("--positions", positions), ("--self-loops", self_loops)):
            if used:
                raise click.BadParameter(
                    "applies to --type network only.", param_hint=flag
                )
    if positions:
        kwargs["node_pos"] = _load_positions(positions, var_name_list, g.shape[0])
    if self_loops:
        kwargs["show_self_loops"] = True
    _refuse_slot_graph(g, graph)

    outdir = _make_output_dir(ctx.obj["output_dir"], "plot")
    if plot_type == "network":
        result = plot_graph(g, **kwargs)
    else:
        result = plot_time_series_graph(g, **kwargs)

    fig = result[0] if isinstance(result, tuple) else result

    fname = f"{save_name}.{plot_format}"
    fig.savefig(os.path.join(outdir, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)

    _log(ctx, f"Saved {fname} to {outdir}")


# ---------------------------------------------------------------------------
# deconfound — LUCID latent-confounder corrections on a discovered graph
# ---------------------------------------------------------------------------
@main.command()
@click.argument("graph_path", metavar="GRAPH", type=click.Path(exists=True))
@click.option(
    "--data",
    "data_path",
    required=True,
    type=click.Path(exists=True),
    help="Data file the graph was discovered from (CSV/parquet/feather).",
)
@click.option(
    "--strategy",
    type=click.Choice(["adaptive", "tetrad", "pds"]),
    default="adaptive",
    show_default=True,
    help=(
        "adaptive = LUCID (infers the regime, applies the matching correction); "
        "tetrad/pds = fixed single-strategy comparators."
    ),
)
@click.option(
    "--threshold",
    type=float,
    default=None,
    help="Tetrad factor-consistency threshold (--strategy tetrad only). Default 0.25.",
)
@click.option(
    "--alpha",
    type=float,
    default=None,
    help="Significance level for the PDS filter (--strategy pds only). Default 1e-10.",
)
@click.option(
    "--var-names", type=str, default=None, help="Comma-separated variable names."
)
@_index_col_option
@click.option(
    "--json",
    "output_json",
    is_flag=True,
    default=False,
    help="Echo the run summary as JSON to stdout.",
)
@click.pass_context
def deconfound(
    ctx,
    graph_path,
    data_path,
    strategy,
    threshold,
    alpha,
    var_names,
    index_col,
    output_json,
):
    """Correct a discovered graph for latent confounders.

    GRAPH is an .npy file produced by `discover` (e.g. estimated_graph.npy); --data
    is the series it was discovered from. max_lag is read from the graph's shape.

    The default `adaptive` strategy is LUCID: it infers from the residual spectrum
    whether latent confounding is sparse or pervasive and applies the matching
    correction. `tetrad` and `pds` always apply one fixed correction regardless of
    the data, and exist mainly as comparators.
    """
    json_stdout = _json_only_stdout(ctx) if output_json else None
    import json as _json

    from .inspection import edges_from_graph

    graph = _load_graph(graph_path)
    df = _read_numeric_data(data_path, index_col)
    _check_graph_matches_data(graph, df, graph_path)
    # After the --index-col checks, which explain a column-count mismatch better.
    var_name_list = _parse_comma_list(var_names)
    _apply_var_names(df, var_name_list)
    outdir = _make_output_dir(ctx.obj["output_dir"], f"deconfound_{strategy}")

    d = df.shape[1]
    max_lag = int(graph.shape[2] - 1)
    # discover saves the C-node rows/columns too when include_C was set; the
    # deconfounding layer works on observed variables only.
    graph_obs = np.asarray(graph)[:d, :d, : max_lag + 1]

    for name, value, owner in (
        ("--threshold", threshold, "tetrad"),
        ("--alpha", alpha, "pds"),
    ):
        if value is not None and strategy != owner:
            _log(ctx, f"Note: {name} only applies to --strategy {owner}; ignoring it.")

    _log(ctx, f"Graph {graph.shape} -> observed slice {graph_obs.shape}, d={d}")
    edges_before = int(graph_obs.sum())

    summary = {
        "command": "deconfound",
        "strategy": strategy,
        "graph": graph_path,
        "data": data_path,
        "n_vars": d,
        "max_lag": max_lag,
        "edges_before": edges_before,
        "output_files": {},
    }

    if strategy == "adaptive":
        from .confounders import run_lucid

        res = run_lucid(df, max_lag, discovery=graph_obs)
        out = np.asarray(res.cg_tig)
        summary["regime"] = res.regime
        summary["spectral_ratio"] = res.spectral_ratio
        summary["tau"] = res.tau
        summary["n_factors"] = res.n_factors
        _log(
            ctx,
            f"Regime: {res.regime} (R={res.spectral_ratio:.3f} vs tau={res.tau:.3f})",
        )
    elif strategy == "tetrad":
        from .confounders import tetrad_filter

        kw = {} if threshold is None else {"threshold": threshold}
        out = np.asarray(tetrad_filter(df, graph_obs, max_lag, **kw))
        summary["threshold"] = threshold if threshold is not None else 0.25
    else:  # pds
        from .confounders import pds_filter

        # pds_filter takes alpha positionally with no default; mirror the default
        # CausalResult.pds_filter uses so the CLI and the method agree.
        alpha_used = 1e-10 if alpha is None else alpha
        out = np.asarray(pds_filter(df, graph_obs, max_lag, alpha_used))
        summary["alpha"] = alpha_used

    edges_after = int(out.sum())
    summary["edges_after"] = edges_after
    summary["edges_removed"] = edges_before - edges_after

    np.save(os.path.join(outdir, "deconfounded_graph.npy"), out)
    summary["output_files"]["graph"] = "deconfounded_graph.npy"

    names = var_name_list or [str(c) for c in df.columns]
    summary["edges"] = edges_from_graph(out, names)

    _save_json(summary, os.path.join(outdir, "summary.json"))
    _log(
        ctx,
        f"Edges: {edges_before} -> {edges_after} "
        f"({edges_before - edges_after} removed)",
    )
    _log(ctx, f"Results saved to {outdir}")

    if output_json:
        click.echo(_json.dumps(summary, indent=2, default=str), file=json_stdout)


@main.group("dowhy")
def dowhy_group():
    """DoWhy-powered effect estimation, SCM fitting, and root cause analysis.

    Requires DoWhy >=0.13 (install with: pip install dowhy).
    """
    pass


@dowhy_group.command("effect")
@click.argument("graph_path", metavar="GRAPH", type=click.Path(exists=True))
@click.option(
    "--data",
    "data_path",
    required=True,
    type=click.Path(exists=True),
    help="Data file (CSV, TSV, parquet or feather).",
)
@_index_col_option
@click.option("--treatment", required=True, help="Treatment variable name (e.g. X0).")
@click.option("--outcome", required=True, help="Outcome variable name (e.g. X2).")
@click.option(
    "--lag",
    "treatment_lag",
    type=int,
    default=1,
    show_default=True,
    help="Lag of treatment.",
)
@click.option(
    "--method",
    default="backdoor.linear_regression",
    show_default=True,
    help="DoWhy estimation method.",
)
@click.option("--no-ci", is_flag=True, help="Skip confidence interval computation.")
@click.option(
    "--bootstraps",
    type=int,
    default=100,
    show_default=True,
    help="Bootstrap replications for CIs.",
)
@click.pass_context
def dowhy_effect(
    ctx,
    graph_path,
    data_path,
    index_col,
    treatment,
    outcome,
    treatment_lag,
    method,
    no_ci,
    bootstraps,
):
    """Estimate the causal effect of TREATMENT(t-LAG) on OUTCOME(t).

    GRAPH is a .npy file produced by the discover command.
    """
    _refuse_slot_graph(_load_graph(graph_path), graph_path)
    try:
        from .effects.effect import estimate_effect, print_effect_summary
    except ImportError as e:
        raise click.ClickException(str(e))

    graph = np.load(graph_path)
    data = _read_numeric_data(data_path, index_col)
    _warn_excluded_lag(graph_path, treatment, outcome, treatment_lag)
    estimate = estimate_effect(
        graph,
        data,
        treatment=treatment,
        outcome=outcome,
        treatment_lag=treatment_lag,
        method=method,
        confidence_intervals=not no_ci,
        n_bootstraps=bootstraps,
    )
    print_effect_summary(estimate, treatment, outcome, treatment_lag)


@dowhy_group.command("fit-scm")
@click.argument("graph_path", metavar="GRAPH", type=click.Path(exists=True))
@click.option(
    "--data",
    "data_path",
    required=True,
    type=click.Path(exists=True),
    help="Data file (CSV, TSV, parquet or feather).",
)
@_index_col_option
@click.option(
    "--mechanism",
    "mechanism_type",
    type=click.Choice(["auto", "linear", "gp"]),
    default="auto",
    show_default=True,
    help="Causal mechanism type.",
)
@click.option(
    "--outdir",
    default=".",
    show_default=True,
    type=click.Path(),
    help="Directory to save fitted SCM.",
)
@click.pass_context
def dowhy_fit_scm(ctx, graph_path, data_path, index_col, mechanism_type, outdir):
    """Fit a Structural Causal Model to the discovered graph.

    GRAPH is a .npy file produced by the discover command.
    Saves fitted SCM info and prints mechanism summaries.
    """
    _refuse_slot_graph(_load_graph(graph_path), graph_path)
    import pickle

    try:
        from .effects.scm import fit_scm
    except ImportError as e:
        raise click.ClickException(str(e))

    graph = np.load(graph_path)
    data = _read_numeric_data(data_path, index_col)
    scm, dag, lagged_df = fit_scm(graph, data, mechanism_type=mechanism_type)

    os.makedirs(outdir, exist_ok=True)
    scm_path = os.path.join(outdir, "scm.pkl")
    with open(scm_path, "wb") as f:
        pickle.dump({"scm": scm, "dag": dag}, f)
    lagged_df.to_csv(os.path.join(outdir, "lagged_data.csv"), index=False)

    click.echo(f"SCM fitted with {mechanism_type} mechanisms.")
    click.echo(f"Nodes: {list(dag.nodes)}")
    click.echo(f"Saved SCM to {scm_path}")


@dowhy_group.command("root-cause")
@click.argument("graph_path", metavar="GRAPH", type=click.Path(exists=True))
@click.option(
    "--data",
    "data_path",
    required=True,
    type=click.Path(exists=True),
    help="Data file of normal/training data (CSV, TSV, parquet or feather).",
)
@_index_col_option
@click.option(
    "--target", required=True, help="Target variable to explain anomaly in (e.g. X2)."
)
@click.option(
    "--anomaly-row",
    "anomaly_json",
    default=None,
    help='JSON dict of anomalous observation, e.g. \'{"X0": 2.1, "X1": -0.5}\'.',
)
@click.option(
    "--anomaly-index",
    type=int,
    default=-1,
    show_default=True,
    help="Row index in data to use as anomaly (used if --anomaly-row not given).",
)
@click.option(
    "--mechanism",
    "mechanism_type",
    type=click.Choice(["auto", "linear", "gp"]),
    default="auto",
    show_default=True,
)
@click.option(
    "--n-samples",
    type=int,
    default=2000,
    show_default=True,
    help="Monte Carlo samples for attribution.",
)
@click.pass_context
def dowhy_root_cause(
    ctx,
    graph_path,
    data_path,
    index_col,
    target,
    anomaly_json,
    anomaly_index,
    mechanism_type,
    n_samples,
):
    """Attribute an anomaly in TARGET to its upstream causes.

    GRAPH is a .npy file produced by the discover command.
    """
    _refuse_slot_graph(_load_graph(graph_path), graph_path)
    try:
        from .effects.root_cause import attribute_anomaly
        from .effects.scm import fit_scm
    except ImportError as e:
        raise click.ClickException(str(e))

    graph = np.load(graph_path)
    data = _read_numeric_data(data_path, index_col)
    scm, dag, lagged_df = fit_scm(graph, data, mechanism_type=mechanism_type)

    if anomaly_json:
        anomaly_dict = json.loads(anomaly_json)
        anomaly = pd.Series(anomaly_dict)
        # Fill missing cols from last row of lagged_df
        for col in lagged_df.columns:
            if col not in anomaly.index:
                anomaly[col] = lagged_df[col].iloc[-1]
        anomaly = anomaly[lagged_df.columns]
    else:
        anomaly = lagged_df.iloc[anomaly_index]

    attrs = attribute_anomaly(
        scm, lagged_df, anomaly, target=target, n_samples=n_samples
    )
    click.echo(f"\nAnomaly attribution for '{target}':")
    click.echo(attrs.to_string(index=False))


@dowhy_group.command("validate")
@click.argument("graph_path", metavar="GRAPH", type=click.Path(exists=True))
@click.option(
    "--data",
    "data_path",
    required=True,
    type=click.Path(exists=True),
    help="Data file (CSV, TSV, parquet or feather).",
)
@_index_col_option
@click.option(
    "--test",
    "test_type",
    type=click.Choice(
        ["transition", "history", "refute", "evaluate", "all", "falsify"]
    ),
    default="all",
    show_default=True,
    help=(
        "Validation test to run. 'all' runs everything except the deprecated "
        "'falsify', which reads the lag embedding as a joint DAG and rejects "
        "any autoregressive series regardless of the graph."
    ),
)
@click.option(
    "--mechanism",
    "mechanism_type",
    type=click.Choice(["auto", "linear", "gp"]),
    default="auto",
    show_default=True,
)
@click.pass_context
def dowhy_validate(ctx, graph_path, data_path, index_col, test_type, mechanism_type):
    """Validate the discovered graph against data (no ground truth needed).

    GRAPH is a .npy file produced by the discover command.
    """
    _refuse_slot_graph(_load_graph(graph_path), graph_path)
    try:
        from .effects.validate import (
            evaluate_model,
            falsify_graph,
            history_sufficiency,
            refute_structure,
            validate_transition_graph,
        )
    except ImportError as e:
        raise click.ClickException(str(e))

    graph = np.load(graph_path)
    data = _read_numeric_data(data_path, index_col)

    if test_type in ("transition", "all"):
        click.echo("\n--- Transition-Structure Validation ---")
        result = validate_transition_graph(graph, data)
        click.echo(result.to_frame().to_string(index=False))
        if result.rejected:
            click.echo(
                "Local Markov condition violated at: "
                + ", ".join(result.rejected_nodes)
            )
        else:
            click.echo(f"No violation in {result.n_tests} node tests.")

    if test_type in ("history", "all"):
        click.echo("\n--- History Sufficiency ---")
        max_lag = graph.shape[2] - 1
        if max_lag < 1:
            # A contemporaneous-only graph has no history window to check. Under
            # --test all this must not abort the remaining tests.
            click.echo("Skipped: the graph is contemporaneous-only (max_lag=0).")
        else:
            result = history_sufficiency(data, max_lag=max_lag)
            click.echo(result.to_frame().to_string(index=False))
            click.echo(repr(result))

    if test_type == "falsify":
        click.echo("\n--- Graph Falsification (deprecated) ---")
        result = falsify_graph(graph, data)
        click.echo(f"Falsifiable: {result['falsifiable']}")
        click.echo(f"Falsified:   {result['falsified']}")

    if test_type in ("refute", "all"):
        click.echo("\n--- Structural Refutation ---")
        df_result = refute_structure(graph, data)
        click.echo(df_result.to_string(index=False))

    if test_type in ("evaluate", "all"):
        click.echo("\n--- Model Evaluation ---")
        result = evaluate_model(graph, data, mechanism_type=mechanism_type)
        click.echo(result["summary"])


@dowhy_group.command("strength")
@click.argument("graph_path", metavar="GRAPH", type=click.Path(exists=True))
@click.option(
    "--data",
    "data_path",
    required=True,
    type=click.Path(exists=True),
    help="Data file (CSV, TSV, parquet or feather).",
)
@_index_col_option
@click.option("--target", required=True, help="Target variable (e.g. Mek).")
@click.option(
    "--mechanism",
    "mechanism_type",
    type=click.Choice(["auto", "linear", "gp"]),
    default="auto",
    show_default=True,
)
@click.pass_context
def dowhy_strength(ctx, graph_path, data_path, index_col, target, mechanism_type):
    """Compute arrow strength and parent relevance for a target variable.

    GRAPH is a .npy file produced by the discover command.
    """
    _refuse_slot_graph(_load_graph(graph_path), graph_path)
    try:
        from .effects.influence import arrow_strength, parent_relevance
    except ImportError as e:
        raise click.ClickException(str(e))

    graph = np.load(graph_path)
    data = _read_numeric_data(data_path, index_col)

    click.echo(f"\n--- Arrow Strength: → {target} ---")
    strengths = arrow_strength(graph, data, target, mechanism_type=mechanism_type)
    click.echo(strengths.to_string(index=False))

    click.echo(f"\n--- Parent Relevance: {target} ---")
    relevance = parent_relevance(graph, data, target, mechanism_type=mechanism_type)
    click.echo(relevance.to_string(index=False))


@dowhy_group.command("drift")
@click.argument("graph_path", metavar="GRAPH", type=click.Path(exists=True))
@click.option(
    "--data-old",
    "data_old_path",
    required=True,
    type=click.Path(exists=True),
    help="Reference-period data file (CSV, TSV, parquet or feather).",
)
@click.option(
    "--data-new",
    "data_new_path",
    required=True,
    type=click.Path(exists=True),
    help="New/current-period data file (CSV, TSV, parquet or feather).",
)
@_index_col_option
@click.option("--target", required=True, help="Target variable to explain shift in.")
@click.option(
    "--mechanism",
    "mechanism_type",
    type=click.Choice(["auto", "linear", "gp"]),
    default="auto",
    show_default=True,
)
@click.option(
    "--robust", is_flag=True, help="Use multiply-robust estimator (ICML 2024)."
)
@click.pass_context
def dowhy_drift(
    ctx,
    graph_path,
    data_old_path,
    data_new_path,
    index_col,
    target,
    mechanism_type,
    robust,
):
    """Attribute a distributional shift in TARGET to upstream mechanism changes.

    GRAPH is a .npy file produced by the discover command.
    """
    _refuse_slot_graph(_load_graph(graph_path), graph_path)
    try:
        from .effects.influence import distribution_change
    except ImportError as e:
        raise click.ClickException(str(e))

    graph = np.load(graph_path)
    # One --index-col for both periods: they are the same table at two times.
    data_old = _read_numeric_data(data_old_path, index_col)
    data_new = _read_numeric_data(data_new_path, index_col)

    click.echo(f"\n--- Distribution Change: {target} ---")
    result = distribution_change(
        graph,
        data_old,
        data_new,
        target,
        mechanism_type=mechanism_type,
        robust=robust,
    )
    click.echo(result.to_string(index=False))


# ---------------------------------------------------------------------------
# install-skill
# ---------------------------------------------------------------------------
@main.command("install-skill")
@click.option(
    "--copy",
    "do_copy",
    is_flag=True,
    default=False,
    help="Copy files instead of symlinking (for environments that reject symlinks).",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Replace an existing non-symlink target.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Print what would be done without changing anything.",
)
def install_skill(do_copy, force, dry_run):
    """Install the causal-ts-discovery agent skill into the local harness dirs.

    Symlinks (default) the packaged skill into ``~/.claude/skills/`` (Claude Code)
    and ``~/.agents/skills/`` (Codex and other Agent-Skills harnesses) so an agent
    can drive causal-ts.  Symlinks stay current on ``pip install -U``; pass
    ``--copy`` for a static copy instead.
    """
    import shutil
    from importlib.resources import files

    skill_name = "causal-ts-discovery"
    src_path = os.fspath(files("causalts") / "skills" / skill_name)
    if not os.path.isdir(src_path):
        raise click.ClickException(f"Packaged skill not found at {src_path}")

    dests = [
        os.path.expanduser(f"~/.claude/skills/{skill_name}"),
        os.path.expanduser(f"~/.agents/skills/{skill_name}"),
    ]

    for dest in dests:
        if dry_run:
            verb = "copy" if do_copy else "symlink"
            click.echo(f"[dry-run] would {verb} {src_path} -> {dest}")
            continue

        os.makedirs(os.path.dirname(dest), exist_ok=True)

        if os.path.islink(dest):
            os.unlink(dest)  # replace our own (or any) symlink idempotently
        elif os.path.exists(dest):
            if not force:
                raise click.ClickException(
                    f"{dest} exists and is not a symlink; re-run with --force to replace."
                )
            shutil.rmtree(dest) if os.path.isdir(dest) else os.remove(dest)

        if do_copy:
            shutil.copytree(src_path, dest)
            click.echo(f"Copied {skill_name} -> {dest}")
        else:
            os.symlink(src_path, dest)
            click.echo(f"Symlinked {skill_name} -> {dest}")


if __name__ == "__main__":
    main()
