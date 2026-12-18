# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Interventional blocks for :func:`~causalts.synthetic_data.generate_scp`.

Each block re-simulates the bundle's realised DGP -- the same ``links``,
``func_map``, interaction terms, variance-only edges and calibrated log-scale
offsets -- with the structural equations of its targets replaced or perturbed.
The observational sample is untouched: blocks are simulated after it, from their
own named RNG stream, so a bundle generated with interventions has the identical
observational ``df``, ground truth and meta as one generated without them.

Intervention types (the TRUE type is recorded per target):

``"hard"``
    The target's whole structural equation is replaced -- main effects,
    interaction terms, variance-only parents and noise -- so its incoming edges
    are severed. ``assignment="randomised"`` (default) draws it from outside the
    system, ``mu_obs + strength * sd_obs * v_t`` with ``v`` a unit-variance
    Gaussian AR(1) of coefficient ``persistence`` (0: i.i.d.);
    ``assignment="constant"`` clamps it to ``mu_obs + strength * sd_obs``;
    here ``strength`` may be negative, to clamp below the mean.
``"mechanism"``
    Parents stay attached; every cross-parent coefficient of the target (main
    effects and interaction terms, not its autoregressive self-links) is
    multiplied by ``(1 + strength) ** s`` with ``s = +-1`` drawn per
    coefficient -- scaled up or down by the same factor, never to zero and never
    across zero, so every parent still acts.
``"shift"``
    Parents stay attached; ``strength * sd_obs`` is added to the target's mean.
    ``strength`` may be negative (a shift down), as may ``off_target``.
``"noise"``
    Parents stay attached; the target's innovation is multiplied by
    ``strength``.

Shift and constant-clamp strengths are signed; the other types take a positive
scale. Magnitudes are checked against :data:`STRENGTH_RANGE`, except that a
constant clamp has no lower floor -- it is an intervention at any level,
``do(X = mu_obs)`` included. The default is +1, so a benchmark that wants both
directions must ask for them -- the sign is never drawn at random, which would
make it depend on the seed.

Under ``noise_regime="pnl"`` the perturbations (mechanism, shift, noise) act on
the predictor *inside* the post-nonlinear map ``x = g(det + noise)``; a hard
assignment does not -- it sets ``x`` itself, after ``g``. A shift moves ``det`` by
``strength * sd_obs``, which moves the output mean by a ``g``-dependent amount,
not by exactly that. The realised change is recorded per target
(``mean_shift_sd``, ``sd_ratio``).

``mu_obs`` and ``sd_obs`` are the target's mean and standard deviation in the
raw (unstandardised) observational sample.

Blocks are separate segments, never concatenated, so a lag embedding cannot
span a regime seam. This module returns plain arrays and records only.

``e["intervention_type"]`` and ``e["randomized"]`` are per-target dicts over the
realised targets. Prefer them to the block-level ``e["type"]``: that describes
the declared targets only, and an off-target leak (a ``"shift"``) or an
``edges_off`` effect (a ``"mechanism"``) is also among ``e["targets"]``. Only a
severed target with a randomised assignment is ``randomized=True``; a constant
clamp is hard but not randomised. ``e["assignment"]`` (``"randomised"`` /
``"constant"``) records how a hard value was generated.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from .structural_causal_processes import _draw_noise, _g_pnl, contemporaneous_order

#: Types an interventional block can apply. ``"domain"`` (a regime nobody
#: perturbed) is deliberately absent: it is not an intervention.
INTERVENTION_TYPES = ("hard", "mechanism", "shift", "noise")

#: Assignments for a hard intervention.
HARD_ASSIGNMENTS = ("randomised", "constant")

_BLOCK_KEYS = (
    "targets",
    "n_targets",
    "type",
    "assignment",
    "persistence",
    "strength",
    "T",
    "off_target",
    "edges_off",
    "onset",
)

#: Accepted range for ``|strength|`` and a nonzero ``|off_target|``. The floor
#: keeps a perturbation from rounding to no change at all (a constant clamp is
#: exempt: it may sit at the mean). The ceiling keeps an injected level, a few
#: thousand observational sds at most, far below the divergence cap, so a valid
#: setting is never rejected as "diverged" on every seed.
STRENGTH_RANGE = (1e-6, 1e3)

#: Burn-in of each block's simulation, matching the observational simulator.
BLOCK_BURN_IN = 300


def _is_int(value):
    return isinstance(value, (numbers.Integral, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _real(where, name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{where}: {name} must be a real number, got {value!r}")
    try:
        out = float(value)
    except OverflowError:
        raise ValueError(
            f"{where}: {name}={value!r} is too large for a float"
        ) from None
    if not math.isfinite(out):
        raise ValueError(f"{where}: {name} must be finite, got {value!r}")
    return out


def _int(where, name, value, lo, hi=None):
    if not _is_int(value):
        raise TypeError(f"{where}: {name} must be an integer, got {value!r}")
    value = int(value)
    if value < lo or (hi is not None and value > hi):
        rng = f">= {lo}" if hi is None else f"in [{lo}, {hi}]"
        raise ValueError(f"{where}: {name} must be {rng}, got {value}")
    return value


def canonical_interventions(interventions, *, n_vars, T, max_lag):
    """Validated, canonical interventional-block settings, or ``None`` when off.

    The single place the ``interventions`` argument of
    :func:`~causalts.synthetic_data.generate_scp` is checked and normalised, so a
    cache that names data by it can never name a value the generator would
    reject or read differently. Every key of every block is validated even where
    it is unused (a typo still raises), and unused settings are normalised to a
    fixed value so they cannot change a name: ``assignment`` and ``persistence``
    are read only by a hard block, ``persistence`` only by a randomised one,
    ``n_targets`` only when ``targets="auto"``.

    ``interventions`` is ``None`` (off, the default) or a non-empty list/tuple of
    block dicts with keys:

    ``targets``
        ``"auto"`` (default) or a list of distinct variable indices in the FULL
        variable space (the space of ``links``). ``"auto"`` picks ``n_targets``
        observed variables that have at least one cross parent, so the block
        carries information about incoming edges.
    ``n_targets``
        Targets to pick when ``targets="auto"`` (default 1).
    ``type``
        One of :data:`INTERVENTION_TYPES` (default ``"hard"``), applied to every
        target of the block.
    ``assignment``
        Hard only: one of :data:`HARD_ASSIGNMENTS` (default ``"randomised"``).
    ``persistence``
        Hard randomised only: AR(1) coefficient of the assignment, in [0, 1)
        (default 0, i.i.d.).
    ``strength``
        In :data:`STRENGTH_RANGE` (default 1.0); for ``"shift"`` and a constant
        clamp, signed with ``|strength|`` in that range, except that a constant
        clamp has no lower floor (0 is ``do(X = mu_obs)``); for ``"noise"`` also
        not within the range floor of 1. Its meaning per
        type is given in the module docstring.
    ``T``
        Block length (default: the observational ``T``).
    ``off_target``
        0 (default), or signed with ``|off_target|`` in :data:`STRENGTH_RANGE`.
        When nonzero, one observed non-target variable also receives a ``"shift"`` of ``off_target * sd_obs``: the realised targets
        then differ from the declared ones, which are kept in
        ``targets_intended``.
    ``edges_off``
        List of ``(cause, effect, lag)`` cross edges whose coefficient is set to
        zero in this block (default none) -- a regime in which a mechanism is
        switched off. Interaction terms of the effect that read the same parent
        at the same lag are switched off with it. Each effect is recorded as a
        ``"mechanism"`` target, and must not be one of the block's own targets.
    ``onset``
        >= 0 and < ``T`` (default 0). With 0 the regime is active from the start
        of the block's burn-in, so the block is stationary under it. With
        ``k > 0`` the regime switches on at the block's first row, after an
        observational burn-in, so the block opens in the system's real
        transient; ``k`` is recorded as the number of rows to treat as
        transient.
    """
    if interventions is None:
        return None
    if isinstance(interventions, (str, bytes, dict)) or not isinstance(
        interventions, (list, tuple)
    ):
        raise TypeError(
            f"interventions must be None or a list of block dicts, got "
            f"{type(interventions).__name__}"
        )
    if not interventions:
        raise ValueError(
            "interventions=[] requests zero blocks; pass None to turn "
            "interventions off"
        )
    if T <= max(max_lag, 1):
        # L_ref is measured on the observational rows, which start at
        # max(max_lag, 1) like a block's: too short a sample has none.
        raise ValueError(
            f"interventions need an observational T > max(max_lag, 1) = "
            f"{max(max_lag, 1)}, got T={T}"
        )
    out = []
    for b, block in enumerate(interventions):
        where = f"interventions[{b}]"
        if not isinstance(block, dict):
            raise TypeError(f"{where} must be a dict, got {type(block).__name__}")
        unknown = sorted(set(map(str, block)) - set(_BLOCK_KEYS))
        if unknown or not all(isinstance(k, str) for k in block):
            raise ValueError(
                f"{where}: unknown key(s) {unknown or list(block)}; allowed "
                f"{list(_BLOCK_KEYS)}"
            )

        itype = block.get("type", "hard")
        if not isinstance(itype, str) or itype not in INTERVENTION_TYPES:
            raise ValueError(
                f"{where}: type must be one of {INTERVENTION_TYPES}, got {itype!r}"
            )

        targets = block.get("targets", "auto")
        n_targets = _int(where, "n_targets", block.get("n_targets", 1), 1, n_vars)
        if isinstance(targets, str):
            if targets != "auto":
                raise ValueError(
                    f"{where}: targets must be 'auto' or a list of indices, got "
                    f"{targets!r}"
                )
        else:
            if not isinstance(targets, (list, tuple)) or not targets:
                raise ValueError(
                    f"{where}: targets must be 'auto' or a non-empty list of "
                    f"indices, got {targets!r}"
                )
            targets = tuple(
                _int(where, "target index", t, 0, n_vars - 1) for t in targets
            )
            if len(set(targets)) < len(targets):
                raise ValueError(f"{where}: duplicate targets {list(targets)}")
            targets = tuple(sorted(targets))
            # Unused with explicit targets: normalised to its default (a valid
            # value, so the canonical spec replays through this validator).
            n_targets = 1

        assignment = block.get("assignment", "randomised")
        if not isinstance(assignment, str) or assignment not in HARD_ASSIGNMENTS:
            raise ValueError(
                f"{where}: assignment must be one of {HARD_ASSIGNMENTS}, got "
                f"{assignment!r}"
            )
        persistence = _real(where, "persistence", block.get("persistence", 0.0))
        if not 0.0 <= persistence < 1.0:
            raise ValueError(
                f"{where}: persistence must be in [0, 1), got {persistence}"
            )
        if itype != "hard":
            assignment = "randomised"
            persistence = 0.0
        elif assignment == "constant":
            persistence = 0.0
        elif persistence > 0.0 and max_lag < 1:
            # The assignment is AR(1) at lag 1, a self-link a max_lag=0 ground
            # truth has no cell for; refuse rather than drop it from the truth.
            raise ValueError(
                f"{where}: persistence={persistence} makes the assignment AR(1) "
                f"at lag 1, which a max_lag=0 ground truth cannot represent"
            )

        strength = _real(where, "strength", block.get("strength", 1.0))
        lo_s, hi_s = STRENGTH_RANGE
        # A direction is meaningful only for a level: a shift or a constant
        # clamp may go below the observational mean. A scale (randomised sd,
        # mechanism factor, noise factor) has no sign.
        signed = itype == "shift" or (itype == "hard" and assignment == "constant")
        if strength < 0 and not signed:
            raise ValueError(
                f"{where}: strength must be positive for a {itype!r} "
                f"{'randomised ' if itype == 'hard' else ''}block, got {strength}; "
                f"only shift and constant clamps take a signed strength"
            )
        # A constant clamp is an intervention at any level -- it severs the
        # target and removes its variance -- so do(X = mu_obs), strength 0, is
        # allowed; the floor guards perturbations that would round to nothing.
        clamp = itype == "hard" and assignment == "constant"
        if abs(strength) > hi_s or (not clamp and abs(strength) < lo_s):
            # Below the floor the change vanishes in float64 (1 + 5e-324 == 1):
            # a block recorded as an intervention that changes nothing.
            raise ValueError(
                f"{where}: |strength| must be in [{lo_s:g}, {hi_s:g}], got "
                f"{strength}"
            )
        if itype == "noise" and 1.0 - lo_s < strength < 1.0 + lo_s:
            raise ValueError(
                f"{where}: a noise intervention with strength {strength} leaves "
                f"the innovation (numerically) unchanged -- it is no intervention"
            )

        T_b = _int(where, "T", block.get("T", T), 1)
        onset = _int(where, "onset", block.get("onset", 0), 0)
        if onset >= T_b:
            raise ValueError(f"{where}: onset={onset} must be < T={T_b}")
        if T_b - onset <= max(max_lag, 1):
            # The simulator's first state-dependent row is max(max_lag, 1), so
            # fewer stable rows leave no row to measure anything on.
            raise ValueError(
                f"{where}: T - onset = {T_b - onset} stable rows; need more than "
                f"max(max_lag, 1) = {max(max_lag, 1)}"
            )

        off_target = _real(where, "off_target", block.get("off_target", 0.0))
        if (
            off_target != 0.0
            and not STRENGTH_RANGE[0] <= abs(off_target) <= STRENGTH_RANGE[1]
        ):
            raise ValueError(
                f"{where}: off_target must be 0 or have |off_target| in "
                f"[{STRENGTH_RANGE[0]:g}, {STRENGTH_RANGE[1]:g}], got {off_target}"
            )

        edges = block.get("edges_off", ())
        if not isinstance(edges, (list, tuple)):
            raise TypeError(f"{where}: edges_off must be a list of triples")
        canon_edges = []
        for e in edges:
            if not isinstance(e, (list, tuple)) or len(e) != 3:
                raise ValueError(
                    f"{where}: each edges_off entry must be (cause, effect, lag), "
                    f"got {e!r}"
                )
            c = _int(where, "edges_off cause", e[0], 0, n_vars - 1)
            j = _int(where, "edges_off effect", e[1], 0, n_vars - 1)
            lag = _int(where, "edges_off lag", e[2], 0, max_lag)
            if c == j:
                raise ValueError(
                    f"{where}: edges_off entry {tuple(e)} is a self-link; only "
                    f"cross edges can be switched off"
                )
            canon_edges.append((c, j, lag))
        if len(set(canon_edges)) < len(canon_edges):
            raise ValueError(f"{where}: duplicate edges_off entries")
        canon_edges = tuple(sorted(canon_edges))
        if isinstance(targets, tuple):
            clash = sorted({j for _c, j, _l in canon_edges} & set(targets))
            if clash:
                # One recorded change per variable: a target that also loses an
                # edge would carry two (and a hard target's equation is replaced
                # wholesale anyway).
                raise ValueError(
                    f"{where}: edges_off into target(s) {clash}; switch edges off "
                    f"only on non-target variables"
                )

        out.append(
            {
                "targets": targets,
                "n_targets": n_targets,
                "type": itype,
                "assignment": assignment,
                "persistence": persistence,
                "strength": strength,
                "T": T_b,
                "off_target": off_target,
                "edges_off": canon_edges,
                "onset": onset,
            }
        )
    return tuple(out)


def ancestor_graphs(gt):
    """``(lagged, pairs)``: total-effect ancestry of a lagged ground truth.

    ``lagged[i, j, k]`` is 1 when a directed path runs from ``i`` at ``t - k`` to
    ``j`` at ``t`` in the time-unrolled graph, for ``k`` in ``0..max_lag`` --
    through any interior, autoregressive self-links included, so ``lagged`` is a
    superset of ``gt``. ``lagged[i, i, 0]`` is always 0. ``pairs[i, j]`` is 1
    when ``i`` is an ancestor of ``j`` at ANY total lag (``i != j``); it is not
    bounded by ``max_lag``.
    """
    gt = np.asarray(gt)
    d, max_lag = gt.shape[0], gt.shape[2] - 1
    lagged = np.zeros_like(gt, dtype=np.int8)
    for src in range(d):
        seen = set()
        frontier = []
        for nxt in range(d):
            for lag in range(max_lag + 1):
                if gt[src, nxt, lag] and (nxt, lag) not in seen:
                    seen.add((nxt, lag))
                    frontier.append((nxt, lag))
        while frontier:
            node, spent = frontier.pop()
            if not (node == src and spent == 0):
                lagged[src, node, spent] = 1
            for nxt in range(d):
                for lag in range(max_lag + 1 - spent):
                    if gt[node, nxt, lag] and (nxt, spent + lag) not in seen:
                        seen.add((nxt, spent + lag))
                        frontier.append((nxt, spent + lag))
    adj = gt.any(axis=2)
    pairs = np.zeros((d, d), dtype=np.int8)
    for src in range(d):
        stack = [n for n in range(d) if adj[src, n]]
        reach = set(stack)
        while stack:
            node = stack.pop()
            for n in range(d):
                if adj[node, n] and n not in reach:
                    reach.add(n)
                    stack.append(n)
        for n in reach:
            if n != src:
                pairs[src, n] = 1
    return lagged, pairs


def _realised_graph(terms, inter, scale, severed, N, max_lag):
    """``(N, N, max_lag + 1)`` direct graph of the equations actually simulated.

    A cell is an edge when a nonzero main-effect or interaction coefficient, or
    a variance-only term, reads the parent at that lag. A ``severed`` target has
    no incoming edges: its whole equation is replaced (the caller adds back the
    lag-1 self-link of a persistent randomised assignment, which is AR(1)). Built from the same terms
    the simulator runs, so with nothing perturbed it is the bundle's
    ``ground_truth`` (a test pins that).
    """
    g = np.zeros((N, N, max_lag + 1), dtype=np.int8)
    for j in range(N):
        if j in severed:
            continue
        for i, lag, c, _fn in terms[j]:
            if c != 0.0:
                g[i, j, lag] = 1
        for a, la, b, lb, c, _g in inter[j]:
            if c != 0.0:
                g[a, j, la] = g[b, j, lb] = 1
        for i, lag, _c in scale[j]:
            g[i, j, lag] = 1
    return g


def _resolve(links, func_map, N):
    out = {}
    for j in range(N):
        rp = []
        for it, coeff, f in links.get(j, []):
            i, lagneg = it
            fn = f if callable(f) else func_map[str(f)]
            rp.append((int(i), -int(lagneg), float(coeff), fn))
        out[j] = rp
    return out


def _resolve_inter(interaction_links, N):
    out = {}
    for j in range(N):
        rp = []
        for rec in (interaction_links or {}).get(j, []):
            (ita, itb), coeff = rec[0], rec[1]
            g = rec[2] if len(rec) > 2 else None
            rp.append(
                (int(ita[0]), -int(ita[1]), int(itb[0]), -int(itb[1]), float(coeff), g)
            )
        out[j] = rp
    return out


def _resolve_scale(scale_links, N):
    out = {}
    for j in range(N):
        out[j] = [
            (int(i), -int(lagneg), float(coeff))
            for (i, lagneg), coeff, _f in (scale_links or {}).get(j, [])
        ]
    return out


def _det(X, t, mean_terms, inter_terms):
    det = 0.0
    for i, lag, coeff, fn in mean_terms:
        det += coeff * fn(X[t - lag, i])
    for a, la, b, lb, coeff, g in inter_terms:
        if g is not None:
            det += coeff * float(g(X[t - la, a], X[t - lb, b]))
            continue
        det += coeff * np.tanh(X[t - la, a]) * np.tanh(X[t - lb, b])
    return det


def _simulate_block(
    *,
    base,
    alt,
    base_inter,
    alt_inter,
    scale,
    log_offset,
    order,
    N,
    max_lag,
    Tb,
    regime,
    rng,
    regime_start,
    forced,
    shift,
    noise_factor,
    noise_sd=1.0,
):
    """Per-step simulation mirroring ``simulate_scp_with_scale_edges``.

    ``alt``/``alt_inter`` replace ``base``/``base_inter`` for ``t >=
    regime_start``; ``forced[j]`` (a length-``Tb`` array) overrides ``x_j`` there,
    after its shock has been drawn, so the shock stream is consumed exactly as
    in the unperturbed system; ``shift[j]`` is added to the mean and
    ``noise_factor[j]`` multiplies the innovation. With every perturbation empty
    this reproduces ``simulate_scp_with_scale_edges`` bit for bit (a test pins
    that), which is what keeps the two from drifting apart.
    """
    X = np.zeros((Tb, N))
    X[: max(max_lag, 1)] = rng.standard_normal((max(max_lag, 1), N))
    for t in range(max(max_lag, 1), Tb):
        on = t >= regime_start
        terms = alt if on else base
        inter_terms_t = alt_inter if on else base_inter
        for j in order:
            det = _det(X, t, terms[j], inter_terms_t[j])
            if on and j in shift:
                det += shift[j]
            if scale[j]:
                log_sigma = log_offset[j]
                for i, lag, coeff in scale[j]:
                    log_sigma += coeff * np.tanh(X[t - lag, i])
                n = np.exp(log_sigma) * rng.standard_normal()
            else:
                n = _draw_noise(regime, det, X[t - 1, j], rng)
            if on and j in noise_factor:
                n = n * noise_factor[j]
            u = det + noise_sd * n
            X[t, j] = _g_pnl(u) if regime == "pnl" else u
            if on and j in forced:
                X[t, j] = forced[j][t]
    return X


#: Regimes whose innovation is Gaussian given the past (pnl through an
#: invertible map), where the Gaussian KL is exact.
_GAUSSIAN_INNOVATION = ("gaussian", "heteroscedastic", "history_dependent", "pnl")


def _gauss_L(gaps, sigma0, sigma1):
    """``2 E[KL(P_I || P_0)]`` for Gaussian conditionals, averaged over rows.

    Row ``t`` has observational conditional ``N(m_t, sigma0_t^2)`` and
    interventional ``N(m_t + gap_t, sigma1_t^2)``, so its term is
    ``2 log(sigma0_t / sigma1_t) + (sigma1_t^2 + gap_t^2) / sigma0_t^2 - 1``.
    The scales are per row because variance-only parents and the
    state-dependent regimes make them vary in time.
    """
    gaps = np.asarray(gaps, dtype=float)
    if not gaps.size:
        # Validation guarantees rows; an empty average would read as "no change".
        raise ValueError("no rows to compute L on")
    s0 = np.asarray(sigma0, dtype=float)
    s1 = np.asarray(sigma1, dtype=float)
    terms = 2.0 * np.log(s0 / s1) + (s1**2 + gaps**2) / s0**2 - 1.0
    return float(np.mean(terms))


def simulate_intervention_blocks(
    spec,
    *,
    seed,
    stream,
    links,
    func_map,
    interaction_links,
    scale_links,
    scale_log_offset,
    n_vars,
    max_lag,
    regime,
    X_obs,
    observed,
    heavy,
    errors,
    spectral_radius,
):
    """Simulate every block of a canonical ``spec``.

    Returns ``(blocks, records)``: ``blocks[b]`` is the raw full-space
    ``(T_b, n_vars)`` array, ``records[b]`` its realised description (lists of
    records, JSON-safe). ``stream(seed, "intervention", b, k)`` supplies the
    per-block substreams -- k=0 shocks, k=1 hard assignments (with the target
    index appended), k=2 target selection and mechanism signs, k=3 the
    off-target leak. A block's streams are keyed by its
    POSITION ``b``, so appending blocks or truncating the list never changes the
    ones kept; deleting a block from the middle renumbers, and so redraws, every
    block after it. ``errors`` is ``(DegenerateSCPError, UnstableSCPError)``;
    ``spectral_radius(links, n_vars)`` is the generator's companion radius
    (contemporaneous links included), injected to avoid a circular import.
    """
    Degenerate, Unstable = errors
    N = n_vars
    names = [f"X{i}" for i in range(N)]
    obs_set = set(observed)
    mu = X_obs.mean(axis=0)
    sd = X_obs.std(axis=0)
    base = _resolve(links, func_map, N)
    base_inter = _resolve_inter(interaction_links, N)
    scale = _resolve_scale(scale_links, N)
    log_offset = {j: 0.0 for j in range(N)}
    if scale_log_offset:
        log_offset.update({int(j): float(v) for j, v in dict(scale_log_offset).items()})
    order = contemporaneous_order(links, N)
    cross_parents = {
        j: sorted({i for i, _lag, c, _f in base[j] if i != j and c != 0.0})
        for j in range(N)
    }
    # Any incoming cross edge, variance-only included: what makes a hard, shift
    # or noise target informative about incoming edges.
    any_parents = {
        j: sorted(set(cross_parents[j]) | {i for i, _lag, _c in scale[j] if i != j})
        for j in range(N)
    }
    blocks, records = [], []
    for b, blk in enumerate(spec):
        sel = stream(seed, "intervention", b, 2)
        itype = blk["type"]
        edge_effects = {j for _c, j, _l in blk["edges_off"]}
        if blk["targets"] == "auto":
            # A mechanism change needs a mean-effect coefficient to perturb;
            # the other types only need an incoming edge to be informative.
            eligible = cross_parents if itype == "mechanism" else any_parents
            pool = [j for j in sorted(obs_set) if eligible[j] and j not in edge_effects]
            if len(pool) < blk["n_targets"]:
                raise Degenerate(
                    f"interventions[{b}]: targets='auto' needs {blk['n_targets']} "
                    f"observed variable(s) with a cross parent, the graph has "
                    f"{len(pool)} (seed={seed})"
                )
            targets = sorted(
                int(t) for t in sel.choice(pool, size=blk["n_targets"], replace=False)
            )
        else:
            targets = list(blk["targets"])
            hidden = [t for t in targets if t not in obs_set]
            if hidden:
                raise Degenerate(
                    f"interventions[{b}]: target(s) {hidden} are latent in this "
                    f"bundle (confound_fraction hid them; seed={seed})"
                )
        if itype == "mechanism":
            bare = [t for t in targets if not cross_parents[t]]
            if bare:
                raise Degenerate(
                    f"interventions[{b}]: mechanism target(s) {bare} have no "
                    f"mean-effect cross parent -- there is no coefficient to change "
                    f"(variance-only parents are not perturbed; seed={seed})"
                )
        for c, j, lag in blk["edges_off"]:
            if j not in obs_set:
                # The effect becomes a realised target, and a realised target
                # that is not a column of the block cannot be used by anyone.
                raise Degenerate(
                    f"interventions[{b}]: edges_off effect {j} is latent in this "
                    f"bundle (confound_fraction hid it; seed={seed})"
                )
            if not any(i == c and lg == lag for i, lg, _c, _f in base[j]):
                variance_only = any(i == c and lg == lag for i, lg, _c in scale[j])
                raise Degenerate(
                    f"interventions[{b}]: edges_off ({c}, {j}, {lag}) is "
                    + (
                        "a variance-only edge; only mean-effect edges can be "
                        "switched off"
                        if variance_only
                        else "not an edge of this graph"
                    )
                    + f" (seed={seed})"
                )
            if j in targets:
                raise ValueError(
                    f"interventions[{b}]: edges_off into target {j}; switch edges "
                    f"off only on non-target variables"
                )
        leak = None
        if blk["off_target"] != 0.0:
            # Never a variable whose equation this block already changes, so
            # each realised target carries exactly one recorded change.
            touched = set(targets) | {j for _c, j, _l in blk["edges_off"]}
            pool = [j for j in sorted(obs_set) if j not in touched]
            if not pool:
                raise Degenerate(
                    f"interventions[{b}]: off_target needs an observed non-target "
                    f"variable and there is none (seed={seed})"
                )
            # Its own substream, so turning the leak on never changes the draws
            # of the intended intervention (mechanism signs come from `sel`).
            leak = int(stream(seed, "intervention", b, 3).choice(pool))

        alt = {j: list(base[j]) for j in range(N)}
        alt_inter = {j: list(base_inter[j]) for j in range(N)}
        forced, shift, noise_factor = {}, {}, {}
        per_target = []
        coeff_changes = {}
        for t_ in targets:
            rec = {"var": names[t_], "full_index": t_, "type": itype}
            if itype == "hard":
                alt[t_] = []
                alt_inter[t_] = []
                rec["severed"] = True
                rec["assignment"] = blk["assignment"]
            else:
                rec["severed"] = False
            per_target.append(rec)
            if itype == "mechanism":
                signs = sel.choice((-1.0, 1.0), size=len(alt[t_]) + len(alt_inter[t_]))
                k = 0
                changed = []
                new_terms = []
                for i, lag, c, fn in alt[t_]:
                    if i == t_:
                        new_terms.append((i, lag, c, fn))
                        continue
                    c2 = c * (1.0 + blk["strength"]) ** signs[k]
                    k += 1
                    changed.append(
                        {"parent": names[i], "lag": lag, "before": c, "after": c2}
                    )
                    new_terms.append((i, lag, c2, fn))
                new_inter = []
                for a, la, b2, lb, c, g in alt_inter[t_]:
                    c2 = c * (1.0 + blk["strength"]) ** signs[k]
                    k += 1
                    changed.append(
                        {
                            "parent": f"{names[a]}*{names[b2]}",
                            "lag": [la, lb],
                            "before": c,
                            "after": c2,
                        }
                    )
                    new_inter.append((a, la, b2, lb, c2, g))
                alt[t_], alt_inter[t_] = new_terms, new_inter
                coeff_changes[t_] = changed
            elif itype == "shift":
                shift[t_] = blk["strength"] * float(sd[t_])
            elif itype == "noise":
                noise_factor[t_] = blk["strength"]

        off_rec = []
        for c, j, lag in blk["edges_off"]:
            new_terms, before = [], None
            for i, lg, cf, fn in alt[j]:
                if i == c and lg == lag:
                    before = cf
                    new_terms.append((i, lg, 0.0, fn))
                else:
                    new_terms.append((i, lg, cf, fn))
            alt[j] = new_terms
            # An interaction term reading the same parent at the same lag is the
            # same edge carrying a different functional form: switch it off too,
            # or the cause still moves the effect.
            new_inter, inter_off = [], []
            for (a, la, b2, lb, cf, g), orig in zip(alt_inter[j], base_inter[j]):
                if (a == c and la == lag) or (b2 == c and lb == lag):
                    # "before" from the unperturbed term: another edges_off on
                    # this interaction's other parent may already have zeroed it.
                    inter_off.append(
                        {
                            "parents": [names[a], names[b2]],
                            "lag": [la, lb],
                            "before": orig[4],
                        }
                    )
                    new_inter.append((a, la, b2, lb, 0.0, g))
                else:
                    new_inter.append((a, la, b2, lb, cf, g))
            alt_inter[j] = new_inter
            off_rec.append(
                {
                    "cause": names[c],
                    "effect": names[j],
                    "lag": lag,
                    "before": before,
                    "interaction_terms_off": inter_off,
                }
            )
            coeff_changes.setdefault(j, []).append(
                {"parent": names[c], "lag": lag, "before": before, "after": 0.0}
            )
        if leak is not None:
            shift[leak] = blk["off_target"] * float(sd[leak])

        # The finite-horizon divergence cap below misses a slow explosion: a
        # mechanism factor can push the companion radius just past 1 and the
        # trajectory still be finite at this T. Reject on the radius of the
        # equations the block actually runs, from coefficients alone, so the
        # verdict is the same under every mechanism (rejection stays paired).
        # Every block, not only mechanism ones: with signed coefficients even
        # zeroing one (edges_off, a severed target) can raise the radius.
        sim_links = {
            j: [((i, -lag), c, None) for i, lag, c, _fn in alt[j]] for j in range(N)
        }
        if itype == "hard" and blk["persistence"] > 0.0:
            # A persistent assignment is AR(1) in the target itself, so its root
            # `persistence` is part of the system (the same self-link the block
            # graph keeps). It is < 1 by validation; the recorded radius must
            # still see it, or a stricter cut downstream keeps slow mixers.
            for t_ in targets:
                sim_links[t_] = [((t_, -1), blk["persistence"], None)]
        sr = spectral_radius(sim_links, N)
        if not sr < 1.0:
            raise Unstable(
                f"interventions[{b}]: the {itype} block is not stationary "
                f"(companion spectral radius {sr:.4f} >= 1; seed={seed}). Skip "
                f"the seed; the intervention is never rescaled to rescue it."
            )

        T_b, onset = blk["T"], blk["onset"]
        Tb = T_b + BLOCK_BURN_IN
        regime_start = BLOCK_BURN_IN if onset > 0 else 0
        if itype == "hard":
            for t_ in targets:
                if blk["assignment"] == "constant":
                    forced[t_] = np.full(
                        Tb, float(mu[t_]) + blk["strength"] * float(sd[t_])
                    )
                else:
                    z = stream(seed, "intervention", b, 1, t_).standard_normal(Tb)
                    phi = blk["persistence"]
                    if phi > 0.0:
                        v = np.empty(Tb)
                        v[0] = z[0]
                        a = math.sqrt(1.0 - phi * phi)
                        for s_ in range(1, Tb):
                            v[s_] = phi * v[s_ - 1] + a * z[s_]
                    else:
                        v = z
                    forced[t_] = float(mu[t_]) + blk["strength"] * float(sd[t_]) * v

        X = _simulate_block(
            base=base,
            alt=alt,
            base_inter=base_inter,
            alt_inter=alt_inter,
            scale=scale,
            log_offset=log_offset,
            order=order,
            N=N,
            max_lag=max_lag,
            Tb=Tb,
            regime=regime,
            rng=stream(seed, "intervention", b, 0),
            regime_start=regime_start,
            forced=forced,
            shift=shift,
            noise_factor=noise_factor,
        )[BLOCK_BURN_IN:]
        if not np.all(np.isfinite(X)) or np.abs(X).max() > (1e9 if heavy else 1e6):
            raise Unstable(
                f"interventions[{b}]: the {itype} block diverged "
                f"(max|x|={np.abs(X).max():.3g}; seed={seed}). Skip the seed; the "
                f"intervention is never rescaled to rescue it."
            )

        stable = X[onset:]
        realised = list(per_target)
        if leak is not None:
            realised.append(
                {
                    "var": names[leak],
                    "full_index": leak,
                    "type": "shift",
                    "severed": False,
                    "off_target": True,
                }
            )
        # An edges_off effect that is not itself a target is a mechanism change
        # nobody declared as a target: record it as one, so the realised
        # targets are the variables whose equation actually changed.
        for j in sorted({j for _c, j, _l in blk["edges_off"]} - set(targets)):
            realised.append(
                {
                    "var": names[j],
                    "full_index": j,
                    "type": "mechanism",
                    "severed": False,
                    "edges_off": True,
                }
            )
        for rec in realised:
            j = rec["full_index"]
            rec.setdefault("off_target", False)
            rec.setdefault("edges_off", False)
            s_obs = float(sd[j]) if sd[j] > 0 else 1.0
            rec["obs_mean"] = float(mu[j])
            rec["obs_sd"] = float(sd[j])
            rec["block_mean"] = float(stable[:, j].mean())
            rec["block_sd"] = float(stable[:, j].std())
            rec["mean_shift_sd"] = (rec["block_mean"] - rec["obs_mean"]) / s_obs
            rec["sd_ratio"] = rec["block_sd"] / s_obs
            if j in coeff_changes:
                rec["coefficients"] = coeff_changes[j]
            if j in shift:
                rec["shift"] = shift[j]
            if j in noise_factor:
                rec["noise_factor"] = noise_factor[j]
            if j in forced:
                rec["assigned_mean"] = float(np.mean(forced[j][BLOCK_BURN_IN:]))
                rec["assigned_sd"] = float(np.std(forced[j][BLOCK_BURN_IN:]))
            # Local strength L = 2 E_Z[KL(P_I(X_j|Z) || P_0(X_j|Z))], Gaussian
            # form, against the parents' observational (ref) and in-block
            # (realised) distribution. Undefined for a hard target: the
            # conditional is replaced, not perturbed.
            if rec["severed"]:
                rec["L_ref"] = rec["L_realized"] = None
                rec["L_exact"] = False
                continue

            def _terms(Xs, j=j):
                """Per-row mean gap and observational / interventional scale."""
                rows = range(max(max_lag, 1), Xs.shape[0])
                gaps, s0, s1 = [], [], []
                fac = noise_factor.get(j, 1.0)
                for t in rows:
                    d0 = _det(Xs, t, base[j], base_inter[j])
                    d1 = _det(Xs, t, alt[j], alt_inter[j]) + shift.get(j, 0.0)
                    gaps.append(d1 - d0)
                    # The innovation scale each regime draws with -- the same
                    # rule as _draw_noise / the scale-edge branch above.
                    if scale[j]:
                        sc0 = math.exp(
                            log_offset[j]
                            + sum(c * np.tanh(Xs[t - lg, i]) for i, lg, c in scale[j])
                        )
                        sc1 = sc0
                    elif regime == "heteroscedastic":
                        sc0 = 0.3 + 0.7 * min(abs(d0), 5.0)
                        sc1 = 0.3 + 0.7 * min(abs(d1), 5.0)
                    elif regime == "history_dependent":
                        prev = Xs[t - 1, j]
                        sc0 = sc1 = math.sqrt(0.3 + 0.5 * min(prev * prev, 25.0))
                    else:
                        sc0 = sc1 = 1.0
                    s0.append(sc0)
                    s1.append(fac * sc1)
                return np.array(gaps), np.array(s0), np.array(s1)

            rec["L_ref"] = _gauss_L(*_terms(X_obs))
            rec["L_realized"] = _gauss_L(*_terms(stable))
            # Exact where the innovation is Gaussian given the past: gaussian,
            # heteroscedastic and history_dependent draw a scaled standard
            # normal, and pnl applies an invertible map (KL-invariant) to a
            # Gaussian. The other regimes' shapes are not Gaussian, so there it
            # is the Gaussian surrogate.
            rec["L_exact"] = bool(regime in _GAUSSIAN_INNOVATION)

        blocks.append(X)
        realised.sort(key=lambda r: r["full_index"])
        graph = _realised_graph(alt, alt_inter, scale, set(forced), N, max_lag)
        if itype == "hard" and blk["persistence"] > 0.0:
            # max_lag >= 1 here: canonical_interventions refuses persistence
            # at max_lag=0.
            # A persistent assignment is AR(1) in x_j itself, coefficient
            # `persistence`: every incoming edge is severed, but the lag-1
            # self-link is real (and is not a removed edge).
            for t_ in targets:
                graph[t_, t_, 1] = 1
        base_graph = _realised_graph(base, base_inter, scale, set(), N, max_lag)
        declared = targets
        records.append(
            {
                "block": b,
                "T": T_b,
                "onset": onset,
                "type": itype,
                "assignment": blk["assignment"] if itype == "hard" else None,
                "strength": blk["strength"],
                # Of the block's simulated main-effect equations; always < 1
                # (checked above). Lets a sweep apply a stricter cut later.
                "spectral_radius": float(sr),
                "targets_intended": [names[t] for t in declared],
                "targets": [r["var"] for r in realised],
                # Per realised target, ready for Intervention(...): the
                # block-level "type" describes the declared targets only, and
                # an off-target leak or an edges_off effect is not severed.
                # Only a severed, randomised target is hard and randomized.
                "intervention_type": {r["var"]: r["type"] for r in realised},
                "randomized": {
                    r["var"]: bool(r["severed"] and r.get("assignment") == "randomised")
                    for r in realised
                },
                "realised": realised,
                "edges_off": off_rec,
                # Direct edges of the FULL graph absent in this block: a hard
                # target's incoming edges and every edges_off cell. On a
                # confounded bundle these may name latent variables (severing
                # a target also cuts its latent confounding); filter by
                # var_names to compare with the observed ground_truth_block.
                "removed_edges": [
                    [names[i], names[j], int(k)]
                    for i, j, k in zip(*np.nonzero(base_graph & ~graph))
                ],
                # Edges still in the block's equations but not identifiable
                # from its data: a constant-clamped target never varies, so
                # its main effect on a child is absorbed into the intercept, an
                # interaction becomes a function of the co-parent alone, and a
                # variance edge only fixes the baseline scale. Kept in
                # ground_truth_block (the equations), listed here so scoring
                # can exclude them. Full space, like removed_edges.
                "uninformative_edges": [
                    [names[i], names[j], int(k)]
                    for i, j, k in zip(*np.nonzero(graph))
                    if itype == "hard"
                    and blk["assignment"] == "constant"
                    and i in targets
                ],
                # Popped by generate_scp into the block's entry; not JSON.
                "_graph": graph,
                "_base_graph": base_graph,
            }
        )
    return blocks, records
