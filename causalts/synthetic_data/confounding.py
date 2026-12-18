# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Post-processing utility to introduce latent confounders into SCP samples.

Usage::

    from causalts.synthetic_data.synthetic_datasets import erdos_renyi
    from causalts.synthetic_data.confounding import apply_confounding

    sample = erdos_renyi(seed=42, n_vars=15, T=500)
    confounded = apply_confounding(sample, confound_fraction=0.3, seed=42)

    confounded["df"]                  # observed variables only
    confounded["ground_truth"]        # direct GT (confounder edges removed)
    confounded["ground_truth_ancestral"]  # ancestral GT (transitive closure)
    confounded["confounder_nodes"]    # list of removed node names
    confounded["confounded_pairs"]    # [(Xi, Xj), ...] sharing a latent cause
"""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np


def _find_eligible_confounders(gt: np.ndarray) -> list[int]:
    """Return node indices that cause >=2 distinct other variables (fork)."""
    d = gt.shape[0]
    eligible = []
    for i in range(d):
        children = set()
        for j in range(d):
            if i == j:
                continue
            if gt[i, j, :].any():
                children.add(j)
        if len(children) >= 2:
            eligible.append(i)
    return eligible


def _transitive_closure_for_removed(
    gt_full: np.ndarray,
    removed: set[int],
    observed: list[int],
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Observed graph plus every path whose interior is entirely latent.

    Returns ``(gt_ancestral, truncated_pairs)``, where ``truncated_pairs`` lists
    the distinct observed ``(source, target)`` pairs that have a latent-interior
    path longer than ``max_lag``.

    Paths of any length are closed, so ``P -> L1 -> L2 -> C`` with both interior
    nodes latent yields ``P -> C``.

    Over-horizon paths are reported rather than truncated. Folding a lag back
    with ``min(lag_p + lag_c, max_lag)`` would assert an edge at the wrong time:
    ``P -> L`` and ``L -> C`` both at lag 2 induce a path at lag 4, not at
    ``max_lag=2``. A pair set rather than a count, because latent self-loops
    make the number of over-horizon paths unbounded.
    """
    d_full = gt_full.shape[0]
    max_lag = gt_full.shape[2] - 1
    obs_set = set(observed)
    obs_idx = {node: i for i, node in enumerate(observed)}
    d_obs = len(observed)

    gt_anc = np.zeros((d_obs, d_obs, max_lag + 1), dtype=np.int8)
    for i, ni in enumerate(observed):
        for j, nj in enumerate(observed):
            gt_anc[i, j, :] = gt_full[ni, nj, :]

    # Reachability with an accumulated lag, expanding only through latent
    # interiors. The lag budget bounds the search: every edge costs >= 0 and a
    # path may not exceed max_lag, but a zero-lag (contemporaneous) chain could
    # otherwise cycle, so visited states are keyed on (node, lag).
    truncated: set[tuple[int, int]] = set()
    for src in observed:
        # frontier: latent nodes reachable from src, with the lag spent so far
        seen: set[tuple[int, int]] = set()
        frontier: list[tuple[int, int]] = []
        # Latent nodes first reached OVER the horizon: their observed
        # descendants are all truncated, at no particular lag.
        over_frontier: list[int] = []
        for lat in range(d_full):
            if lat in obs_set or lat == src:
                continue
            for lag in range(max_lag + 1):
                if gt_full[src, lat, lag]:
                    if (lat, lag) not in seen:
                        seen.add((lat, lag))
                        frontier.append((lat, lag))
        while frontier:
            node, spent = frontier.pop()
            # A latent's SELF edge is a real transition: L(t-2) -> L(t-1) joins
            # two distinct time-unrolled nodes, so it is not skipped. Excluding
            # it costs 74-97 ancestral edges across 49-65 of 200 d=10 bundles,
            # AR self-links being ubiquitous. The (node, lag) visited key stops
            # zero-lag cycles; a positive self-lag walks the budget down.
            for nxt in range(d_full):
                for lag in range(max_lag + 1):
                    if not gt_full[node, nxt, lag]:
                        continue
                    total = spent + lag
                    if nxt in obs_set:
                        if total <= max_lag:
                            gt_anc[obs_idx[src], obs_idx[nxt], total] = 1
                        else:
                            truncated.add((src, nxt))
                        continue
                    if total > max_lag:
                        # Over budget but still inside the latent subgraph.
                        # Every observed node downstream is truncated, and the
                        # exact lag no longer matters, so the rest of the walk
                        # is plain reachability. Abandoning it here would lose
                        # (P, O) for P ->2 L1 ->2 L2 ->0 O at max_lag=3.
                        over_frontier.append(nxt)
                        continue
                    if (nxt, total) not in seen:
                        seen.add((nxt, total))
                        frontier.append((nxt, total))

        over_seen: set[int] = set()
        while over_frontier:
            node = over_frontier.pop()
            if node in over_seen:
                continue
            over_seen.add(node)
            for nxt in range(d_full):
                if not gt_full[node, nxt, :].any():
                    continue
                if nxt in obs_set:
                    truncated.add((src, nxt))
                elif nxt not in over_seen:
                    over_frontier.append(nxt)

    return gt_anc, sorted(truncated)


def _witnesses_ok(gt_full: np.ndarray, trial: list[int], d: int) -> bool:
    """Does every node in ``trial`` still have two children outside ``trial``?"""
    hidden = set(trial)
    for lat in trial:
        n = 0
        for c in range(d):
            if c != lat and c not in hidden and gt_full[lat, c, :].any():
                n += 1
                if n >= 2:
                    break
        if n < 2:
            return False
    return True


def latent_capacity_order(
    gt_full: np.ndarray,
    eligible: list[int],
    rng: np.random.Generator,
    d: int,
) -> list[int]:
    """Priority-ordered latent set that is feasible *as a whole*.

    Computed once, independently of ``confound_fraction``; each fraction takes
    a prefix. Every subset of a feasible latent set is feasible -- hiding fewer
    nodes only returns observed children -- so a prefix satisfies the witness
    rule without re-deciding anything, which makes the fraction nested and
    monotone. Deriving capacity per fraction instead makes the dial saturate:
    145/200 d=10 graphs then realise fewer nodes than requested at fraction 1.0.

    Not maximum-cardinality: one priority scan can fall a node short of the
    optimum, since with A -> {B, C} and B, C -> {W1, W2}, visiting A first
    yields {A} where {B, C} is feasible. The deterministic priority is what
    keeps sets nested and comparable across conditions, which is worth more
    here than one extra latent.
    """
    priority = [int(i) for i in rng.permutation(d)]
    eligible_set = set(eligible)
    chosen: list[int] = []
    for cand in [i for i in priority if i in eligible_set]:
        trial = chosen + [cand]
        if _witnesses_ok(gt_full, trial, d):
            chosen = trial
    return chosen


def _select_latents(
    gt_full: np.ndarray,
    eligible: list[int],
    n_wanted: int,
    rng: np.random.Generator,
    d: int,
) -> list[int]:
    """Choose latent nodes: nested in ``n_wanted``, each keeping 2 witnesses.

    Nesting comes from one priority permutation, drawn over all ``d`` nodes
    before eligibility is applied so it does not move when a condition changes
    the eligible set. Re-sampling per requested size instead leaves a size-k set
    that is not a subset of the size-(k+1) set (20/100 seeds at d=10), which
    makes a ``confound_fraction`` sweep vary WHICH variables are latent rather
    than how many.

    The witness rule -- a node is accepted only if it and every already-accepted
    latent keep two observed children -- is what makes each latent confound
    something. Judging eligibility on the full graph alone leaves 14.9% / 30.0%
    / 57.8% of removed nodes without two observed children at fraction 0.3 /
    0.6 / 1.0, and can empty the dataframe entirely.
    """
    capacity = latent_capacity_order(gt_full, eligible, rng, d)
    return sorted(capacity[:n_wanted])


def make_confounding_plan(
    graphs: list[np.ndarray],
    seed: int | None = None,
) -> list[int]:
    """One latent priority order feasible in EVERY supplied condition graph.

    For a joint design -- ``scale_frac`` x ``confound_fraction``, or gaussian
    versus decoupled at a fixed fraction -- eligibility must not be recomputed
    per condition. It derives from ``ground_truth``, which includes scale edges,
    so a condition that changes those edges changes which nodes qualify and how
    many are wanted: at d=8 and ``confound_fraction=0.4`` the latent set moves
    in 173/200 seeds between no-scale and ``scale_frac=0.15``. Conditions then
    hold different observed variables and nothing along the axis is paired.

    Pass the returned plan as ``confounder_plan`` to every condition::

        plan = make_confounding_plan([b_lo["ground_truth"], b_hi["ground_truth"]],
                                     seed=0)
        lo = apply_confounding(b_lo, 0.4, confounder_plan=plan)
        hi = apply_confounding(b_hi, 0.4, confounder_plan=plan)

    A node enters the plan only if it is an eligible fork with two surviving
    observed children in *all* graphs, so the observed variable set is identical
    across conditions by construction rather than by luck.
    """
    if not graphs:
        raise ValueError("make_confounding_plan needs at least one graph")
    for g in graphs:
        # Checked on every axis: a leading-axis-only check admits (3, 4, 2) and
        # defers (3, 2, 2) to an incidental IndexError.
        if g.ndim != 3 or g.shape[0] != g.shape[1] or g.shape[0] < 1 or g.shape[2] < 1:
            raise ValueError(
                "each graph must be a (d, d, max_lag + 1) array; got shape "
                f"{tuple(g.shape)}"
            )
    d = graphs[0].shape[0]
    if any(g.shape[0] != d for g in graphs):
        raise ValueError("all graphs must have the same number of variables")

    eligible_all = set(range(d))
    for g in graphs:
        eligible_all &= set(_find_eligible_confounders(g))

    rng = np.random.default_rng(seed)
    priority = [int(i) for i in rng.permutation(d)]
    chosen: list[int] = []
    for cand in [i for i in priority if i in eligible_all]:
        trial = chosen + [cand]
        if all(_witnesses_ok(g, trial, d) for g in graphs):
            chosen = trial
    return chosen


def apply_confounding(
    sample: dict,
    confound_fraction: float = 0.3,
    seed: int | None = None,
    confounder_plan: list[int] | None = None,
) -> dict:
    """Remove a fraction of eligible nodes as latent confounders.

    Parameters
    ----------
    sample : dict
        Output of ``SCPGraphGenerator.sample()`` or ``topology_scp()`` etc.
        Must contain keys: ``df``, ``ground_truth``, ``var_names``, ``max_lag``.
    confound_fraction : float
        Fraction of eligible nodes (those with >=2 distinct children) to
        remove as latent confounders.  0.0 = no confounders, 1.0 = remove
        all eligible nodes that can be removed while each retains two observed
        children.  Selection is NESTED: the set chosen at a smaller fraction is
        a subset of the set chosen at a larger one with the same seed, so a
        sweep over this axis varies how many variables are latent and not which.
        Must be in ``[0, 1]``.
        The fraction is taken of the feasible CAPACITY -- the largest latent set
        this priority scan can hide while each retains two observed children --
        not of the raw eligible count, which the witness rule can never grant in
        full. ``n_confounders_capacity``, ``n_confounders_realised`` and
        ``confound_fraction_realised`` report what actually happened.
    seed : int or None
        Random seed for confounder selection.
    confounder_plan : list of int or None
        A latent priority order from :func:`make_confounding_plan`. Required for
        a PAIRED joint design: without it eligibility is recomputed from this
        sample's own ``ground_truth``, so a condition that changes the graph --
        notably ``scale_frac``, since scale edges are in the union ground truth
        -- changes which variables are latent. ``confound_fraction`` is paired
        across mechanism and across noise regimes that leave ``ground_truth``
        unchanged; it is NOT paired with ``scale_frac`` or with entry into the
        decoupled scale regime unless a plan is supplied.

    Notes
    -----
    The returned bundle spans TWO index spaces. ``df``, ``ground_truth``,
    ``ground_truth_ancestral`` and ``var_names`` are compact observed-space;
    ``links``, ``scale_links``, ``interaction_links`` and ``scale_log_offset``
    are preserved unchanged in the original full space and are also exposed
    under ``*_full`` names. Use ``observed_indices``, ``full_to_observed`` and
    ``observed_to_full`` to move between them. The full-space DGP objects are
    deliberately not renumbered: marginalising a latent does not leave an SCP
    of the same form, so a compacted ``links`` would describe a different
    process rather than the same one relabelled.

    Returns
    -------
    dict
        Modified sample with keys:

        - ``df`` — observed variables only (confounder columns dropped)
        - ``ground_truth`` — 3D array, observed nodes only, confounder edges removed
        - ``ground_truth_ancestral`` — same but with every path whose interior
          is entirely latent, closed through chains of any length. Paths whose
          summed lag exceeds ``max_lag`` are OMITTED and counted in
          ``ancestral_truncated_pairs`` (with the boolean
          ``ancestral_projection_truncated``), never folded back onto
          ``max_lag``. Not ``generate_scp``'s ``ground_truth_total_effect``,
          which closes through observed interiors as well
        - ``ground_truth_full`` — original full graph (for reference)
        - ``confounder_nodes`` — list of removed node names
        - ``confounder_indices`` — list of removed node indices
        - ``confounded_pairs`` — list of (name_i, name_j) pairs that share a
          DIRECT latent common cause. Deduplicated. Pairs whose common cause
          reaches them only through a chain of several latents are not listed
          here; ``ground_truth_ancestral`` is the field that closes through
          chains
        - ``observed_nodes`` — list of observed node names
        - ``n_confounders`` — number of removed nodes
        - ``n_eligible`` — number of nodes eligible to be confounders
        - All other keys from the original sample are preserved.

    Raises
    ------
    ValueError
        If ``sample`` was already confounded, or carries interventional blocks
        (``generate_scp(..., interventions=...)``): their full-space blocks and
        block truths would not be cut down with the rest. Pass
        ``confound_fraction`` to :func:`generate_scp` instead.
    """
    if not 0.0 <= float(confound_fraction) <= 1.0:
        raise ValueError(
            f"confound_fraction must be in [0, 1]; got {confound_fraction!r}"
        )

    # Refused rather than composed: a second call's observed_indices are
    # relative to the first observed graph while the preserved full-space links
    # still refer to the original, so the maps would not connect the objects
    # they name.
    if "interventional" in sample:
        # Its blocks, block truths and total-effect fields are full-space and
        # would not be cut down with df / ground_truth / var_names.
        raise ValueError(
            "apply_confounding on a bundle with interventional blocks is not "
            "supported; pass confound_fraction to generate_scp instead, which "
            "simulates the blocks after confounding."
        )
    if "observed_indices" in sample or "ground_truth_full" in sample:
        raise ValueError(
            "apply_confounding has already been applied to this sample; "
            "mapping composition across repeated calls is not implemented. "
            "Start from the unconfounded bundle and use a larger "
            "confound_fraction, or supply confounder_plan."
        )

    gt_full = sample["ground_truth"].copy()
    var_names = list(sample["var_names"])
    d = len(var_names)
    max_lag = sample["max_lag"]

    eligible = _find_eligible_confounders(gt_full)
    n_eligible = len(eligible)

    # 0.0 removes nothing. A ``max(1, ...)`` floor here would hide one node at
    # a zero fraction.
    rng = np.random.default_rng(seed)
    if confounder_plan is None:
        capacity = latent_capacity_order(gt_full, eligible, rng, d)
    else:
        try:
            raw = list(confounder_plan)
        except TypeError as exc:
            raise ValueError(
                "confounder_plan must be an iterable of integer node indices"
            ) from exc
        # Validated, not coerced: int() would accept 0.9 and "0", and a
        # duplicate index passes feasibility because only the SET of hidden
        # nodes is consulted, so plan=[0, 0] hides one node while the counts
        # report two.
        if any(
            isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
            for x in raw
        ):
            raise ValueError(
                "confounder_plan must contain integer node indices; got "
                f"{[type(x).__name__ for x in raw]}"
            )
        capacity = [int(x) for x in raw]
        if len(capacity) != len(set(capacity)):
            raise ValueError(f"confounder_plan contains duplicate indices: {capacity}")
        unknown = [i for i in capacity if not 0 <= i < d]
        if unknown:
            raise ValueError(
                f"confounder_plan holds out-of-range indices {unknown} for a "
                f"{d}-variable sample"
            )
        if not _witnesses_ok(gt_full, capacity, d):
            raise ValueError(
                "confounder_plan is not feasible for this sample: hiding all of "
                f"{capacity} would leave some latent with fewer than two "
                "observed children"
            )

    if n_eligible == 0 or float(confound_fraction) == 0.0 or not capacity:
        out = _finalise(
            sample,
            gt_full,
            var_names,
            list(range(d)),
            [],
            [],
            n_eligible,
            len(capacity),
            0,
            float(confound_fraction),
            max_lag,
            capacity_order=capacity,
        )
        out["confounded_pairs_by_cause"] = {}
        return out

    # Relative to the feasible CAPACITY, not to n_eligible: the witness rule can
    # never grant ceil(1.0 * n_eligible) nodes, so that denominator saturates.
    n_wanted = min(math.ceil(confound_fraction * len(capacity)), len(capacity))
    confounder_indices = sorted(capacity[:n_wanted])
    removed = set(confounder_indices)
    observed = [i for i in range(d) if i not in removed]

    # Observed children sharing a removed parent. Deduplicated -- the pair list
    # is a set of relationships, and a pair with two latent common causes used
    # to appear twice, so len(confounded_pairs) was not the number of confounded
    # pairs. The cause-resolved view is kept alongside for anyone who needs it.
    pairs_by_cause: dict[str, list[tuple[str, str]]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    confounded_pairs: list[tuple[str, str]] = []
    for lat in confounder_indices:
        children_obs = [c for c in observed if c != lat and gt_full[lat, c, :].any()]
        here = []
        for ci in range(len(children_obs)):
            for cj in range(ci + 1, len(children_obs)):
                pair = (var_names[children_obs[ci]], var_names[children_obs[cj]])
                here.append(pair)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    confounded_pairs.append(pair)
        pairs_by_cause[var_names[lat]] = here

    out = _finalise(
        sample,
        gt_full,
        var_names,
        observed,
        confounder_indices,
        confounded_pairs,
        n_eligible,
        len(capacity),
        len(confounder_indices),
        float(confound_fraction),
        max_lag,
        capacity_order=capacity,
    )
    out["confounded_pairs_by_cause"] = pairs_by_cause
    return out


def _finalise(
    sample,
    gt_full,
    var_names,
    observed,
    confounder_indices,
    confounded_pairs,
    n_eligible,
    n_capacity,
    n_confounders,
    requested_fraction,
    max_lag,
    capacity_order=None,
):
    """Assemble the returned bundle, including the index bookkeeping."""
    d = len(var_names)
    removed = set(confounder_indices)
    obs_names = [var_names[i] for i in observed]

    d_obs = len(observed)
    gt_obs = np.zeros((d_obs, d_obs, max_lag + 1), dtype=np.int8)
    for i, ni in enumerate(observed):
        for j, nj in enumerate(observed):
            gt_obs[i, j, :] = gt_full[ni, nj, :]

    gt_anc, truncated_pairs = _transitive_closure_for_removed(
        gt_full, removed, observed
    )

    out = deepcopy(sample)
    out["df"] = sample["df"][obs_names].copy()
    out["ground_truth"] = gt_obs
    out["ground_truth_ancestral"] = gt_anc
    out["ground_truth_full"] = gt_full
    out["var_names"] = obs_names
    out["confounder_nodes"] = [var_names[i] for i in confounder_indices]
    # Plain ints: rng.choice yields numpy.int64, which json.dumps rejects.
    out["confounder_indices"] = [int(i) for i in confounder_indices]
    out["confounded_pairs"] = confounded_pairs
    out["observed_nodes"] = obs_names
    out["n_confounders"] = int(n_confounders)
    out["n_eligible"] = int(n_eligible)
    # Which observed relations the lag horizon is too short to express, and a
    # flag for callers that only need to know whether the projection is exact.
    out["ancestral_truncated_pairs"] = [
        (var_names[a], var_names[b]) for a, b in truncated_pairs
    ]
    out["ancestral_projection_truncated"] = bool(truncated_pairs)
    out["n_confounders_requested"] = int(
        min(math.ceil(requested_fraction * n_capacity), n_capacity)
    )
    out["n_confounders_capacity"] = int(n_capacity)
    out["n_confounders_realised"] = int(n_confounders)
    # The full priority order, not just the selected prefix: without it a
    # higher-fraction condition in the same design cannot be reconstructed
    # except by re-deriving capacity from external state.
    out["confounder_plan_full"] = [int(i) for i in (capacity_order or [])]
    out["confound_fraction_requested"] = float(requested_fraction)
    out["confound_fraction_realised"] = (
        float(n_confounders) / n_capacity if n_capacity else 0.0
    )
    # Saturation means the REQUEST was not met. Measuring it against n_eligible
    # instead flags almost every bundle, since capacity is normally below the
    # eligible count -- that fact gets its own flag, being what makes a fraction
    # of 1.0 hide fewer nodes than there are forks.
    out["selection_saturated"] = bool(n_confounders < out["n_confounders_requested"])
    out["capacity_below_eligible"] = bool(n_capacity < n_eligible)

    # --- index bookkeeping -------------------------------------------------
    # df, ground_truth and var_names are in the COMPACT OBSERVED space; links,
    # scale_links, interaction_links and scale_log_offset are deep-copied from
    # the input and remain in the ORIGINAL FULL space. That mismatch is not
    # fixable by renumbering: marginalising a latent variable does not leave an
    # SCP of the same form -- the observed process can acquire dependent
    # innovations and longer memory -- so a "compacted links" would be a
    # different, wrong DGP rather than the same one relabelled.
    #
    # So both spaces are named explicitly instead. The maps below are what any
    # caller needs to move between them, and the _full aliases make the space
    # of each object obvious at the point of use.
    out["observed_indices"] = [int(i) for i in observed]
    out["full_to_observed"] = {int(n): i for i, n in enumerate(observed)}
    out["observed_to_full"] = {i: int(n) for i, n in enumerate(observed)}
    # deepcopy, not an alias: a shared object would make a mutation through one
    # key appear under the other.
    for key in ("links", "scale_links", "interaction_links", "scale_log_offset"):
        if key in out:
            out[f"{key}_full"] = deepcopy(out[key])

    # Standardisation arrays ARE safely subsettable -- they are per-column
    # constants, not structure. Without the observed views,
    # subsample_scp(restandardize=True) on a confounded bundle raised
    # "operands could not be broadcast together with shapes (10,) (8,)".
    for key in ("standardize_center", "standardize_scale"):
        arr = sample.get(key)
        if arr is not None and np.size(arr) == d:
            out[f"{key}_observed"] = np.asarray(arr)[list(observed)]

    out["name"] = sample.get("name", "") + f" (confounded, {n_confounders} latent)"
    return out
