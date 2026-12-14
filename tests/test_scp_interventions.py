# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Interventional blocks on generate_scp.

The invariants are what make the blocks usable as a benchmark: off by default
changes nothing; on, the observational bundle is unchanged and each block is
independent of the others; a block that cannot be realised raises instead of
degrading; and what the record says happened is what the data show.
"""

import json
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from causalts.synthetic_data.interventions import (
    BLOCK_BURN_IN,
    _resolve,
    _resolve_inter,
    _resolve_scale,
    _simulate_block,
    ancestor_graphs,
    canonical_interventions,
)
from causalts.synthetic_data.structural_causal_processes import (
    contemporaneous_order,
    simulate_scp_with_scale_edges,
)
from causalts.synthetic_data.synthetic_datasets import (
    DegenerateSCPError,
    UnstableSCPError,
    _stream,
    generate_scp,
)

warnings.filterwarnings("ignore")

BASE = dict(n_vars=6, T=400, seed=3)


def _gen(**kw):
    return generate_scp(**{**BASE, **kw})


def _strip(bundle):
    """The observational part of a bundle, comparable across intervention specs."""
    meta = {k: v for k, v in bundle["meta"].items() if k != "interventions"}
    return bundle["df"], bundle["ground_truth"], meta, bundle["links"]


# ------------------------------------------------------------ off / pairing


def test_none_is_identical_to_omitting_the_argument():
    a, b = _gen(), _gen(interventions=None)
    pd.testing.assert_frame_equal(a["df"], b["df"])
    assert set(a) == set(b) and a["name"] == b["name"] and a["meta"] == b["meta"]


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"mechanism": "mlp"},
        {"noise_regime": "student_t"},
        {"interaction_frac": 1.0},
        {"noise_regime": "heteroscedastic_decoupled", "scale_frac": 0.2},
        {"contemp_fraction": 0.3},
        {"standardize": False},
    ],
)
def test_interventions_leave_the_observational_bundle_unchanged(kw):
    off = _gen(**kw)
    on = _gen(**kw, interventions=[{"targets": "auto"}, {"type": "shift"}])
    df0, gt0, meta0, links0 = _strip(off)
    df1, gt1, meta1, links1 = _strip(on)
    pd.testing.assert_frame_equal(df0, df1)
    np.testing.assert_array_equal(gt0, gt1)
    assert meta0 == meta1 and links0 == links1
    assert on["name"].startswith(off["name"])


def test_adding_a_block_does_not_perturb_the_others():
    a = [{"targets": "auto"}, {"type": "mechanism"}]
    b = a + [{"type": "noise", "strength": 2.0}]
    ba, bb = _gen(interventions=a), _gen(interventions=b)
    for ea, eb in zip(ba["interventional"], bb["interventional"]):
        pd.testing.assert_frame_equal(ea["df"], eb["df"])
        skip = ("df", "ground_truth_block")
        np.testing.assert_array_equal(
            ea["ground_truth_block"], eb["ground_truth_block"]
        )
        assert {k: v for k, v in ea.items() if k not in skip} == {
            k: v for k, v in eb.items() if k not in skip
        }


def test_same_call_twice_is_identical():
    spec = [{"targets": "auto", "persistence": 0.5}, {"type": "mechanism"}]
    a, b = _gen(interventions=spec), _gen(interventions=spec)
    for ea, eb in zip(a["interventional"], b["interventional"]):
        pd.testing.assert_frame_equal(ea["df"], eb["df"])


def test_the_block_simulator_mirrors_the_observational_one():
    """With no perturbation the block loop reproduces the base simulator bit for
    bit, across the code paths: main effects, interaction terms, variance-only
    edges, PNL and contemporaneous order."""
    for kw in (
        {},
        {"interaction_frac": 1.0, "mechanism": "spline"},
        {"noise_regime": "heteroscedastic_decoupled", "scale_frac": 0.2},
        {"noise_regime": "pnl", "contemp_fraction": 0.3},
        {"noise_regime": "history_dependent"},
        {"mechanism": "interaction", "n_vars": 8},
    ):
        b = _gen(**kw)
        N, L = len(b["var_names"]), b["max_lag"]
        regime = (
            "gaussian"
            if "decoupled" in b["meta"]["noise_regime"]
            else (b["meta"]["noise_regime"])
        )
        offs = b["scale_log_offset"]
        ref = simulate_scp_with_scale_edges(
            b["links"],
            b["scale_links"],
            N,
            L,
            200,
            regime,
            _stream(11, "intervention", 0, 0),
            b["func_map"],
            interaction_links=b["interaction_links"],
            log_offset=offs if any(b["scale_links"].values()) else None,
        )
        base = _resolve(b["links"], b["func_map"], N)
        inter = _resolve_inter(b["interaction_links"], N)
        mine = _simulate_block(
            base=base,
            alt=base,
            base_inter=inter,
            alt_inter=inter,
            scale=_resolve_scale(b["scale_links"], N),
            log_offset={j: float((offs or {}).get(j, 0.0)) for j in range(N)},
            order=contemporaneous_order(b["links"], N),
            N=N,
            max_lag=L,
            Tb=200 + BLOCK_BURN_IN,
            regime=regime,
            rng=_stream(11, "intervention", 0, 0),
            regime_start=0,
            forced={},
            shift={},
            noise_factor={},
        )[BLOCK_BURN_IN:]
        np.testing.assert_array_equal(mine, ref)


# ------------------------------------------------------------- semantics


def _raw_block(bundle, b):
    e = bundle["interventional"][b]
    Z = e["df"].to_numpy()
    if bundle["meta"]["standardized"]:
        Z = Z * bundle["standardize_scale"] + bundle["standardize_center"]
    return Z, e


def test_hard_randomised_target_is_severed_and_varies():
    b = _gen(interventions=[{"targets": "auto", "strength": 1.0}])
    Z, e = _raw_block(b, 0)
    j = e["realised"][0]["full_index"]
    parents = {i for (i, _l), c, _f in b["links"][j] if i != j}
    assert parents
    for i in parents:
        r = np.corrcoef(Z[1:, j], Z[:-1, i])[0, 1]
        assert abs(r) < 0.15, f"severed target still tracks parent {i}: r={r:.3f}"
    rec = e["realised"][0]
    assert rec["severed"] and rec["type"] == "hard"
    assert rec["sd_ratio"] == pytest.approx(1.0, abs=0.15)


def test_hard_constant_is_a_clamp():
    b = _gen(interventions=[{"targets": [2], "assignment": "constant"}])
    Z, e = _raw_block(b, 0)
    assert np.ptp(Z[:, 2]) < 1e-9
    assert e["realised"][0]["assigned_sd"] < 1e-12


def test_hard_overrides_interaction_terms_too():
    il = _gen(interaction_frac=1.0, n_vars=8)["interaction_links"]
    j = next(j for j in sorted(il) if il[j])
    b = _gen(interaction_frac=1.0, n_vars=8, interventions=[{"targets": [j]}])
    assert b["interaction_links"][j], "fixture: the target must carry a product term"
    Z, e = _raw_block(b, 0)
    assert e["realised"][0]["full_index"] == j
    # Exactly the assigned values: nothing of the old equation survives.
    z = _stream(BASE["seed"], "intervention", 0, 1, j).standard_normal(
        BASE["T"] + BLOCK_BURN_IN
    )[BLOCK_BURN_IN:]
    rec = e["realised"][0]
    np.testing.assert_allclose(Z[:, j], rec["obs_mean"] + rec["obs_sd"] * z, atol=1e-9)


def test_persistence_makes_the_assignment_autocorrelated():
    b = _gen(interventions=[{"targets": [1], "persistence": 0.9}])
    Z, _ = _raw_block(b, 0)
    r1 = np.corrcoef(Z[1:, 1], Z[:-1, 1])[0, 1]
    assert r1 == pytest.approx(0.9, abs=0.06)


def test_soft_types_keep_parents_and_record_strength():
    spec = [
        {"type": "shift", "targets": "auto", "strength": 1.0},
        {"type": "mechanism", "targets": "auto", "strength": 0.5},
        {"type": "noise", "targets": "auto", "strength": 2.0},
    ]
    b = _gen(interventions=spec)
    for e in b["interventional"]:
        rec = e["realised"][0]
        assert rec["severed"] is False
        assert rec["L_ref"] > 0 and rec["L_realized"] > 0
        assert rec["L_exact"] is True  # gaussian regime
    noise = b["interventional"][2]["realised"][0]
    assert noise["sd_ratio"] > 1.2
    mech = b["interventional"][1]["realised"][0]
    assert all(
        c["after"] == pytest.approx(c["before"] * 1.5)
        or c["after"] == pytest.approx(c["before"] / 1.5)
        for c in mech["coefficients"]
    )


def test_shift_L_is_the_gaussian_closed_form():
    b = _gen(interventions=[{"type": "shift", "targets": [3], "strength": 0.5}])
    rec = b["interventional"][0]["realised"][0]
    assert rec["L_ref"] == pytest.approx(rec["shift"] ** 2)


def test_off_target_leak_is_a_realised_target_not_a_declared_one():
    b = _gen(interventions=[{"targets": [1], "off_target": 1.0}])
    e = b["interventional"][0]
    assert e["targets_intended"] == ["X1"]
    assert len(e["targets"]) == 2 and "X1" in e["targets"]
    leak = [r for r in e["realised"] if r["off_target"]]
    assert len(leak) == 1 and leak[0]["type"] == "shift"


def test_block_record_per_target_types():
    """An off-target leak is a shift, not a randomised hard target."""
    b = _gen(
        interventions=[
            {"targets": [1], "off_target": 1.0},
            {"targets": [2], "assignment": "constant"},
        ]
    )
    e = b["interventional"][0]
    leak = next(r["var"] for r in e["realised"] if r["off_target"])
    assert e["intervention_type"] == {"X1": "hard", leak: "shift"}
    assert e["randomized"] == {"X1": True, leak: False}
    clamp = b["interventional"][1]
    assert clamp["intervention_type"] == {"X2": "hard"}
    assert clamp["randomized"] == {"X2": False}


def _a_lagged_cross_edge(bundle):
    for j in range(len(bundle["var_names"])):
        for (i, lagneg), _c, _f in bundle["links"][j]:
            if i != j and lagneg < 0:
                return i, j, -lagneg
    raise AssertionError("no lagged cross edge")


def test_edges_off_switches_a_mechanism_off_and_records_it():
    c, j, lag = _a_lagged_cross_edge(_gen())
    other = next(t for t in range(6) if t not in (c, j))
    b = _gen(
        interventions=[
            {"type": "shift", "targets": [other], "edges_off": [(c, j, lag)], "T": 2000}
        ]
    )
    Z, e = _raw_block(b, 0)
    rec = next(r for r in e["realised"] if r["full_index"] == j)
    assert rec["type"] == "mechanism" and rec["edges_off"]
    assert e["edges_off"][0]["before"] != 0.0
    assert set(e["targets"]) == {f"X{other}", f"X{j}"}
    assert e["targets_intended"] == [f"X{other}"]


def test_edges_off_into_a_target_is_refused():
    with pytest.raises(ValueError, match="edges_off into target"):
        canonical_interventions(
            [{"type": "shift", "targets": [2], "edges_off": [(1, 2, 1)]}],
            n_vars=6,
            T=400,
            max_lag=3,
        )


def test_onset_switches_at_the_first_row():
    b = _gen(
        interventions=[{"type": "shift", "targets": [2], "strength": 3.0, "onset": 50}]
    )
    Z, e = _raw_block(b, 0)
    assert e["onset"] == 50
    # The level moves after the switch: the first rows are still adjusting.
    assert abs(Z[:5, 2].mean() - e["realised"][0]["obs_mean"]) < abs(
        Z[100:, 2].mean() - e["realised"][0]["obs_mean"]
    )


# -------------------------------------------------------- impossible configs


def test_mechanism_on_a_parentless_target_raises():
    b = _gen(n_links=1)
    roots = [
        j for j in range(6) if not any(i != j for (i, _l), _c, _f in b["links"][j])
    ]
    assert roots
    with pytest.raises(DegenerateSCPError, match="no mean-effect"):
        _gen(n_links=1, interventions=[{"type": "mechanism", "targets": [roots[0]]}])


def test_auto_targets_beyond_the_eligible_pool_raise():
    # One cross link: exactly one variable has a cross parent.
    with pytest.raises(DegenerateSCPError, match="auto"):
        _gen(n_links=1, interventions=[{"targets": "auto", "n_targets": 2}])


def test_a_hidden_target_raises():
    b = generate_scp(8, 400, 1, confound_fraction=1.0)
    hidden = b["confounder_indices"][0]
    with pytest.raises(DegenerateSCPError, match="latent"):
        generate_scp(
            8, 400, 1, confound_fraction=1.0, interventions=[{"targets": [hidden]}]
        )


def test_an_edge_off_into_a_latent_raises():
    b = generate_scp(8, 400, 1, confound_fraction=1.0)
    h = b["confounder_indices"][0]
    c = next((i for (i, lg), _c, _f in b["links"][h] if i != h and lg < 0), None)
    if c is None:
        pytest.skip("latent has no lagged cross parent")
    lag = next(-lg for (i, lg), _c, _f in b["links"][h] if i == c and lg < 0)
    tgt = next(int(t) for t in b["observed_indices"] if t != c)
    with pytest.raises(DegenerateSCPError, match="latent"):
        generate_scp(
            8,
            400,
            1,
            confound_fraction=1.0,
            interventions=[
                {"type": "shift", "targets": [tgt], "edges_off": [(c, h, lag)]}
            ],
        )


def test_a_nonexistent_edge_off_raises():
    b = _gen()
    for c in range(6):
        for j in range(6):
            if c != j and not any(
                i == c and -lg == 1 for (i, lg), _c, _f in b["links"][j]
            ):
                with pytest.raises(DegenerateSCPError, match="not an edge"):
                    _gen(
                        interventions=[
                            {"type": "shift", "targets": [c], "edges_off": [(c, j, 1)]}
                        ]
                    )
                return


def test_confounded_blocks_have_observed_columns_only():
    b = generate_scp(
        8, 400, 1, confound_fraction=1.0, interventions=[{"targets": "auto"}]
    )
    e = b["interventional"][0]
    assert list(e["df"].columns) == list(b["var_names"])
    assert set(e["targets"]) <= set(b["var_names"])
    d = len(b["var_names"])
    assert b["ground_truth_total_effect"].shape[:2] == (d, d)


# --------------------------------------------------------------- validator


@pytest.mark.parametrize(
    "bad,exc",
    [
        ([], ValueError),
        ({"targets": "auto"}, TypeError),
        ("auto", TypeError),
        ([{"targets": "auto", "typo": 1}], ValueError),
        ([{"type": "domain"}], ValueError),
        ([{"targets": []}], ValueError),
        ([{"targets": [1, 1]}], ValueError),
        ([{"targets": [True]}], TypeError),
        ([{"targets": [99]}], ValueError),
        ([{"strength": True}], TypeError),
        ([{"strength": Decimal("1.5")}], TypeError),
        ([{"strength": float("nan")}], ValueError),
        ([{"strength": float("inf")}], ValueError),
        ([{"strength": 0.0}], ValueError),
        ([{"type": "shift", "strength": 1e4}], ValueError),
        ([{"targets": [1], "assignment": "constant", "strength": -1e4}], ValueError),
        ([{"type": "noise", "strength": 1.0}], ValueError),
        ([{"persistence": 1.0}], ValueError),
        ([{"assignment": "random"}], ValueError),
        ([{"type": "shift", "assignment": "random"}], ValueError),
        ([{"onset": 400}], ValueError),
        ([{"T": 3}], ValueError),
        ([{"off_target": -1e-9}], ValueError),
        ([{"strength": -1.0}], ValueError),  # randomised hard: a scale
        ([{"type": "mechanism", "strength": -0.5}], ValueError),
        ([{"type": "noise", "strength": -2.0}], ValueError),
        ([{"type": "shift", "strength": -1e-9}], ValueError),
        ([{"edges_off": [(1, 1, 0)]}], ValueError),
        ([{"edges_off": [(1, 2)]}], ValueError),
        ([{"targets": [2], "edges_off": [(1, 2, 1)]}], ValueError),
        ([{"n_targets": 0}], ValueError),
    ],
)
def test_validator_rejects(bad, exc):
    with pytest.raises(exc):
        canonical_interventions(bad, n_vars=6, T=400, max_lag=3)


def test_unused_settings_are_normalised_but_validated():
    a = canonical_interventions(
        [
            {
                "type": "shift",
                "assignment": "constant",
                "persistence": 0.5,
                "targets": [1],
                "n_targets": 3,
            }
        ],
        n_vars=6,
        T=400,
        max_lag=3,
    )[0]
    b = canonical_interventions(
        [{"type": "shift", "targets": [1]}], n_vars=6, T=400, max_lag=3
    )[0]
    assert a == b
    c = canonical_interventions(
        [{"assignment": "constant", "persistence": 0.5}], n_vars=6, T=400, max_lag=3
    )[0]
    assert c["persistence"] == 0.0


def test_target_order_does_not_change_the_canonical_spec():
    a = canonical_interventions([{"targets": [3, 1]}], n_vars=6, T=400, max_lag=3)
    b = canonical_interventions([{"targets": (1, 3)}], n_vars=6, T=400, max_lag=3)
    assert a == b


def test_meta_survives_a_json_round_trip():
    b = _gen(
        interventions=[{"targets": "auto", "off_target": 0.5}, {"type": "mechanism"}]
    )
    m = b["meta"]["interventions"]
    assert json.loads(json.dumps(m)) == m


def test_records_are_not_shared_between_bundle_and_meta():
    b = _gen(interventions=[{"targets": "auto"}])
    b["interventional"][0]["realised"][0]["type"] = "mutated"
    assert b["meta"]["interventions"]["blocks"][0]["realised"][0]["type"] == "hard"


# ------------------------------------------------------------- ancestry


def test_ancestors_close_chains_and_contain_the_graph():
    gt = np.zeros((3, 3, 3), dtype=np.int8)
    gt[0, 1, 1] = 1
    gt[1, 2, 1] = 1
    gt[2, 2, 1] = 1
    lagged, pairs = ancestor_graphs(gt)
    assert lagged[0, 2, 2] == 1 and lagged[0, 2, 1] == 0
    assert np.all(lagged >= gt)
    assert pairs[0, 2] == 1 and pairs[2, 0] == 0 and pairs.trace() == 0
    assert lagged[2, 2, 2] == 1  # through its own AR link


def test_ancestors_respect_the_lag_budget():
    gt = np.zeros((3, 3, 2), dtype=np.int8)
    gt[0, 1, 1] = 1
    gt[1, 2, 1] = 1
    lagged, pairs = ancestor_graphs(gt)
    assert not lagged[0, 2].any()  # total lag 2 > max_lag 1
    assert pairs[0, 2] == 1  # still an ancestor at some lag


def test_bundle_ancestors_contain_the_ground_truth():
    b = _gen(interventions=[{"targets": "auto"}])
    assert np.all(b["ground_truth_total_effect"] >= b["ground_truth"])


def test_standardisation_is_only_a_change_of_units():
    spec = [{"targets": "auto"}, {"type": "mechanism"}]
    raw = _gen(standardize=False, interventions=spec)
    std = _gen(interventions=spec)
    for b in range(2):
        Zr, _ = _raw_block(raw, b)
        Zs, _ = _raw_block(std, b)
        np.testing.assert_allclose(Zs, Zr, atol=1e-9)


def test_subsample_restandardises_the_blocks_with_the_frame():
    from causalts.synthetic_data.synthetic_datasets import subsample_scp

    b = _gen(interventions=[{"targets": "auto"}])
    s = subsample_scp(b, 200, restandardize=True)
    Zb = s["interventional"][0]["df"].to_numpy()
    raw = Zb * s["standardize_scale"] + s["standardize_center"]
    Zr, _ = _raw_block(b, 0)
    np.testing.assert_allclose(raw, Zr, atol=1e-9)


def test_the_canonical_spec_replays_to_the_same_bundle():
    spec = [
        {"targets": [1, 3], "persistence": 0.4},
        {"type": "shift", "targets": "auto", "n_targets": 2, "off_target": 0.5},
        {"type": "noise", "strength": 2.0, "assignment": "constant"},
    ]
    a = _gen(interventions=spec)
    replay = a["meta"]["interventions"]["spec"]
    canon = canonical_interventions(replay, n_vars=6, T=400, max_lag=a["max_lag"])
    assert canon == canonical_interventions(spec, n_vars=6, T=400, max_lag=a["max_lag"])
    b = _gen(interventions=replay)
    for ea, eb in zip(a["interventional"], b["interventional"]):
        pd.testing.assert_frame_equal(ea["df"], eb["df"])


DECOUPLED = dict(
    n_vars=7, noise_regime="heteroscedastic_decoupled", scale_frac=0.2, seed=2
)


def _scale_edge(b):
    j = next(k for k, v in b["scale_links"].items() if v)
    (c, lagneg), _coef, _f = b["scale_links"][j][0]
    return c, j, -lagneg


def test_a_variance_only_edge_off_is_refused_by_name():
    b = generate_scp(T=400, **DECOUPLED)
    c, j, lag = _scale_edge(b)
    other = next(t for t in range(7) if t not in (c, j))
    with pytest.raises(DegenerateSCPError, match="variance-only edge"):
        generate_scp(
            T=400,
            **DECOUPLED,
            interventions=[
                {"type": "shift", "targets": [other], "edges_off": [(c, j, lag)]}
            ],
        )


def test_L_uses_the_per_row_scale_of_a_variance_parented_target():
    b = generate_scp(T=400, **DECOUPLED)
    _c, j, _lag = _scale_edge(b)
    r = generate_scp(
        T=400,
        **DECOUPLED,
        interventions=[{"type": "shift", "targets": [j], "strength": 1.0}],
    )
    rec = r["interventional"][0]["realised"][0]
    X = r["df"].to_numpy() * r["standardize_scale"] + r["standardize_center"]
    L = r["max_lag"]
    ls = np.full(len(X) - L, r["scale_log_offset"][j])
    for (i, lagneg), coeff, _f in r["scale_links"][j]:
        ls = ls + coeff * np.tanh(X[L + lagneg : len(X) + lagneg, i])
    want = float(np.mean(rec["shift"] ** 2 / np.exp(2 * ls)))
    assert rec["L_exact"] is True
    assert rec["L_ref"] == pytest.approx(want, rel=1e-9)


def _mc_L_shift(r, j, regime):
    """2 E[KL] for a shift on j, computed independently from the bundle."""
    X = r["df"].to_numpy() * r["standardize_scale"] + r["standardize_center"]
    L, sh = r["max_lag"], r["interventional"][0]["realised"][0]["shift"]
    det = np.zeros(len(X) - L)
    for (i, lagneg), c, f in r["links"][j]:
        fn = f if callable(f) else r["func_map"][str(f)]
        det += c * np.vectorize(fn)(X[L + lagneg : len(X) + lagneg, i])
    if regime == "heteroscedastic":
        s0 = 0.3 + 0.7 * np.minimum(np.abs(det), 5.0)
        s1 = 0.3 + 0.7 * np.minimum(np.abs(det + sh), 5.0)
    else:
        prev = X[L - 1 : len(X) - 1, j]
        s0 = s1 = np.sqrt(0.3 + 0.5 * np.minimum(prev**2, 25.0))
    return float(np.mean(2 * np.log(s0 / s1) + (s1**2 + sh**2) / s0**2 - 1))


@pytest.mark.parametrize("regime", ["heteroscedastic", "history_dependent"])
def test_L_is_exact_under_state_dependent_noise(regime):
    r = _gen(
        noise_regime=regime,
        interventions=[{"type": "shift", "targets": [3], "strength": 0.5}],
    )
    rec = r["interventional"][0]["realised"][0]
    assert rec["L_exact"] is True
    assert rec["L_ref"] == pytest.approx(_mc_L_shift(r, 3, regime), rel=1e-9)


def test_L_is_flagged_as_a_surrogate_for_non_gaussian_shapes():
    r = _gen(
        noise_regime="student_t", interventions=[{"type": "shift", "targets": [3]}]
    )
    assert r["interventional"][0]["realised"][0]["L_exact"] is False


def test_edges_off_also_silences_interaction_terms_on_that_parent():
    b = generate_scp(
        8,
        200,
        3,
        interaction_frac=1.0,
        interventions=[{"type": "shift", "targets": [0], "edges_off": [(6, 1, 2)]}],
    )
    off = b["interventional"][0]["edges_off"][0]
    assert off["interaction_terms_off"], "the interaction on X6[t-2] must go too"
    j = next(r for r in b["interventional"][0]["realised"] if r["var"] == "X1")
    assert j["type"] == "mechanism"


def test_auto_targets_include_variance_only_parented_variables():
    kw = dict(
        n_vars=3,
        T=100,
        seed=0,
        n_links=0,
        min_mechanism_gain=0,
        noise_regime="heteroscedastic_decoupled",
        scale_frac=0.5,
    )
    b = generate_scp(**kw, interventions=[{"targets": "auto"}])
    assert b["interventional"][0]["targets"]
    with pytest.raises(DegenerateSCPError, match="auto"):
        generate_scp(**kw, interventions=[{"type": "mechanism"}])


def test_turning_the_leak_on_does_not_change_the_intended_intervention():
    # strength 0.25: at 0.5 this seed's X3 equations cross radius 1 (rejected).
    a = _gen(interventions=[{"type": "mechanism", "targets": [3], "strength": 0.25}])
    b = _gen(
        interventions=[
            {"type": "mechanism", "targets": [3], "strength": 0.25, "off_target": 1.0}
        ]
    )
    ca = a["interventional"][0]["realised"][0]["coefficients"]
    cb = next(r for r in b["interventional"][0]["realised"] if r["var"] == "X3")
    assert ca == cb["coefficients"]


@pytest.mark.parametrize(
    "blk",
    [
        {"type": "mechanism", "strength": 5e-324},
        {"strength": 1e-7},
        {"type": "noise", "strength": 1.0 + 1e-9},
        {"off_target": 1e-9},
    ],
)
def test_numerically_null_interventions_are_refused(blk):
    with pytest.raises(ValueError):
        canonical_interventions([blk], n_vars=6, T=400, max_lag=3)


def test_too_few_stable_rows_for_the_first_simulated_row_is_refused():
    # max_lag=0 still starts the recursion at row 1, so T=1 has nothing to
    # measure; an empty L used to read as 0.0 ("no change").
    with pytest.raises(ValueError, match="stable rows"):
        canonical_interventions([{"T": 1}], n_vars=3, T=50, max_lag=0)
    canonical_interventions([{"T": 2}], n_vars=3, T=50, max_lag=0)


def test_two_edges_off_on_one_interaction_record_the_original_coefficient():
    b = generate_scp(
        8,
        200,
        3,
        interaction_frac=1.0,
        interventions=[
            {"type": "shift", "targets": [0], "edges_off": [(6, 1, 2), (4, 1, 2)]}
        ],
    )
    originals = [
        e["interaction_terms_off"][0]["before"]
        for e in b["interventional"][0]["edges_off"]
    ]
    assert originals[0] == originals[1] != 0.0


def test_the_noise_no_op_band_is_symmetric():
    for s in (1.0 - 1e-6, 1.0 + 1e-6):
        canonical_interventions(
            [{"type": "noise", "strength": s}], n_vars=6, T=400, max_lag=3
        )
    for s in (1.0 - 5e-7, 1.0 + 5e-7):
        with pytest.raises(ValueError):
            canonical_interventions(
                [{"type": "noise", "strength": s}], n_vars=6, T=400, max_lag=3
            )


def test_an_observational_sample_too_short_for_L_is_refused_up_front():
    with pytest.raises(ValueError, match="observational T"):
        canonical_interventions([{"T": 4}], n_vars=3, T=3, max_lag=3)


# ------------------------------------------------------------ per-block truth


@pytest.mark.parametrize("strength", [1.0, 5.0, 1e-3])
def test_mechanism_never_switches_a_parent_off_or_flips_it(strength):
    """At strength 1 the old ``1 + strength * s`` zeroed every s=-1 coefficient."""
    n_coeffs = 0
    for seed in range(20):
        try:
            b = generate_scp(
                n_vars=6,
                T=200,
                seed=seed,
                interventions=[{"type": "mechanism", "strength": strength}],
            )
        except UnstableSCPError:
            continue  # a large factor can diverge; that seed is rejected
        e = b["interventional"][0]
        for c in e["realised"][0]["coefficients"]:
            n_coeffs += 1
            assert c["after"] != 0.0 and np.sign(c["after"]) == np.sign(c["before"])
            r = c["after"] / c["before"]
            assert r == pytest.approx(1 + strength) or r == pytest.approx(
                1 / (1 + strength)
            )
        assert e["removed_edges"] == []
        np.testing.assert_array_equal(e["ground_truth_block"], b["ground_truth"] != 0)
    assert n_coeffs >= 20, "fixture must perturb coefficients"


def test_block_truth_drops_exactly_a_hard_targets_incoming_edges():
    b = _gen(interventions=[{"targets": [3]}, {"type": "shift", "targets": [3]}])
    gt = b["ground_truth"] != 0
    assert gt[:, 3, :].any(), "fixture: X3 needs parents"
    hard, shift = b["interventional"]
    want = gt.copy()
    want[:, 3, :] = False
    np.testing.assert_array_equal(hard["ground_truth_block"], want)
    assert sorted(map(tuple, hard["removed_edges"])) == sorted(
        (f"X{i}", "X3", int(k)) for i, k in zip(*np.nonzero(gt[:, 3, :]))
    )
    np.testing.assert_array_equal(shift["ground_truth_block"], gt)
    assert shift["removed_edges"] == []


def test_block_truth_drops_an_edges_off_cell():
    links = _gen()["links"]
    c, j, lag = next(
        (int(i), int(j), -int(k_neg))
        for j in sorted(links)
        for (i, k_neg), _co, _f in links[j]
        if i != j
    )
    other = next(v for v in range(BASE["n_vars"]) if v not in (c, j))
    b = _gen(
        interventions=[
            {"type": "shift", "targets": [other], "edges_off": [(c, j, lag)]}
        ]
    )
    e = b["interventional"][0]
    assert e["ground_truth_block"][c, j, lag] == 0
    assert [f"X{c}", f"X{j}", lag] in e["removed_edges"]


@pytest.mark.parametrize(
    "kw",
    [
        {"interaction_frac": 1.0, "mechanism": "spline"},
        {"interaction_shared_frac": 1.0, "n_vars": 8},
        {"mechanism": "interaction", "n_vars": 8},
        {"noise_regime": "heteroscedastic_decoupled", "scale_frac": 0.2},
        {"contemp_fraction": 0.3},
    ],
)
def test_unperturbed_block_truth_is_the_ground_truth(kw):
    """The simulated equations and ``ground_truth`` must name the same edges."""
    for seed in range(20):
        try:
            b = _gen(
                **{**kw, "seed": seed},
                interventions=[{"type": "noise", "strength": 2.0}],
            )
            break
        except DegenerateSCPError:
            continue  # this graph has nothing for the add-on to act on
    np.testing.assert_array_equal(
        b["interventional"][0]["ground_truth_block"], b["ground_truth"] != 0
    )


def test_block_truth_is_in_the_observed_space_on_a_confounded_bundle():
    b = generate_scp(
        n_vars=10,
        T=300,
        seed=1,
        confound_fraction=0.2,
        interventions=[{"type": "shift"}],
    )
    d = len(b["var_names"])
    assert d < 10
    assert b["interventional"][0]["ground_truth_block"].shape[:2] == (d, d)
    assert "ground_truth_ancestral" in b and "ground_truth_total_effect" in b


def test_a_nonstationary_block_is_rejected_not_returned():
    """A radius just past 1 can stay finite at small T; it must still be rejected."""
    with pytest.raises(UnstableSCPError, match="not stationary"):
        # radius 1.0108, yet finite at T=400: the case the cap alone missed
        generate_scp(n_vars=6, T=400, seed=145, interventions=[{"type": "mechanism"}])


def test_every_returned_block_is_stationary(monkeypatch):
    """Every radius computed during a run that RETURNED a bundle is below 1."""
    import causalts.synthetic_data.synthetic_datasets as sd

    real = sd._spectral_radius_contemp
    run = []

    def spy(links, n):
        r = real(links, n)
        # Block checks pass links with no functions; the observational
        # structure search (which rescales past 0.85) passes real ones.
        if all(f is None for v in links.values() for _it, _c, f in v):
            run.append(r)
        return r

    monkeypatch.setattr(sd, "_spectral_radius_contemp", spy)
    accepted = []
    for seed in range(20):
        run.clear()
        try:
            _gen(seed=seed, interventions=[{"type": "mechanism"}, {"targets": "auto"}])
        except UnstableSCPError:
            continue
        assert len(run) == 2, "one radius check per block"
        accepted.extend(run)
    assert accepted and max(accepted) < 1.0


def test_record_carries_the_block_spectral_radius():
    b = _gen(
        interventions=[{"type": "mechanism", "strength": 0.25}, {"targets": "auto"}]
    )
    for e in b["interventional"]:
        assert 0.0 < e["spectral_radius"] < 1.0
    blocks = b["meta"]["interventions"]["blocks"]
    assert [r["spectral_radius"] for r in blocks] == [
        e["spectral_radius"] for e in b["interventional"]
    ]


def test_a_persistent_hard_target_keeps_its_lag1_self_link():
    """The assignment is AR(1) in x_j, so x_j(t-1) -> x_j(t) is a true edge."""
    iid, ar = (
        _gen(interventions=[{"targets": [1], "persistence": p}])["interventional"][0]
        for p in (0.0, 0.9)
    )
    assert iid["ground_truth_block"][:, 1, :].sum() == 0
    col = ar["ground_truth_block"][:, 1, :]
    assert col[1, 1] == 1 and col.sum() == 1, "only the lag-1 self-link survives"
    assert ["X1", "X1", 1] not in ar["removed_edges"]


def test_shift_and_clamp_can_go_below_the_mean():
    b = _gen(
        interventions=[
            {"type": "shift", "targets": [2], "strength": -1.0},
            {"targets": [2], "assignment": "constant", "strength": -1.0},
            {"type": "shift", "targets": [2], "off_target": -2.0},
        ]
    )
    down, clamp, leak = b["interventional"]
    assert down["realised"][0]["shift"] < 0 and down["realised"][0]["mean_shift_sd"] < 0
    rec = clamp["realised"][0]
    assert rec["assigned_mean"] == pytest.approx(rec["obs_mean"] - rec["obs_sd"])
    off = next(r for r in leak["realised"] if r["off_target"])
    assert off["shift"] < 0


def test_a_negative_strength_mirrors_the_positive_one():
    """Same draws, opposite direction: only the sign of the change differs."""
    up, dn = (
        _gen(interventions=[{"type": "shift", "targets": [2], "strength": s}])[
            "interventional"
        ][0]["realised"][0]
        for s in (1.5, -1.5)
    )
    assert dn["shift"] == pytest.approx(-up["shift"])


def test_subsample_marks_blocks_as_calibrated_on_the_full_sample():
    from causalts.synthetic_data.synthetic_datasets import subsample_scp

    b = _gen(interventions=[{"type": "shift"}])
    s = subsample_scp(b, 200, restandardize=True)
    assert s["meta"]["interventions_calibrated_on_T"] == BASE["T"]
    assert subsample_scp(s, 100)["meta"]["interventions_calibrated_on_T"] == BASE["T"]
    assert "interventions_calibrated_on_T" not in subsample_scp(_gen(), 200)["meta"]


def test_recorded_radius_includes_a_persistent_assignments_own_root():
    ar = _gen(interventions=[{"targets": [1], "persistence": 0.97}])["interventional"]
    assert ar[0]["spectral_radius"] >= 0.97 - 1e-9
    iid = _gen(interventions=[{"targets": [1]}])["interventional"][0]
    assert iid["spectral_radius"] < 0.97


@pytest.mark.parametrize("level", [0, 1e-9, -1e-9])
def test_a_constant_clamp_has_no_lower_floor(level):
    blk = {"targets": [2], "assignment": "constant", "strength": level}
    rec = _gen(interventions=[blk])["interventional"][0]["realised"][0]
    assert rec["severed"] and rec["assigned_sd"] < 1e-12
    assert rec["assigned_mean"] == pytest.approx(rec["obs_mean"])


def test_the_largest_valid_level_is_not_rejected_as_diverged():
    """The ceiling keeps a validated level below the divergence cap."""
    for blk in (
        {"type": "shift", "strength": 1e3},
        {"assignment": "constant", "strength": -1e3},
        {"strength": 1e3},
    ):
        _gen(interventions=[{"targets": [2], **blk}])


def test_persistence_is_refused_when_the_truth_has_no_lag1_cell():
    with pytest.raises(ValueError, match="max_lag=0"):
        canonical_interventions([{"persistence": 0.5}], n_vars=4, T=200, max_lag=0)
    # constant clamps and other types normalise persistence to 0 first
    canonical_interventions(
        [{"assignment": "constant", "persistence": 0.5}], n_vars=4, T=200, max_lag=0
    )
    canonical_interventions([{"persistence": 0.5}], n_vars=4, T=200, max_lag=1)


def test_a_clamped_targets_out_edges_are_listed_as_uninformative():
    gt = _gen()["ground_truth"] != 0
    j = next(v for v in range(BASE["n_vars"]) if gt[v, :, :].any(axis=1).sum() > 1)
    out = sorted(
        (f"X{j}", f"X{c}", int(k)) for c, k in zip(*np.nonzero(gt[j, :, :])) if c != j
    )
    clamp, rand = _gen(
        interventions=[
            {"targets": [j], "assignment": "constant"},
            {"targets": [j]},
        ]
    )["interventional"]
    assert sorted(map(tuple, clamp["uninformative_edges"])) == out
    # still in the block's equations, so still in its direct truth
    for _a, b, k in out:
        assert clamp["ground_truth_block"][j, int(b[1:]), k] == 1
    assert rand["uninformative_edges"] == []


def test_apply_confounding_refuses_a_bundle_with_blocks():
    from causalts.synthetic_data.confounding import apply_confounding

    b = _gen(interventions=[{"type": "shift"}])
    with pytest.raises(ValueError, match="interventional"):
        apply_confounding(b, confound_fraction=0.3)
