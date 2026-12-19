# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The optional interaction add-on of ``generate_scp``."""

import json
import pickle
from decimal import Decimal

import numpy as np
import pytest

import causalts.synthetic_data.synthetic_datasets as sd
from causalts.synthetic_data.synthetic_datasets import (
    INTERACTION_FORMS,
    canonical_interaction_addon,
    generate_scp,
)

DENSE = dict(n_vars=10, T=300, density="dense")


def _terms(bundle):
    spec = bundle["meta"]["interaction_addon"]
    return {
        (
            t["target"],
            tuple(t["a"]),
            tuple(t["b"]),
            t["coeff"],
            t["form"],
            t["shared_id"],
            json.dumps(
                _plain(t.get("params") or spec["drivers"][t["shared_id"]]["params"]),
                sort_keys=True,
            ),
        )
        for t in spec["terms"]
    }


def _plain(obj):
    """numpy -> Python, keys left as they are (so an int key stays detectable)."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def test_off_by_default_adds_no_meta():
    b = generate_scp(6, 200, 0)
    assert "interaction_addon" not in b["meta"]
    assert b["interaction_links"] is None
    assert b["meta"]["n_interaction_terms"] == 0


@pytest.mark.parametrize("mechanism", ["linear", "spline"])
def test_paired_with_base_graph(mechanism):
    base = generate_scp(seed=1, mechanism=mechanism, **DENSE)
    on = generate_scp(
        seed=1,
        mechanism=mechanism,
        interaction_frac=1.0,
        interaction_shared_frac=1.0,
        **DENSE,
    )
    assert np.array_equal(base["ground_truth"], on["ground_truth"])
    assert repr(base["links"]) == repr(on["links"])
    spec = on["meta"]["interaction_addon"]
    assert spec["n_shared_drivers"] == spec["n_eligible_shared_pairs"] > 0
    assert spec["n_independent_terms"] == spec["n_eligible_targets"]
    n = spec["n_independent_terms"] + spec["n_shared_terms"]
    assert on["meta"]["n_interaction_terms"] == n


def test_fractions_are_nested():
    lo, hi, full = (
        generate_scp(seed=2, interaction_frac=f, interaction_shared_frac=f, **DENSE)
        for f in (0.3, 0.7, 1.0)
    )
    assert _terms(lo) <= _terms(hi) <= _terms(full)


def test_shared_driver_is_one_function():
    b = generate_scp(seed=3, interaction_shared_frac=1.0, **DENSE)
    spec = b["meta"]["interaction_addon"]
    groups = {}
    for j, recs in b["interaction_links"].items():
        for (ita, itb), _c, g in recs:
            groups.setdefault(id(g), set()).add(j)
    # one distinct function per driver, each feeding all of that driver's children
    assert len(groups) == spec["n_shared_drivers"] > 0
    assert sorted(sorted(c) for c in groups.values()) == sorted(
        sorted(d["children"]) for d in spec["drivers"].values()
    )


def test_zero_coefficient_terms_reproduce_plain_simulator():
    b = generate_scp(8, 300, 1, mechanism="spline", standardize=False)
    g = sd._make_interaction_form("gate", np.random.default_rng(0))
    terms = {j: [(((0, -1), (1, -2)), 0.0, g)] for j in range(2, 8)}
    args = (b["links"], 8, 3, 300, "student_t")
    plain = sd.simulate_scp_with_noise(
        *args, sd._stream(1, "simulation", 0), b["func_map"]
    )
    with_terms = sd.simulate_scp_with_scale_edges(
        b["links"],
        {},
        8,
        3,
        300,
        "student_t",
        sd._stream(1, "simulation", 0),
        b["func_map"],
        interaction_links=terms,
    )
    assert np.array_equal(plain, with_terms)


@pytest.mark.parametrize("form", INTERACTION_FORMS)
def test_forms_centred_unit_bounded_and_scalar_exact(form):
    g = sd._make_interaction_form(form, np.random.default_rng(4))
    u, v = np.random.default_rng(5).standard_normal((2, 400_000))
    r = g(u, v)
    assert abs(r.mean()) < 0.01 and abs(r.std() - 1) < 0.015
    assert g.params["sup"] < 30
    probe = np.random.default_rng(6).uniform(-6, 6, (2, 2000))
    # Equal up to round-off: BLAS/libm differ across platforms (Windows).
    np.testing.assert_allclose(
        g(probe[0], probe[1]),
        np.array([g(float(a), float(b)) for a, b in probe.T]),
        rtol=0,
        atol=1e-12,
    )


def test_meta_round_trips_through_strict_json():
    # Equality after a round trip: an int-keyed dict would come back string-keyed,
    # so a fresh bundle and its cached copy would answer lookups differently.
    b = generate_scp(seed=0, interaction_frac=1.0, interaction_shared_frac=1.0, **DENSE)
    spec = _plain(b["meta"]["interaction_addon"])
    assert json.loads(json.dumps(spec, allow_nan=False)) == spec


def test_short_series_stats_are_json_sentinels():
    spec = {"terms": [{"target": 2, "a": [0, -1], "b": [1, -1], "coeff": 0.3}]}
    g = sd._make_interaction_form("prod", np.random.default_rng(0))
    sd._addon_realised_stats(np.zeros((3, 4)), spec, [g], max_lag=3)
    assert spec["terms"][0]["sd_realised"] is None
    assert spec["interaction_sd_share"] == []
    json.dumps(spec, allow_nan=False)


def test_canonical_strength_is_the_simulated_strength():
    # The cache key names float(strength); the data must use that same float.
    for mech, kw in (("linear", dict(interaction_frac=1.0)), ("interaction", {})):
        a, b = (
            generate_scp(
                8, 300, 0, mechanism=mech, density="dense", interaction_strength=s, **kw
            )
            for s in (np.float16(0.1), float(np.float16(0.1)))
        )
        assert np.array_equal(a["df"].values, b["df"].values)


def test_unused_strength_is_not_validated():
    # Strength only matters with the add-on or mechanism="interaction".
    for s in (True, Decimal("2"), 0.0, float("nan")):
        generate_scp(6, 200, 0, interaction_strength=s)
    assert (
        canonical_interaction_addon(
            interaction_strength=Decimal("2"), mechanism="linear"
        )["interaction_strength"]
        == 1.0
    )


def test_topology_errors_still_come_first():
    with pytest.raises(ValueError, match="scale_free"):
        generate_scp(
            2,
            200,
            0,
            topology="scale_free",
            mechanism="interaction",
            interaction_strength=0.0,
        )


@pytest.mark.parametrize("form", INTERACTION_FORMS)
def test_forms_pickle_and_replay(form):
    g = sd._make_interaction_form(form, np.random.default_rng(1))
    g2 = pickle.loads(pickle.dumps(g))
    u = np.random.default_rng(2).uniform(-5, 5, (2, 500))
    assert np.array_equal(g(u[0], u[1]), g2(u[0], u[1]))


def test_table_factor_edges():
    g = sd._make_interaction_form("spl_prod", np.random.default_rng(3))
    tf = g.pairs[0][0]
    with np.errstate(all="raise"):
        out = tf(np.array([np.finfo(float).max, -np.finfo(float).max, np.inf, -np.inf]))
    assert out.tolist() == [tf.values[-1], tf.values[0], tf.values[-1], tf.values[0]]
    assert np.isnan(tf(np.array([np.nan]))[0]) and np.isnan(tf(float("nan")))
    for x in (2, np.int64(2), np.float32(2.0), np.array(2.0)):
        assert type(tf(x)) is float and tf(x) == tf(2.0)
    big = np.array([4_000_000_000], dtype=np.int64)
    t = sd._make_interaction_form("tanh_prod", np.random.default_rng(0))
    assert t(big, big)[0] == t(4e9, 4e9)


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        (dict(interaction_frac=-0.1), ValueError),
        (dict(interaction_frac=float("nan")), ValueError),
        (dict(interaction_shared_frac=1.5), ValueError),
        (dict(interaction_frac=True), TypeError),
        (dict(interaction_frac=Decimal("0.5")), TypeError),
        (dict(interaction_forms=()), ValueError),
        (dict(interaction_forms=("gate", "gate")), ValueError),
        (dict(interaction_forms=("bogus",)), ValueError),
        (dict(interaction_forms={"gate": 1}), TypeError),
        (dict(interaction_frac=0.5, interaction_strength=0.0), ValueError),
        (dict(interaction_frac=0.5, interaction_strength=float("inf")), ValueError),
        (dict(interaction_frac=0.5, mechanism="interaction"), ValueError),
        (dict(mechanism="interaction", interaction_strength=float("nan")), ValueError),
    ],
)
def test_invalid_settings_rejected(kwargs, exc):
    with pytest.raises(exc):
        generate_scp(6, 200, 0, **kwargs)
    mechanism = kwargs.pop("mechanism", "linear")
    with pytest.raises(exc):
        canonical_interaction_addon(**kwargs, mechanism=mechanism)


def test_form_pool_order_does_not_matter():
    kw = dict(seed=1, interaction_frac=1.0, **DENSE)
    a = generate_scp(interaction_forms={"spl_prod", "gate"}, **kw)
    b = generate_scp(interaction_forms=["gate", "spl_prod"], **kw)
    assert np.array_equal(a["df"].values, b["df"].values)


def test_subsample_recomputes_realised_stats_on_the_prefix():
    b = generate_scp(seed=0, interaction_frac=1.0, interaction_shared_frac=1.0, **DENSE)
    raw = b["df"].to_numpy() * b["standardize_scale"] + b["standardize_center"]
    for T in (3, 20, 150):
        sub = sd.subsample_scp(b, T)
        want = json.loads(json.dumps(_plain(b["meta"]["interaction_addon"])))
        sd._addon_realised_stats(raw[:T], want, b["interaction_addon_funcs"], 3)
        got = sub["meta"]["interaction_addon"]
        assert got["realised_stats_T"] == T
        assert (
            [t["sd_realised"] for t in got["terms"]]
            == pytest.approx([t["sd_realised"] for t in want["terms"]], nan_ok=True)
            if T > 4
            else all(t["sd_realised"] is None for t in got["terms"])
        )
    # the source bundle is untouched
    assert b["meta"]["interaction_addon"]["realised_stats_T"] == 300


def test_subsample_of_confounded_bundle_clears_stats():
    b = generate_scp(
        seed=0,
        interaction_frac=1.0,
        interaction_shared_frac=1.0,
        confound_fraction=0.4,
        **DENSE,
    )
    got = sd.subsample_scp(b, 100)["meta"]["interaction_addon"]
    assert got["realised_stats_T"] is None
    assert all(t["sd_realised"] is None for t in got["terms"])


def test_underflowing_strength_rejected():
    tiny = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="interaction_strength"):
        generate_scp(seed=0, interaction_frac=1.0, interaction_strength=tiny, **DENSE)
    with pytest.raises(ValueError, match="interaction_strength"):
        canonical_interaction_addon(
            interaction_frac=1.0, interaction_strength=tiny, mechanism="linear"
        )
    with pytest.raises(ValueError, match="interaction_strength"):
        generate_scp(
            seed=0, mechanism="interaction", interaction_strength=tiny, **DENSE
        )


@pytest.mark.parametrize(
    "grid, values",
    [
        ([2.0, 1.0, 0.0], [0.0, 1.0, 2.0]),
        ([1.0, 1.0, 1.0], [0.0, 1.0, 2.0]),
        ([0.0], [1.0]),
        ([[0.0, 1.0]], [[0.0, 1.0]]),
        ([0.0, 1.0, np.nan], [0.0, 1.0, 2.0]),
        ([0.0, 1.0, 2.0], [0.0, np.inf, 2.0]),
        ([0.0, 1.0, 3.0], [0.0, 1.0, 2.0]),
        ([0.0, 1.0, 2.0], [0.0, 1.0]),
        ([0.0, 1e-12, 0.5e-12, 1.5e-12], [0.0, 1.0, 2.0, 3.0]),
        ([0.0, 1e-12, 2.0001e-12], [0.0, 1.0, 2.0]),
    ],
)
def test_table_factor_rejects_malformed_grids(grid, values):
    with pytest.raises(ValueError):
        sd._TableFactor(grid, values)


def test_table_factor_state_without_params():
    t = sd._TableFactor(np.linspace(0.0, 1.0, 5), np.arange(5.0))
    t2 = sd._TableFactor.__new__(sd._TableFactor)
    t2.__setstate__({"grid": t.grid, "values": t.values})
    assert t2(0.3) == t(0.3)


def test_tanh_prod_huge_arrays_do_not_overflow():
    t = sd._make_interaction_form("tanh_prod", np.random.default_rng(0))
    big = np.array([np.finfo(float).max])
    with np.errstate(all="raise"):
        assert np.isfinite(t(big, big)).all()


def test_full_length_prefix_stats_match_generation():
    b = generate_scp(seed=4, interaction_frac=1.0, interaction_shared_frac=1.0, **DENSE)
    full = sd.subsample_scp(b, len(b["df"]))["meta"]["interaction_addon"]
    gen = b["meta"]["interaction_addon"]
    assert [t["sd_realised"] for t in full["terms"]] == pytest.approx(
        [t["sd_realised"] for t in gen["terms"]], rel=1e-10
    )
    assert [r["share"] for r in full["interaction_sd_share"]] == pytest.approx(
        [r["share"] for r in gen["interaction_sd_share"]], rel=1e-10
    )


def test_nested_and_restandardized_prefix_stats():
    b = generate_scp(seed=5, interaction_frac=1.0, interaction_shared_frac=1.0, **DENSE)
    direct = sd.subsample_scp(b, 80)["meta"]["interaction_addon"]
    nested = sd.subsample_scp(
        sd.subsample_scp(b, 200, restandardize=True), 80, restandardize=True
    )["meta"]["interaction_addon"]
    assert nested["realised_stats_T"] == 80
    assert [t["sd_realised"] for t in nested["terms"]] == pytest.approx(
        [t["sd_realised"] for t in direct["terms"]], rel=1e-9
    )
    raw = generate_scp(
        seed=5,
        interaction_frac=1.0,
        interaction_shared_frac=1.0,
        standardize=False,
        **DENSE,
    )
    raw_sub = sd.subsample_scp(raw, 80)["meta"]["interaction_addon"]
    assert [t["sd_realised"] for t in raw_sub["terms"]] == pytest.approx(
        [t["sd_realised"] for t in direct["terms"]], rel=1e-9
    )


def test_term_functions_are_shared_not_copied():
    import copy

    b = generate_scp(
        seed=0,
        interaction_frac=1.0,
        interaction_shared_frac=1.0,
        interaction_forms="spl_lowrank",
        confound_fraction=0.4,
        **DENSE,
    )
    forms = {id(g) for recs in b["interaction_links"].values() for *_x, g in recs}
    full = {id(g) for recs in b["interaction_links_full"].values() for *_x, g in recs}
    assert forms == full
    assert {id(g) for g in b["interaction_addon_funcs"]} <= forms
    g = b["interaction_addon_funcs"][0]
    assert copy.deepcopy(g) is g and copy.copy(g) is g


@pytest.mark.parametrize(
    "strength", [float("nan"), float("inf"), 0.0, -1.0, 5e-324, 10**400]
)
def test_interaction_mechanism_validates_strength(strength):
    with pytest.raises(ValueError):
        canonical_interaction_addon(
            interaction_strength=strength, mechanism="interaction"
        )
    # unused (add-on off, additive mechanism): ignored, as generate_scp ignores it
    assert (
        canonical_interaction_addon(interaction_strength=strength, mechanism="linear")[
            "interaction_strength"
        ]
        == 1.0
    )


def test_mechanism_is_required():
    with pytest.raises(TypeError):
        canonical_interaction_addon(interaction_frac=0.5)


def test_legacy_interaction_strengths_still_accepted():
    for strength in (1e-7, 1e-6, 0.1, 10.0, 1e7):
        canonical_interaction_addon(
            interaction_strength=strength, mechanism="interaction"
        )
    b = generate_scp(
        seed=0, mechanism="interaction", interaction_strength=1e-7, **DENSE
    )
    assert b["meta"]["n_interaction_terms"] > 0


def test_shared_objects_are_frozen():
    import copy

    g = sd._make_interaction_form("spl_lowrank", np.random.default_rng(0))
    tab = g.pairs[0][0]
    for obj, attr in ((g, "scale"), (tab, "values"), (tab, "_v")):
        with pytest.raises(AttributeError):
            setattr(obj, attr, 1.0)
    for arr in (tab.grid, tab.values, tab.slopes):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 0.0
    assert copy.deepcopy(g) is g
    assert isinstance(g.pairs, tuple) and isinstance(tab._g, tuple)
    g2 = pickle.loads(pickle.dumps(g))
    t2 = g2.pairs[0][0]
    assert not t2.values.flags.writeable and not t2.grid.flags.writeable
    with pytest.raises(AttributeError):
        t2.values = None
    gate = sd._make_interaction_form("gate", np.random.default_rng(0))
    with pytest.raises(AttributeError):
        gate.pairs[0][1].a = 2.0


def test_meta_params_are_not_aliased_to_live_forms():
    b = generate_scp(seed=1, interaction_frac=1.0, interaction_shared_frac=1.0, **DENSE)
    spec = b["meta"]["interaction_addon"]
    live = {id(g.params) for g in b["interaction_addon_funcs"]}
    stored = {id(t["params"]) for t in spec["terms"] if "params" in t}
    stored |= {id(d["params"]) for d in spec["drivers"].values()}
    assert not live & stored


def test_extreme_grid_rejected():
    with pytest.raises(ValueError):
        sd._TableFactor([-1e308, 1e308], [0.0, 1.0])


@pytest.mark.parametrize("strength", [1e-7, 1e-20, 1e-300, 1e7])
def test_addon_strength_outside_effect_range_rejected(strength):
    with pytest.raises(ValueError, match="1e-06, 1e"):
        canonical_interaction_addon(
            interaction_frac=0.5, interaction_strength=strength, mechanism="linear"
        )


def test_addon_strength_endpoints_change_the_data():
    base = generate_scp(seed=0, **DENSE)
    for strength in (1e-6, 1e6):
        try:
            b = generate_scp(
                seed=0, interaction_frac=1.0, interaction_strength=strength, **DENSE
            )
        except sd.RejectedSCPError:
            continue  # 1e6 may be rejected as unstable: a rejection, not a label
        assert not np.array_equal(b["df"].values, base["df"].values)


def test_huge_integer_is_a_value_error():
    with pytest.raises(ValueError):
        canonical_interaction_addon(interaction_frac=10**400, mechanism="linear")
    with pytest.raises(ValueError):
        generate_scp(6, 200, 0, mechanism="interaction", interaction_strength=10**400)


def test_subclassing_refused():
    with pytest.raises(TypeError):

        class _Sub(sd._TableFactor):
            pass


def test_crafted_pickle_state_is_validated_and_frozen():
    t = sd._TableFactor.__new__(sd._TableFactor)
    with pytest.raises(ValueError):
        t.__setstate__({"grid": np.array([2.0, 1.0, 0.0]), "values": np.zeros(3)})
    g = sd._make_interaction_form("gate", np.random.default_rng(0))
    state = {k: v for k, v in g.__dict__.items() if k != "_frozen"}
    g2 = sd._InteractionForm.__new__(sd._InteractionForm)
    g2.__setstate__(state)
    with pytest.raises(AttributeError):
        g2.scale = 2.0


def test_no_mutable_state_shared_between_tables():
    g = sd._make_interaction_form("spl_lowrank", np.random.default_rng(0))
    tables = [t for pair in g.pairs for t in pair]
    assert len({id(t.grid) for t in tables}) == len(tables)
    assert all(t.grid.base is None or not t.grid.base.flags.writeable for t in tables)
    assert not sd._norm_grid(20000).flags.writeable


def test_older_list_state_loads_with_tuple_pairs():
    g = sd._make_interaction_form("gate", np.random.default_rng(0))
    state = dict(g.__dict__)
    state["pairs"] = [list(p) for p in g.pairs]  # pre-freeze layout
    g2 = sd._InteractionForm.__new__(sd._InteractionForm)
    g2.__setstate__(state)
    assert isinstance(g2.pairs, tuple) and all(isinstance(p, tuple) for p in g2.pairs)
    assert g2(0.3, -0.7) == g(0.3, -0.7)


def test_overflowing_span_grid_rejected():
    with pytest.raises(ValueError):
        # uniform and finite, but grid[-1] - grid[0] overflows to inf
        sd._TableFactor(np.array([-1e308, -5e307, 0.0, 5e307, 1e308]), np.arange(5.0))


def test_structurally_impossible_addon_rejected():
    # d=2: no target has two cross parents, at any fraction
    for frac in (0.3, 1.0):
        with pytest.raises(sd.DegenerateSCPError):
            generate_scp(2, 200, 0, interaction_frac=frac)
    # shared-only on a graph with eligible targets but no shared pair
    for seed in range(40):
        try:
            b = generate_scp(10, 200, seed, interaction_frac=1.0)
        except sd.RejectedSCPError:
            continue
        spec = b["meta"]["interaction_addon"]
        if spec["n_eligible_targets"] > 0 and spec["n_eligible_shared_pairs"] == 0:
            with pytest.raises(sd.DegenerateSCPError, match="shared parent pair"):
                generate_scp(10, 200, seed, interaction_shared_frac=1.0)
            break
    else:
        pytest.fail("no sparse seed with targets but no shared pair")


def test_zero_terms_by_chance_is_accepted_and_visible():
    for seed in range(40):
        try:
            b = generate_scp(10, 200, seed, interaction_frac=0.01)
        except sd.RejectedSCPError:
            continue
        if b["meta"]["n_interaction_terms"] == 0:
            base = generate_scp(10, 200, seed)
            assert np.array_equal(b["df"].values, base["df"].values)
            return
    pytest.fail("no seed selected zero terms at frac=0.01")


def test_unused_forms_are_validated_but_normalised():
    off = canonical_interaction_addon(interaction_forms=("gate",), mechanism="linear")
    assert off == canonical_interaction_addon(mechanism="linear")
    on = canonical_interaction_addon(
        interaction_frac=0.5, interaction_forms=("gate",), mechanism="linear"
    )
    assert on["interaction_forms"] == ("gate",)
    with pytest.raises(ValueError):
        canonical_interaction_addon(interaction_forms=("gaet",), mechanism="linear")
