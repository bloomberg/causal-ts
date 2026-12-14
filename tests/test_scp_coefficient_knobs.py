# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""generate_scp coefficient knobs: auto_range, no_self_frac, coupling_scale."""

import hashlib
import json
import math

import numpy as np
import pytest

import causalts.synthetic_data.synthetic_datasets as sd
from causalts.synthetic_data.synthetic_datasets import (
    RejectedSCPError,
    UnstableSCPError,
    generate_scp,
)

# Digests of bundles generated before the knobs existed. Rounded, so a last-bit
# libm/LAPACK difference across platforms does not flip them; the exact-bytes
# comparison against the previous release was done over a broad grid offline.
PINNED = [
    (5, 200, 0, {}, "0e35f4b95c3fad1c"),
    (5, 200, 1, {}, "0d0f81acf199a3aa"),
    (
        6,
        200,
        2,
        {"mechanism": "spline", "topology": "erdos_renyi", "density": "dense"},
        "ab61d3a870928197",
    ),
    (
        6,
        200,
        3,
        {"mechanism": "mlp", "topology": "scale_free", "contemp_fraction": 0.3},
        "59ab487995c25b05",
    ),
    (
        8,
        200,
        4,
        {"mechanism": "threshold", "density": "dense", "interaction_frac": 1.0},
        "5118e59203e4eaa4",
    ),
]

DEFAULTS = {"auto_range": None, "no_self_frac": 0.0, "coupling_scale": 1.0}


def _digest(b):
    h = hashlib.sha256()
    h.update(np.round(b["df"].values, 8).tobytes())
    h.update(np.ascontiguousarray(b["ground_truth"], dtype=np.int8).tobytes())
    for j in sorted(b["links"]):
        for (i, lag), c, f in b["links"][j]:
            h.update(f"{j},{i},{lag},{c:.10f},{f};".encode())
    return h.hexdigest()[:16]


def _split(links):
    """``{j: coeff}`` of lag-1 self-loops and ``{(i, j, lag): coeff}`` of the rest."""
    self_c, cross = {}, {}
    for j, plist in links.items():
        for (i, lag), c, _f in plist:
            if i == j and lag == -1:
                self_c[j] = c
            else:
                cross[(i, j, lag)] = c
    return self_c, cross


@pytest.mark.parametrize("d,T,seed,kw,expected", PINNED)
def test_defaults_unchanged(d, T, seed, kw, expected):
    assert _digest(generate_scp(d, T, seed, **kw)) == expected
    b = generate_scp(d, T, seed, **kw, **DEFAULTS)
    assert _digest(b) == expected
    assert "coefficient_knobs" not in b["meta"]
    assert "+coefficients" not in b["name"]


def test_auto_range_sets_self_loops_only():
    base = generate_scp(8, 300, 0)
    b = generate_scp(8, 300, 0, auto_range=(0.2, 0.3))
    s0, c0 = _split(base["links"])
    s1, c1 = _split(b["links"])
    assert set(s1) == set(s0) == set(range(8))
    assert all(0.2 <= c <= 0.3 for c in s1.values())
    assert c1 == c0
    np.testing.assert_array_equal(b["ground_truth"], base["ground_truth"])
    assert b["meta"]["structure_attempt"] == base["meta"]["structure_attempt"]
    assert b["meta"]["coefficient_knobs"]["auto_range"] == [0.2, 0.3]
    assert b["name"] == base["name"] + (
        " +coefficients(auto_range=(0.2, 0.3), no_self_frac=0.0, coupling_scale=1.0)"
    )


def test_auto_range_point():
    b = generate_scp(6, 300, 1, auto_range=(0.4, 0.4))
    assert set(_split(b["links"])[0].values()) == {0.4}


def test_no_self_frac_removes_self_loops_from_links_and_truth():
    base = generate_scp(8, 300, 0)
    b = generate_scp(8, 300, 0, no_self_frac=0.5)
    gone = b["meta"]["coefficient_knobs"]["no_self_vars"]
    assert len(gone) == 4
    s1, c1 = _split(b["links"])
    assert set(s1) == set(range(8)) - set(gone)
    s0, c0 = _split(base["links"])
    assert c1 == c0 and all(s1[j] == s0[j] for j in s1)
    diag = np.diagonal(b["ground_truth"][:, :, 1])
    assert set(np.flatnonzero(diag == 0)) == set(gone)
    # Only the removed self-loops differ from the default truth.
    expected = base["ground_truth"].copy()
    expected[gone, gone, 1] = 0
    np.testing.assert_array_equal(b["ground_truth"], expected)


def test_no_self_frac_nested_and_full():
    sets = [
        set(
            generate_scp(10, 200, 3, no_self_frac=f)["meta"]["coefficient_knobs"][
                "no_self_vars"
            ]
        )
        for f in (0.2, 0.5, 0.8)
    ]
    assert [len(s) for s in sets] == [2, 5, 8]
    assert sets[0] <= sets[1] <= sets[2]
    b = generate_scp(6, 200, 3, no_self_frac=1.0)
    assert not _split(b["links"])[0]
    assert not np.diagonal(b["ground_truth"][:, :, 1]).any()


def test_coupling_scale_multiplies_cross_edges():
    base = generate_scp(8, 300, 2, contemp_fraction=0.3)
    b = generate_scp(8, 300, 2, contemp_fraction=0.3, coupling_scale=0.5)
    s0, c0 = _split(base["links"])
    s1, c1 = _split(b["links"])
    assert s1 == s0
    assert set(c1) == set(c0) and any(k[2] == 0 for k in c0)
    for k, c in c0.items():
        assert c1[k] == pytest.approx(0.5 * c, rel=1e-12)
    np.testing.assert_array_equal(b["ground_truth"], base["ground_truth"])
    assert b["meta"]["spectral_radius"] < base["meta"]["spectral_radius"]


def test_knobs_do_not_disturb_each_other():
    a = generate_scp(10, 200, 4, auto_range=(0.5, 0.7), coupling_scale=0.5)
    b = generate_scp(
        10, 200, 4, auto_range=(0.5, 0.7), coupling_scale=0.5, no_self_frac=0.3
    )
    sa, ca = _split(a["links"])
    sb, cb = _split(b["links"])
    assert ca == cb
    assert all(sb[j] == sa[j] for j in sb)
    c = generate_scp(10, 200, 4, coupling_scale=0.7, no_self_frac=0.3)
    assert (
        c["meta"]["coefficient_knobs"]["no_self_vars"]
        == b["meta"]["coefficient_knobs"]["no_self_vars"]
    )


def test_mechanism_pairing_kept_for_a_setting():
    kw = dict(auto_range=(0.6, 0.8), coupling_scale=0.5, no_self_frac=0.25)
    lin = generate_scp(8, 300, 5, mechanism="linear", **kw)
    spl = generate_scp(8, 300, 5, mechanism="spline", **kw)
    strip = {j: [(k, c) for k, c, _f in plist] for j, plist in lin["links"].items()}
    assert strip == {
        j: [(k, c) for k, c, _f in plist] for j, plist in spl["links"].items()
    }
    np.testing.assert_array_equal(lin["ground_truth"], spl["ground_truth"])


def test_nonstationary_setting_is_refused_not_damped():
    with pytest.raises(UnstableSCPError, match="linear surrogate") as exc:
        generate_scp(8, 300, 0, auto_range=(0.95, 0.95), coupling_scale=3.0)
    assert isinstance(exc.value, RejectedSCPError)


def test_accepted_settings_are_stationary():
    for seed in range(5):
        b = generate_scp(10, 300, seed, auto_range=(0.85, 0.95), coupling_scale=0.1)
        assert b["meta"]["spectral_radius"] < 1.0
        assert (
            b["meta"]["coefficient_knobs"]["spectral_radius_default"]
            == generate_scp(10, 300, seed)["meta"]["spectral_radius"]
        )


@pytest.mark.parametrize(
    "kw",
    [
        dict(auto_range=(0.5, 0.4)),
        dict(auto_range=(0.5, 1.0)),
        dict(auto_range=(-1.0, 0.5)),
        dict(auto_range=(0.1, math.nan)),
        dict(auto_range=(0.1, 0.2, 0.3)),
        dict(auto_range=0.5),
        dict(auto_range=("a", "b")),
        dict(no_self_frac=-0.1),
        dict(no_self_frac=1.1),
        dict(no_self_frac=math.nan),
        dict(coupling_scale=0.0),
        dict(coupling_scale=-1.0),
        dict(coupling_scale=math.inf),
        dict(coupling_scale=math.nan),
        dict(coupling_scale=5e-324),
        dict(coupling_scale=1e7),
        dict(coupling_scale=True),
        dict(coupling_scale=np.array([0.5])),
        dict(no_self_frac=True),
        dict(no_self_frac=np.array([0.5])),
        dict(auto_range=(False, False)),
        dict(no_self_frac=0.5, noise_regime="history_dependent"),
        dict(auto_range=(0.0, 0.0), noise_regime="history_dependent"),
        dict(auto_range=("0.2", "0.3")),
        dict(auto_range=(0.1, 10**400)),
        dict(coupling_scale=10**400),
        dict(no_self_frac="0.5"),
        dict(auto_range=(0.2, 0.3), max_lag=0),
        dict(no_self_frac=0.5, max_lag=0),
    ],
)
def test_invalid_inputs(kw):
    with pytest.raises(ValueError):
        generate_scp(6, 200, 0, **kw)


def test_coupling_scale_with_max_lag_zero():
    base = generate_scp(6, 200, 0, max_lag=0, contemp_fraction=0.5)
    b = generate_scp(6, 200, 0, max_lag=0, contemp_fraction=0.5, coupling_scale=0.5)
    np.testing.assert_array_equal(b["ground_truth"], base["ground_truth"])
    c0, c1 = _split(base["links"])[1], _split(b["links"])[1]
    assert c0 and set(c1) == set(c0)
    for k, c in c0.items():
        assert c1[k] == pytest.approx(0.5 * c, rel=1e-12)


def test_defaults_draw_nothing(monkeypatch):
    names = []
    real = sd._stream

    def spy(seed, name, *extra):
        names.append(name)
        return real(seed, name, *extra)

    monkeypatch.setattr(sd, "_stream", spy)
    generate_scp(6, 200, 0, mechanism="spline")
    generate_scp(6, 200, 0, mechanism="spline", **DEFAULTS)
    assert "coefficients" not in names
    generate_scp(6, 200, 0, coupling_scale=0.5)
    assert "coefficients" in names


def test_explicit_defaults_exactly_identical():
    kw = dict(mechanism="mlp", density="dense", interaction_frac=0.5)
    a = generate_scp(8, 300, 1, **kw)
    b = generate_scp(8, 300, 1, **kw, **DEFAULTS)
    assert a["df"].values.tobytes() == b["df"].values.tobytes()
    assert a["links"] == b["links"] and a["meta"].keys() == b["meta"].keys()
    np.testing.assert_array_equal(a["ground_truth"], b["ground_truth"])


def test_numpy_knobs_are_canonical_floats():
    b = generate_scp(
        6, 200, 0, no_self_frac=np.float32(0.5), coupling_scale=np.float64(0.5)
    )
    spec = b["meta"]["coefficient_knobs"]
    assert type(spec["no_self_frac"]) is float
    assert type(spec["coupling_scale"]) is float


@pytest.mark.parametrize(
    "extra",
    [
        dict(confound_fraction=0.3),
        dict(interventions=[{"targets": "auto"}, {"type": "shift"}]),
        dict(noise_regime="heteroscedastic_decoupled", scale_frac=0.3),
        dict(interaction_frac=1.0, density="dense"),
        dict(noise_regime="history_dependent"),
    ],
)
def test_knobs_compose_with_other_features(extra):
    kw = dict(auto_range=(0.6, 0.8), coupling_scale=0.4)
    if extra.get("noise_regime") != "history_dependent":
        kw["no_self_frac"] = 0.3
    ok = 0
    for seed in range(4):
        try:
            b = generate_scp(8, 300, seed, **kw, **extra)
        except RejectedSCPError:
            continue
        ok += 1
        assert b["meta"]["spectral_radius"] < 1.0
        assert "coefficient_knobs" in b["meta"]
    assert ok


def test_no_self_vars_are_full_system_indices_under_confounding():
    for seed in range(6):
        try:
            b = generate_scp(10, 300, seed, confound_fraction=0.3, no_self_frac=0.5)
        except RejectedSCPError:
            continue
        gone = b["meta"]["coefficient_knobs"]["no_self_vars"]
        f2o = b["full_to_observed"]
        observed = sorted(f2o[j] for j in gone if j in f2o)
        diag = np.diagonal(b["ground_truth"][:, :, 1])
        assert sorted(np.flatnonzero(diag == 0)) == observed
        return
    pytest.fail("no accepted confounded bundle in 6 seeds")


def test_meta_round_trips_through_strict_json():
    for kw in (
        dict(auto_range=(0.2, 0.3), no_self_frac=0.5, coupling_scale=0.5),
        dict(coupling_scale=0.5),
    ):
        spec = generate_scp(6, 200, 0, **kw)["meta"]["coefficient_knobs"]
        assert json.loads(json.dumps(spec, allow_nan=False)) == spec
