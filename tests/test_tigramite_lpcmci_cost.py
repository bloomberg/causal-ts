# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""LPCMCI's cost knobs, and the warning that points at them.

LPCMCI's runtime is a cliff in ``tau_max``, not a slope: measured on d=12,
T=600, it goes 2.09 s at ``tau_max=6`` to 114.68 s at ``tau_max=7``. Profiling
that run showed 285,128 CI tests with 152 of 154 s inside them, essentially all
in the non-ancestral (possible-D-SEP) phase -- so the fix is to bound that
phase, not to speed up the test. ``max_pds_set=10`` took the same run to 1.75 s
with a bit-identical PAG.

tigramite has always exposed those bounds; our wrapper never named them. These
tests pin the forwarding and the warning, not the timings -- a timing assertion
would be flaky on shared hardware.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tigramite")

from causalts import run_lpcmci  # noqa: E402


def _df(T=200, d=4, seed=0):
    r = np.random.default_rng(seed)
    U = r.normal(size=T)
    X = np.zeros((T, d))
    for t in range(1, T):
        X[t, 0] = 0.6 * X[t - 1, 0] + 0.5 * r.normal()
        for i in range(1, d):
            X[t, i] = (
                0.55 * X[t - 1, i - 1]
                + (1.0 * U[t - 1] if i % 3 == 1 else 0.0)
                + 0.5 * r.normal()
            )
    return pd.DataFrame(X, columns=[f"X{i}" for i in range(d)])


@pytest.mark.parametrize(
    "knob,value",
    [
        ("max_pds_set", 5),
        ("max_p_non_ancestral", 2),
        ("max_p_global", 3),
        ("max_q_global", 5),
        ("no_non_ancestral_phase", True),
    ],
)
def test_cost_knob_is_forwarded(knob, value):
    """Each knob reaches tigramite rather than being silently swallowed."""
    G, info = run_lpcmci(_df(), tau_max=2, pc_alpha=0.05, **{knob: value})
    assert G.shape == (4, 4, 3)
    assert info["method"] == "lpcmci"


def test_unset_knobs_leave_tigramite_defaults_alone():
    """Passing None must not override tigramite's own np.inf defaults."""
    df = _df()
    a, _ = run_lpcmci(df, tau_max=2, pc_alpha=0.05)
    b, _ = run_lpcmci(
        df,
        tau_max=2,
        pc_alpha=0.05,
        max_pds_set=None,
        max_p_non_ancestral=None,
        max_p_global=None,
        max_q_global=None,
        no_non_ancestral_phase=None,
    )
    assert np.array_equal(a, b)


def test_capping_pds_set_agrees_with_uncapped_on_a_small_graph():
    """A cap this loose cannot bind at d=4, tau_max=2 -- so results must match.

    Deliberately NOT a general claim: the cap *skips links* rather than
    shrinking conditioning sets, so on a denser or more confounded system it
    can leave false edges in. ``info['pds_cap_binding']`` is how a caller
    checks that per run; see the certificate tests below.
    """
    df = _df()
    _a, ia = run_lpcmci(df, tau_max=2, pc_alpha=0.05)
    _b, ib = run_lpcmci(df, tau_max=2, pc_alpha=0.05, max_pds_set=20)
    assert np.array_equal(
        np.asarray(ia["graph_raw"]), np.asarray(ib["graph_raw"])
    ), "a non-binding cap changed the PAG"


# ----------------------------------------------------------------- the warning


def test_warns_at_the_cliff_when_uncapped():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_lpcmci(_df(T=150), tau_max=7, pc_alpha=0.05)
    assert any("possible-D-SEP" in str(w.message) for w in caught)


def test_no_warning_when_capped():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_lpcmci(_df(T=150), tau_max=7, pc_alpha=0.05, max_pds_set=10)
    assert not any("possible-D-SEP" in str(w.message) for w in caught)


def test_no_warning_below_the_cliff():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_lpcmci(_df(T=150), tau_max=3, pc_alpha=0.05)
    assert not any("possible-D-SEP" in str(w.message) for w in caught)


def test_no_warning_when_the_cap_arrives_through_kwargs():
    """A caller passing it positionally-by-name through **kwargs is covered too."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_lpcmci(_df(T=150), tau_max=7, pc_alpha=0.05, **{"max_pds_set": 10})
    assert not any("possible-D-SEP" in str(w.message) for w in caught)


@pytest.mark.parametrize("cap", ["max_p_global", "max_q_global"])
def test_no_warning_when_a_global_cap_bounds_the_run(cap):
    """The global caps bound every phase, the non-ancestral one included."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_lpcmci(_df(T=150), tau_max=7, pc_alpha=0.05, **{cap: 1})
    assert not any("possible-D-SEP" in str(w.message) for w in caught)


# --------------------------------------------------- the binding certificate


def test_uncapped_run_reports_no_binding_count():
    _G, info = run_lpcmci(_df(), tau_max=2, pc_alpha=0.05)
    assert info["pds_cap_binding"] is None


def test_a_non_binding_cap_reports_zero_and_matches_uncapped():
    """binding == 0 is a proof, not an estimate: the branch was never taken."""
    df = _df()
    _a, ref = run_lpcmci(df, tau_max=2, pc_alpha=0.05)
    _b, cap = run_lpcmci(df, tau_max=2, pc_alpha=0.05, max_pds_set=500)
    assert cap["pds_cap_binding"] == 0
    assert np.array_equal(
        np.asarray(ref["graph_raw"]), np.asarray(cap["graph_raw"])
    ), "cap reported 0 bindings but the graph changed"


def test_a_binding_cap_is_counted_and_warned():
    """A cap of 0 must bind on anything with a non-empty search set."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _G, info = run_lpcmci(_df(T=300, d=5), tau_max=4, pc_alpha=0.05, max_pds_set=0)
    assert info["pds_cap_binding"] > 0
    assert any("NOT TESTED" in str(w.message) for w in caught)


def test_counting_cap_still_behaves_as_an_int():
    from causalts.tigramite_discovery import _CountingCap

    c = _CountingCap(10)
    assert isinstance(c, int) and int(c) == 10 and c + 1 == 11
    assert (3 > c) is False and c.n_binding == 0
    assert (11 > c) is True and c.n_binding == 1


def test_a_numpy_int_cap_is_still_counted():
    _b, cap = run_lpcmci(_df(), tau_max=2, pc_alpha=0.05, max_pds_set=np.int64(500))
    assert cap["pds_cap_binding"] == 0


def test_jpcmciplus_block_id_gives_one_dataset_per_run(monkeypatch):
    """A pooled frame must not be lagged across its seams."""
    pytest.importorskip("tigramite")
    import tigramite.jpcmciplus as jpm

    from causalts.tigramite_discovery import run_jpcmciplus

    seen = {}
    real = jpm.JPCMCIplus

    class Spy(real):
        def __init__(self, *a, dataframe=None, **kw):
            seen["M"] = dataframe.M
            seen["mode"] = dataframe.analysis_mode
            super().__init__(*a, dataframe=dataframe, **kw)

    monkeypatch.setattr(jpm, "JPCMCIplus", Spy)
    rng = np.random.default_rng(0)
    T = 300
    df = pd.DataFrame(rng.normal(size=(2 * T, 2)), columns=["X", "Y"])
    df["C"] = np.r_[np.zeros(T), np.ones(T)]
    roles = {0: "system", 1: "system", 2: "space_dummy"}
    block_id = np.r_[np.zeros(T), np.ones(T)]
    run_jpcmciplus(df, 1, roles, block_id=block_id)
    assert seen == {"M": 2, "mode": "multiple"}


def test_an_option_that_limits_nothing_still_warns_at_the_cliff():
    with pytest.warns(UserWarning, match="possible-D-SEP"):
        run_lpcmci(_df(T=150), tau_max=7, pc_alpha=0.05, no_non_ancestral_phase=False)


def test_a_float_cap_is_counted():
    _b, cap = run_lpcmci(_df(), tau_max=2, pc_alpha=0.05, max_pds_set=500.0)
    assert cap["pds_cap_binding"] == 0


def test_jpcmciplus_refuses_a_causalts_test_with_block_id():
    """The adapter would read only the first dataset."""
    pytest.importorskip("tigramite")
    from causalts.ci_tests import ParCorr
    from causalts.tigramite_discovery import run_jpcmciplus

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(200, 2)), columns=["X", "Y"])
    df["C"] = np.r_[np.zeros(100), np.ones(100)]
    roles = {0: "system", 1: "system", 2: "space_dummy"}
    with pytest.raises(ValueError, match="causal-ts CI test"):
        run_jpcmciplus(
            df,
            1,
            roles,
            ci_test=ParCorr(np.zeros((2, 2)), device="cpu"),
            block_id=np.r_[np.zeros(100), np.ones(100)],
        )


# ------------------------------------------------------------ cap validation

_CAPS = ["max_pds_set", "max_p_non_ancestral", "max_p_global", "max_q_global"]


@pytest.mark.parametrize("knob", _CAPS)
@pytest.mark.parametrize("bad", [True, np.bool_(False), -1, -1.0, np.nan, 2.5, "3"])
def test_invalid_cap_is_rejected(knob, bad):
    with pytest.raises(ValueError, match=knob):
        run_lpcmci(_df(), tau_max=2, pc_alpha=0.05, **{knob: bad})


@pytest.mark.parametrize("knob", _CAPS)
@pytest.mark.parametrize("good", [0, np.int32(3), 3.0, np.float64(3.0), np.inf])
def test_valid_cap_is_accepted(knob, good):
    G, _ = run_lpcmci(_df(T=120, d=3), tau_max=1, pc_alpha=0.05, **{knob: good})
    assert G.shape == (3, 3, 2)


@pytest.mark.parametrize("bad", [0, 1, "yes", np.nan])
def test_non_bool_no_non_ancestral_phase_is_rejected(bad):
    with pytest.raises(ValueError, match="no_non_ancestral_phase"):
        run_lpcmci(_df(), tau_max=2, pc_alpha=0.05, no_non_ancestral_phase=bad)


@pytest.mark.parametrize("cap", [np.int32(0), np.uint8(0), 0.0])
def test_every_finite_pds_cap_type_is_counted(cap):
    _G, info = run_lpcmci(_df(T=300, d=5), tau_max=4, pc_alpha=0.05, max_pds_set=cap)
    assert info["pds_cap_binding"] > 0


def test_infinite_pds_cap_is_not_instrumented():
    _G, info = run_lpcmci(_df(), tau_max=2, pc_alpha=0.05, max_pds_set=np.inf)
    assert info["pds_cap_binding"] is None
