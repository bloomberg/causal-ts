# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the random-MLP mechanism and the noise-regime generators."""

import numpy as np
import pytest

from causalts.synthetic_data.structural_causal_processes import (
    _REGIME_IDX as REGIME_IDX,
)
from causalts.synthetic_data.structural_causal_processes import (
    NOISE_REGIMES,
    _draw_noise,
    _g_pnl,
    simulate_scp_with_noise,
)
from causalts.synthetic_data.synthetic_datasets import (
    MECHANISM_NAMES,
    TOPOLOGY_NAMES,
    DegenerateSCPError,
    IllConditionedSCPError,
    RejectedSCPError,
    SCPGraphGenerator,
    UnstableSCPError,
    _has_interaction_target,
    _scale_edge_activity,
    _stream,
    generate_mlp_scp,
    generate_noise_scp,
    generate_scp,
    make_mlp_func,
    make_spline_func,
    make_threshold_func,
    select_common_seeds,
    subsample_scp,
)


def _maybe(*args, **kwargs):
    """``generate_scp``, or ``None`` if the seed was rejected as unstable.

    ``generate_scp`` deliberately raises rather than damping a divergent or
    signal-free draw, because a condition-specific rescale would make the
    realised coefficients depend on the mechanism and break pairing. Tests that
    sweep conditions therefore have to tolerate a rejected seed.
    """
    try:
        return generate_scp(*args, **kwargs)
    except RejectedSCPError:
        return None


def _coeffs(links):
    return sorted(
        (j, int(i), int(lag), round(float(c), 12))
        for j, pl in links.items()
        for (i, lag), c, _f in pl
    )


class TestMakeMLPFunc:
    def test_output_normalised_to_unit_std(self):
        """The per-edge coefficient only keeps its meaning if f has unit scale."""
        rng = np.random.default_rng(0)
        x = np.random.default_rng(1).standard_normal(20000)
        stds = [np.std(make_mlp_func(rng)(x)) for _ in range(30)]
        assert 0.9 < np.mean(stds) < 1.1
        assert max(stds) < 1.3

    def test_bounded_on_extreme_input(self):
        """tanh boundedness is what lets the stationarity guard be dropped."""
        rng = np.random.default_rng(2)
        f = make_mlp_func(rng)
        extreme = f(np.array([-1e6, -100.0, 100.0, 1e6]))
        moderate = np.abs(f(np.random.default_rng(3).standard_normal(5000))).max()
        assert np.all(np.isfinite(extreme))
        assert np.abs(extreme).max() <= moderate * 1.5

    def test_scalar_and_array_agree(self):
        rng = np.random.default_rng(4)
        f = make_mlp_func(rng)
        x = np.array([-1.0, 0.0, 0.5])
        assert np.allclose([f(float(v)) for v in x], f(x))
        assert np.isscalar(f(0.3)) or np.ndim(f(0.3)) == 0

    def test_mechanisms_differ_between_draws(self):
        rng = np.random.default_rng(5)
        x = np.linspace(-3, 3, 200)
        a, b = make_mlp_func(rng)(x), make_mlp_func(rng)(x)
        assert not np.allclose(a, b)

    def test_is_nonlinear_on_average(self):
        """Not a tuning knob check -- a guard that the family stays nonlinear.

        The median draw leaves roughly 20% of the variance unexplained by a
        straight line. It is deliberately a *mixture*: some draws are close to
        linear. Asserting only on the median keeps this from being flaky.
        """
        rng = np.random.default_rng(6)
        x = np.random.default_rng(7).standard_normal(4000)
        r2 = [np.corrcoef(x, make_mlp_func(rng)(x))[0, 1] ** 2 for _ in range(100)]
        assert np.median(r2) < 0.92


class TestGenerateMLPSCP:
    def test_bundle_shape(self):
        b = generate_mlp_scp(n_vars=6, T=120, seed=0, max_lag=3)
        assert b["df"].shape == (120, 6)
        assert b["ground_truth"].shape == (6, 6, 4)
        assert b["meta"]["mechanism"] == "mlp"
        assert b["meta"]["n_cross_mlp"] >= 1

    def test_deterministic_in_seed(self):
        a = generate_mlp_scp(6, 100, 11, max_lag=3)
        b = generate_mlp_scp(6, 100, 11, max_lag=3)
        assert np.array_equal(a["df"].values, b["df"].values)
        assert np.array_equal(a["ground_truth"], b["ground_truth"])

    def test_graph_varies_with_seed(self):
        """The point of this generator: structure is random, not just noise."""
        gts = [generate_mlp_scp(8, 100, s, max_lag=3)["ground_truth"] for s in range(6)]
        assert any(not np.array_equal(gts[0], g) for g in gts[1:])

    def test_magnitudes_bounded(self):
        for seed in range(5):
            b = generate_mlp_scp(6, 200, seed, max_lag=3)
            assert np.isfinite(b["df"].values).all()
            assert b["meta"]["max_over_mean"] <= 30.0

    def test_meta_n_links_is_realised_count(self):
        # meta["n_links"] recorded the requested 10 while 6 were realised.
        # Keys and meanings follow generate_scp.
        for cf in (0.0, 0.1):
            b = generate_mlp_scp(4, 300, 0, max_lag=2, n_links=10, contemp_fraction=cf)
            n_cross = sum(
                1 for j, pl in b["links"].items() for (i, _l), _c, _f in pl if i != j
            )
            meta = b["meta"]
            assert meta["n_links"] == meta["n_cross_edges_realised"] == n_cross == 10
            assert meta["n_links_requested"] == 10
        b = generate_mlp_scp(5, 300, 0, max_lag=2)
        n_cross = sum(
            1 for j, pl in b["links"].items() for (i, _l), _c, _f in pl if i != j
        )
        assert b["meta"]["n_links_requested"] is None
        assert b["meta"]["n_links"] == b["meta"]["n_cross_edges_realised"] == n_cross

    def test_self_loops_stay_linear(self):
        """Self-loops are the AR backbone and must not become MLPs."""
        b = generate_mlp_scp(6, 100, 0, max_lag=3)
        for j, plist in b["links"].items():
            for (cause, _lag), _coeff, fname in plist:
                if cause == j:
                    assert fname == "lin"


class TestGenerateNoiseSCP:
    def test_all_regimes_run(self):
        for regime in NOISE_REGIMES:
            b = generate_noise_scp(6, 120, 0, noise_regime=regime, max_lag=3)
            assert b["df"].shape == (120, 6)
            assert np.isfinite(b["df"].values).all()

    def test_structure_is_shared_across_regimes(self):
        """The gaussian control must sit on the same graph as every other
        regime, otherwise a regime comparison is confounded by structure."""
        gts = [
            generate_noise_scp(6, 100, 3, noise_regime=r, max_lag=3)["ground_truth"]
            for r in ("gaussian", "student_t", "heteroscedastic")
        ]
        assert np.array_equal(gts[0], gts[1])
        assert np.array_equal(gts[0], gts[2])

    def test_regimes_produce_different_data(self):
        a = generate_noise_scp(6, 100, 3, noise_regime="gaussian", max_lag=3)
        b = generate_noise_scp(6, 100, 3, noise_regime="student_t", max_lag=3)
        assert not np.allclose(a["df"].values, b["df"].values)

    def test_rejects_unknown_regime(self):
        with pytest.raises(ValueError, match="noise_regime"):
            generate_noise_scp(5, 80, 0, noise_regime="not_a_regime")

    def test_deterministic_in_seed(self):
        a = generate_noise_scp(6, 100, 9, noise_regime="laplace", max_lag=3)
        b = generate_noise_scp(6, 100, 9, noise_regime="laplace", max_lag=3)
        assert np.array_equal(a["df"].values, b["df"].values)


class TestNoiseDraws:
    @pytest.mark.parametrize(
        "regime", ["gaussian", "laplace", "student_t", "uniform", "exponential"]
    )
    def test_unit_variance_and_zero_mean(self, regime):
        """Comparing regimes only isolates noise *shape* if scale is fixed."""
        rng = np.random.default_rng(0)
        draws = np.array([_draw_noise(regime, 0.0, 0.0, rng) for _ in range(40000)])
        assert abs(draws.mean()) < 0.06
        assert 0.9 < draws.std() < 1.1

    def test_heteroscedastic_scales_with_conditional_mean(self):
        rng = np.random.default_rng(0)
        small = np.std(
            [_draw_noise("heteroscedastic", 0.0, 0.0, rng) for _ in range(8000)]
        )
        large = np.std(
            [_draw_noise("heteroscedastic", 4.0, 0.0, rng) for _ in range(8000)]
        )
        assert large > 2 * small

    def test_history_dependent_scales_with_previous_value(self):
        rng = np.random.default_rng(0)
        calm = np.std(
            [_draw_noise("history_dependent", 0.0, 0.0, rng) for _ in range(8000)]
        )
        shock = np.std(
            [_draw_noise("history_dependent", 0.0, 4.0, rng) for _ in range(8000)]
        )
        assert shock > 2 * calm

    def test_pnl_distortion_is_strictly_monotone(self):
        u = np.linspace(-6, 6, 4001)
        assert np.all(np.diff(_g_pnl(u)) > 0)


class TestGenerateSCP:
    """The unified entry point: mechanism x topology x noise x latents."""

    def test_pairing_graph_identical_across_mechanisms(self):
        """The whole point of the structure/mechanism split: same seed, same graph.

        Seeds rejected as unstable are skipped, not worked around: pairing is
        only a claim about seeds every condition survived.
        """
        compared = 0
        for seed in range(6):
            bundles = [_maybe(8, 150, seed, mechanism=m) for m in MECHANISM_NAMES]
            if any(b is None for b in bundles):
                continue
            compared += 1
            for b in bundles[1:]:
                assert np.array_equal(bundles[0]["ground_truth"], b["ground_truth"])
                assert _coeffs(bundles[0]["links"]) == _coeffs(b["links"])
        assert compared >= 2, "too few seeds survived every mechanism to compare"

    def test_pairing_graph_identical_across_noise_regimes(self):
        regimes = ("gaussian", "student_t", "laplace", "heteroscedastic")
        compared = 0
        for seed in range(6):
            bundles = [_maybe(8, 150, seed, noise_regime=r) for r in regimes]
            if any(b is None for b in bundles):
                continue
            compared += 1
            for b in bundles[1:]:
                assert np.array_equal(bundles[0]["ground_truth"], b["ground_truth"])
                assert _coeffs(bundles[0]["links"]) == _coeffs(b["links"])
        assert compared >= 2, "too few seeds survived every regime to compare"

    def test_graph_varies_with_seed(self):
        gts = [
            b["ground_truth"]
            for b in (_maybe(8, 150, s, mechanism="linear") for s in range(6))
            if b is not None
        ]
        assert len(gts) >= 3
        assert any(not np.array_equal(gts[0], g) for g in gts[1:])

    def test_deterministic_in_seed(self):
        a = generate_scp(8, 150, 5, mechanism="mlp")
        b = generate_scp(8, 150, 5, mechanism="mlp")
        assert np.array_equal(a["df"].values, b["df"].values)

    @pytest.mark.parametrize("topology", TOPOLOGY_NAMES)
    def test_every_topology_runs(self, topology):
        # mechanism="linear" so this exercises the TOPOLOGY. The default preset
        # pool contains the unbounded x**2 and rejects a minority of seeds,
        # which would make this a test of the pool instead.
        b = generate_scp(10, 150, 0, topology=topology, mechanism="linear")
        assert b["df"].shape == (150, 10)
        assert np.isfinite(b["df"].values).all()

    @pytest.mark.parametrize("mechanism", MECHANISM_NAMES)
    def test_every_mechanism_runs(self, mechanism):
        b = generate_scp(6, 150, 0, mechanism=mechanism)
        assert np.isfinite(b["df"].values).all()
        assert b["meta"]["mechanism"] == mechanism

    def test_scale_free_is_hubbier_than_small_world(self):
        """Topology has to actually change the degree distribution."""

        def hubbiness(topo):
            out = []
            for s in range(8):
                bt = _maybe(15, 120, s, topology=topo, mechanism="linear")
                if bt is None:
                    continue
                gt = bt["ground_truth"]
                cross = gt.copy()
                for i in range(15):
                    cross[i, i, :] = 0
                deg = cross.sum(axis=(1, 2))
                out.append(deg.max() / max(deg.mean(), 1e-9))
            return float(np.mean(out))

        assert hubbiness("scale_free") > hubbiness("small_world")

    def test_linear_mechanism_is_actually_linear(self):
        """A quadratic must buy nothing over a straight line on a true edge."""
        gains = []
        for seed in range(6):
            b = generate_scp(6, 600, seed, mechanism="linear")
            gt, X = b["ground_truth"], b["df"].values
            for i in range(6):
                for j in range(6):
                    for lag in range(1, gt.shape[2]):
                        if i == j or not gt[i, j, lag]:
                            continue
                        xi, xj = X[:-lag, i], X[lag:, j]
                        r1 = xj - np.polyval(np.polyfit(xi, xj, 1), xi)
                        r2 = xj - np.polyval(np.polyfit(xi, xj, 2), xi)
                        gains.append(1 - r2.var() / max(r1.var(), 1e-12))
        assert np.mean(gains) < 0.02

    def test_scale_edges_enter_the_ground_truth(self):
        """A variance-only edge is a real edge; scoring is wrong if it is absent."""
        b = generate_scp(
            6,
            300,
            0,
            mechanism="linear",
            noise_regime="heteroscedastic_decoupled",
            scale_frac=0.5,
        )
        scale_links = b["meta"]["scale_links"]
        assert sum(len(v) for v in scale_links.values()) > 0
        for j, plist in scale_links.items():
            for (i, lagneg), _c, _f in plist:
                assert b["ground_truth"][i, j, -lagneg] == 1

    def test_decoupled_requires_scale_frac(self):
        with pytest.raises(ValueError, match="scale_frac"):
            generate_scp(6, 150, 0, noise_regime="heteroscedastic_decoupled")

    @pytest.mark.parametrize(
        "regime", ["gaussian", "student_t", "heteroscedastic", "pnl"]
    )
    def test_contemp_edges_reach_the_data(self, regime):
        """Lag-0 edges must be in the data, not only in the ground truth.

        This replaces a test that asserted ``NotImplementedError``: the noise
        simulator must not skip lag-0 parents: a contemporaneous edge would then
        be scored against data it never influenced, and that code
        refused non-gaussian regimes rather than fix it. The simulator now walks
        the lag-0 subgraph in topological order, so the guarantee is testable
        directly -- and it is the guarantee that matters, since a reviewer's
        objection to this generator was that heteroskedasticity needs lag 0.
        """
        b = generate_scp(
            6, 3000, 2, mechanism="linear", contemp_fraction=0.6, noise_regime=regime
        )
        X = b["df"].values
        contemp = [
            abs(np.corrcoef(X[:, i], X[:, j])[0, 1])
            for j, plist in b["links"].items()
            for (i, lag), _c, _f in plist
            if lag == 0 and i != j
        ]
        assert contemp, "no lag-0 edges were drawn"
        assert min(contemp) > 0.05

    def test_rejects_unknown_mechanism_and_topology(self):
        with pytest.raises(ValueError, match="mechanism"):
            generate_scp(6, 150, 0, mechanism="nope")
        with pytest.raises(ValueError, match="[Tt]opology"):
            generate_scp(6, 150, 0, topology="nope")

    def test_confounding_drops_variables(self):
        b = generate_scp(10, 200, 0, confound_fraction=0.5)
        assert b["df"].shape[1] < 10
        assert "ground_truth_full" in b

    def test_standardize(self):
        b = generate_scp(6, 400, 0, standardize=True)
        X = b["df"].values
        assert np.allclose(X.mean(axis=0), 0, atol=1e-8)
        assert np.allclose(X.std(axis=0), 1, atol=1e-6)


class TestThresholdAndSpline:
    """The two mechanism families added for harder, non-polynomial shapes."""

    def test_threshold_is_non_smooth(self):
        """A kink: the numerical second derivative must spike somewhere."""
        f = make_threshold_func(np.random.default_rng(0))
        g = np.linspace(-3, 3, 2001)
        d2 = np.abs(np.diff(np.asarray(f(g)), 2))
        assert d2.max() > 50 * np.median(d2[d2 > 0])

    def test_threshold_normalised(self):
        rng = np.random.default_rng(1)
        x = np.random.default_rng(2).standard_normal(20000)
        stds = [np.std(make_threshold_func(rng)(x)) for _ in range(200)]
        # Unit std is the target but unit GAIN is the binding constraint, and it
        # binds on essentially every draw: threshold is the only unbounded
        # family, so an asymptotic slope above 1 breaks the linear surrogate's
        # stability guarantee and the process diverges. The floor is what keeps
        # the cap from producing a near-flat, undetectable edge.
        assert 0.45 < np.mean(stds) < 1.05
        assert min(stds) > 0.30
        assert all(abs(np.mean(make_threshold_func(rng)(x))) < 0.1 for _ in range(50))

    def test_spline_grid_is_a_difficulty_dial(self):
        """The property the tanh MLP could not provide: tunable wiggliness."""
        x = np.random.default_rng(1).standard_normal(6000)

        def lin_r2(grid):
            rng = np.random.default_rng(0)
            return np.median(
                [
                    np.corrcoef(x, make_spline_func(rng, grid=grid)(x))[0, 1] ** 2
                    for _ in range(80)
                ]
            )

        r2 = [lin_r2(g) for g in (3, 8, 20)]
        assert r2[0] > r2[1] > r2[2]
        assert r2[2] < 0.25

    def test_spline_is_not_a_low_order_polynomial(self):
        """The MLP's real weakness: a quintic recovers ~97% of it."""
        x = np.random.default_rng(1).standard_normal(6000)
        rng = np.random.default_rng(0)
        deg5 = []
        for _ in range(60):
            y = np.asarray(make_spline_func(rng, grid=12)(x))
            deg5.append(1 - (y - np.polyval(np.polyfit(x, y, 5), x)).var() / y.var())
        assert np.median(deg5) < 0.80

    def test_spline_bounded_on_extreme_input(self):
        f = make_spline_func(np.random.default_rng(0), grid=8, span=4.0)
        out = f(np.array([-1e6, -10.0, 10.0, 1e6]))
        assert np.all(np.isfinite(out))

    def test_both_run_inside_generate_scp(self):
        for mech in ("threshold", "spline"):
            b = generate_scp(6, 200, 0, mechanism=mech)
            assert np.isfinite(b["df"].values).all()
            assert b["meta"]["mechanism"] == mech

    def test_spline_grid_reaches_generate_scp(self):
        a = generate_scp(6, 200, 0, mechanism="spline", spline_grid=3)
        b = generate_scp(6, 200, 0, mechanism="spline", spline_grid=20)
        assert not np.allclose(a["df"].values, b["df"].values)
        assert np.array_equal(a["ground_truth"], b["ground_truth"])


class TestInteraction:
    def test_produces_effect_modification(self):
        """The A->J slope must depend on B's level; that is the whole point."""

        def slope_shift(mech):
            diffs = []
            for seed in range(8):
                b = generate_scp(6, 1500, seed, mechanism=mech)
                X = b["df"].values
                for j, pl in b["links"].items():
                    cross = [it for (it, _c, _f) in pl if it[0] != j]
                    if len(cross) < 2:
                        continue
                    (ia, la_), (ib, lb_) = cross[0], cross[1]
                    la, lb = -la_, -lb_
                    ml = max(la, lb)
                    xa = X[ml - la : len(X) - la, ia]
                    xb = X[ml - lb : len(X) - lb, ib]
                    xj = X[ml:, j]
                    hi = xb > np.median(xb)
                    if hi.sum() < 40 or (~hi).sum() < 40:
                        continue
                    diffs.append(
                        abs(
                            np.polyfit(xa[hi], xj[hi], 1)[0]
                            - np.polyfit(xa[~hi], xj[~hi], 1)[0]
                        )
                    )
            return float(np.mean(diffs))

        assert slope_shift("interaction") > 4 * slope_shift("linear")

    def test_ground_truth_unchanged_by_interaction(self):
        """Products are built from existing parents, so the graph is the same."""
        a = generate_scp(8, 200, 3, mechanism="linear")
        b = generate_scp(8, 200, 3, mechanism="interaction")
        assert np.array_equal(a["ground_truth"], b["ground_truth"])

    def test_is_stable_across_seeds(self):
        """Raw products diverge; the tanh-squashed form must not."""
        for seed in range(12):
            b = generate_scp(6, 300, seed, mechanism="interaction")
            assert np.isfinite(b["df"].values).all()

    def test_terms_are_recorded(self):
        b = generate_scp(8, 200, 0, mechanism="interaction")
        assert b["meta"]["n_interaction_terms"] >= 1


class TestAuditFixes:
    """Regressions, each pinning a property with the measurement that shows it.

    Each defect here was invisible in the source and visible only in the
    realised data, so every test states the number that separates the two.
    """

    def test_stream_namespace_has_no_trailing_zero_alias(self):
        # SeedSequence DROPS trailing zero entropy words, so putting the
        # namespace in the entropy list made SeedSequence([s, 1]) and
        # SeedSequence([s, 1, 0]) the same generator -- which aliased the
        # link-budget draw onto the first structure attempt.
        for name in ("structure", "mechanism", "scale", "interaction", "simulation"):
            a = _stream(17, name).integers(0, 2**62, size=5)
            b = _stream(17, name, 0).integers(0, 2**62, size=5)
            assert not np.array_equal(a, b), f"{name}: extra=0 aliases no-extra"
        seen = {
            tuple(_stream(s, n, *e).integers(0, 2**62, size=3))
            for n in ("structure", "mechanism", "scale", "interaction", "simulation")
            for s in range(60)
            for e in ((), (0,), (1,), (2,))
        }
        assert len(seen) == 5 * 60 * 4

    def test_mlp_is_centred(self):
        # Scaling without centring left 63% of draws with |E[f]| > 0.5 and a
        # tail to 14.6. A constant that large moves the input support of every
        # downstream mechanism and pushes clipped ones onto their plateau.
        rng = np.random.default_rng(0)
        probe = np.random.default_rng(3).standard_normal(20000)
        means = [float(make_mlp_func(rng)(probe).mean()) for _ in range(200)]
        assert max(abs(m) for m in means) < 0.2

    def test_decoupled_requires_a_lag(self):
        # Scale candidates come from lags 1..max_lag, so max_lag=0 produced no
        # variance-only edges while still calling itself "decoupled".
        with pytest.raises(ValueError, match="max_lag"):
            generate_scp(
                5,
                300,
                0,
                mechanism="linear",
                max_lag=0,
                noise_regime="heteroscedastic_decoupled",
                scale_frac=0.5,
            )

    def test_history_dependent_requires_a_lag(self):
        # ARCH(1) on the variable's own previous value is a lag-1 dependence
        # that a max_lag=0 ground truth has no slice for.
        with pytest.raises(ValueError, match="max_lag"):
            generate_scp(
                5,
                300,
                0,
                max_lag=0,
                contemp_fraction=0.5,
                noise_regime="history_dependent",
            )
        generate_scp(5, 300, 0, max_lag=0, contemp_fraction=0.5)
        with pytest.raises(ValueError, match="max_lag"):
            generate_noise_scp(5, 300, 0, noise_regime="history_dependent", max_lag=0)

    @pytest.mark.parametrize("topology", ["scale_free", "small_world", "erdos_renyi"])
    def test_named_topologies_honour_contemp_fraction(self, topology):
        # The knob was accepted, recorded in metadata, and ignored: every lag
        # came from 1..max_lag, so these families produced zero lag-0 edges.
        #
        # Aggregated over seeds and compared against the sampling null, NOT
        # asserted per edge: a lag-0 edge's MARGINAL correlation can be small
        # when other paths partly cancel it (0.033 on one scale_free edge that
        # is genuinely present), so a per-edge floor would be testing path
        # cancellation rather than whether the knob works.
        T = 2000
        contemp = []
        for seed in range(6):
            b = _maybe(
                8, T, seed, topology=topology, mechanism="linear", contemp_fraction=0.5
            )
            if b is None:
                continue
            X = b["df"].values
            contemp += [
                abs(np.corrcoef(X[:, i], X[:, j])[0, 1])
                for j, pl in b["links"].items()
                for (i, lag), _c, _f in pl
                if lag == 0 and i != j
            ]
        assert contemp, f"{topology} drew no lag-0 edges at contemp_fraction=0.5"
        assert np.mean(contemp) > 4 / np.sqrt(T)

    def test_scale_frac_is_nested(self):
        # Redrawing per fraction would give a different scale graph with different
        # coefficients, so a sweep confounded "more variance signal" with
        # "different relationships exist".
        def edges(frac):
            b = generate_scp(
                8,
                300,
                0,
                mechanism="linear",
                noise_regime="heteroscedastic_decoupled",
                scale_frac=frac,
            )
            return {
                (int(i), j, -lg, round(float(c), 9))
                for j, pl in b["scale_links"].items()
                for (i, lg), c, _f in pl
            }

        small, mid, big = edges(0.15), edges(0.3), edges(0.45)
        assert small <= mid <= big
        assert len(small) < len(big)

    def test_inert_variance_edge_is_rejected(self):
        # A scale edge can sit in the ground truth contributing nothing, and the
        # mean-edge guard cannot see it: a scale edge is not in links. Here the
        # parent lives far out where tanh is saturated, so it moves log sigma
        # not at all.
        X = np.random.default_rng(0).normal(0, 1, size=(500, 3)) + 50.0
        scale_links = {0: [((1, -1), 0.9, "lin")], 1: [], 2: []}
        activity, _npts = _scale_edge_activity(X, scale_links, 1)
        assert activity < 1e-6

        # and a healthy one passes
        X2 = np.random.default_rng(0).normal(0, 1, size=(500, 3))
        activity2, npts2 = _scale_edge_activity(X2, scale_links, 1)
        assert activity2 > 0.1 and npts2 > 0

    def test_rejection_reasons_are_distinguishable(self):
        assert issubclass(UnstableSCPError, RejectedSCPError)
        assert issubclass(DegenerateSCPError, RejectedSCPError)
        assert not issubclass(DegenerateSCPError, UnstableSCPError)

    def test_subsample_is_an_exact_prefix(self):
        # standardize=True recomputes mean/sd from whatever sample it is given,
        # so a per-T call is NOT the same data plus more rows (measured 0.24
        # difference) and its transform peeks at the future of any split.
        big = generate_scp(6, 2000, 4, mechanism="linear")
        for T in (200, 500, 1000):
            sub = subsample_scp(big, T)
            assert np.array_equal(sub["df"].values, big["df"].values[:T])
            assert sub["meta"]["subsampled_from"] == 2000
        with pytest.raises(ValueError):
            subsample_scp(big, 5000)

        raw_a = generate_scp(6, 300, 4, mechanism="linear", standardize=False)
        raw_b = generate_scp(6, 2000, 4, mechanism="linear", standardize=False)
        assert np.array_equal(raw_a["df"].values, raw_b["df"].values[:300])

    def test_select_common_seeds_reports_its_bias(self):
        kept, rep = select_common_seeds(
            [{"noise_regime": r} for r in ("gaussian", "student_t", "pnl")],
            range(25),
            report=True,
            n_vars=6,
            T=800,
            mechanism="preset",
        )
        assert kept and rep["n_kept"] == len(kept)
        assert set(kept).isdisjoint(rep["dropped"])
        for seed in kept[:3]:
            for regime in ("gaussian", "student_t", "pnl"):
                generate_scp(6, 800, seed, mechanism="preset", noise_regime=regime)

    def test_random_mechanisms_expose_portable_params(self):
        # func_map holds closures, so a bundle cannot be pickled. .params is the
        # archival route: enough to rebuild the mechanism without the closure.
        rng = np.random.default_rng(0)
        for maker, kind in (
            (make_mlp_func, "mlp"),
            (make_threshold_func, "threshold"),
            (make_spline_func, "spline"),
        ):
            params = maker(rng).params
            assert params["kind"] == kind
            assert "scale" in params


class TestRoundThreeFixes:
    """Regressions for the second adversarial pass.

    Three of the round-two fixes traded one silent failure for another. Each of
    those is pinned here with the counterexample that exposed it, because in
    every case the replacement looked correct and only a constructed case where
    the answer was known showed otherwise.
    """

    def test_scale_activity_scores_a_saturated_edge_as_dead(self):
        # Under the previous CLIPPED scale map a target whose aggregate left
        # [-5, 5] had every scale edge exactly dead, and a one-sided finite
        # difference scored such an edge 0.454 -- it stepped the observations
        # back across the boundary and measured a counterfactual that never
        # occurs. The log-scale model has no cap, but a parent living where
        # tanh is saturated is still inert and must score as such.
        parent = np.concatenate([[-6.0], np.array([-5.1, -7.1] * 250)])
        X = np.column_stack([np.zeros(501), parent])
        activity, _npts = _scale_edge_activity(
            X, {0: [((1, -1), 1.0, "lin")], 1: []}, 1
        )
        assert activity < 1e-3

    def test_scale_activity_scores_an_unclipped_edge_as_active(self):
        # The old clipped g was EVEN, so a finite-difference step mapping
        # det=-0.5 to +0.5 left g unchanged and scored this perfectly active
        # edge 0.015. Two INDEPENDENT parents here; collinearity has its own
        # test below.
        rng = np.random.default_rng(0)
        x1, x2 = rng.standard_normal(501), rng.standard_normal(501)
        X = np.column_stack([np.zeros(501), x1, x2])
        activity, npts = _scale_edge_activity(
            X, {0: [((1, -1), 0.5, "lin"), ((2, -1), 0.5, "lin")], 1: [], 2: []}, 1
        )
        assert activity > 0.1
        assert npts == 500

    @pytest.mark.parametrize("seed", [13, 18, 38])
    def test_late_time_plateau_is_rejected(self, seed):
        # Whole-sample gain was 0.43 / 1.00 / 1.00 and the last-5000-observation
        # gain exactly 0.0: the process passes through a transient where nl1
        # varies, then settles where its clip(x, -50, 50) is permanently active.
        with pytest.raises(RejectedSCPError):
            generate_scp(6, 20000, seed, mechanism="preset", standardize=False)

    def test_erdos_renyi_lag0_edges_are_acyclic(self):
        # Directed ER edges are NOT index-ordered, so the round-two assumption
        # that lag-0 assignment could not cycle was false for this family:
        # 69/200 seeds raised an uncaught ValueError out of the simulator.
        for seed in range(30):
            try:
                generate_scp(
                    12,
                    200,
                    seed,
                    topology="erdos_renyi",
                    mechanism="linear",
                    contemp_fraction=0.5,
                )
            except RejectedSCPError:
                pass  # a data-dependent rejection is fine; a cycle is not

    @pytest.mark.parametrize("topology", ["scale_free", "erdos_renyi", "small_world"])
    def test_named_topologies_honour_n_links(self, topology):
        # Requesting 1, 5 or 50 links on a 15-node graph all gave 26 realised
        # edges, while the metadata reported the request back verbatim.
        for want in (5, 20, 50):
            b = generate_scp(
                15, 200, 3, topology=topology, mechanism="linear", n_links=want
            )
            assert b["meta"]["n_cross_edges_realised"] == want
            assert b["meta"]["n_links_requested"] == want

    @pytest.mark.parametrize("topology", ["scale_free", "erdos_renyi", "small_world"])
    def test_named_topologies_reject_max_lag_zero(self, topology):
        # They carry a lag-1 AR backbone that a lag-0 ground truth cannot hold,
        # or the bundle returns 11 links against 6 ground-truth edges.
        with pytest.raises(ValueError, match="max_lag"):
            generate_scp(5, 200, 0, topology=topology, mechanism="linear", max_lag=0)

    def test_ill_conditioning_is_not_called_instability(self):
        # preset seed 18 was "unstable" at T=1000 with max|x|=653 and ACCEPTED
        # at T=20000 with max|x|=654. Only the cross-variable SD ratio differed.
        assert issubclass(IllConditionedSCPError, RejectedSCPError)
        assert not issubclass(IllConditionedSCPError, UnstableSCPError)
        with pytest.raises(IllConditionedSCPError):
            generate_scp(6, 1000, 18, mechanism="preset", standardize=False)

    def test_interaction_never_returns_a_bundle_without_terms(self):
        # 72/100 accepted bundles at d=3 had no product terms at all: they were
        # the linear mechanism wearing the interaction label. The structural
        # feasibility constraint now prevents this at the source, so the
        # post-simulation DegenerateSCPError is only a backstop. What must hold
        # is the invariant: a returned interaction bundle always has terms.
        returned = 0
        for n_vars in (3, 5, 8):
            for seed in range(15):
                try:
                    b = generate_scp(n_vars, 200, seed, mechanism="interaction")
                except (RejectedSCPError, RuntimeError):
                    continue
                returned += 1
                assert b["meta"]["n_interaction_terms"] > 0
        assert returned > 20

    def test_default_mechanism_is_linear(self):
        # preset was the default and is the only family with both a superlinear
        # unbounded term and a hard clip.
        assert generate_scp(6, 200, 0)["meta"]["mechanism"] == "linear"

    def test_subsample_can_avoid_future_leakage(self):
        big = generate_scp(6, 2000, 4, mechanism="linear")
        shared = subsample_scp(big, 500)
        assert np.array_equal(shared["df"].values, big["df"].values[:500])
        own = subsample_scp(big, 500, restandardize=True)
        assert own["meta"]["restandardized_on_prefix"]
        assert abs(float(own["df"].values.mean())) < 1e-9
        assert not np.array_equal(own["df"].values, shared["df"].values)

    def test_select_common_seeds_report_is_order_independent(self):
        # Statistics collected inside the condition loop would let a seed
        # rejected by the FIRST condition contributed nothing: identical kept
        # sets gave dropped-link means of 13.75 and 16.00 depending on order.
        conds = [{"noise_regime": r} for r in ("gaussian", "student_t", "pnl")]
        a_keep, a_rep = select_common_seeds(
            conds, range(25), report=True, n_vars=6, T=600, mechanism="preset"
        )
        b_keep, b_rep = select_common_seeds(
            conds[::-1], range(25), report=True, n_vars=6, T=600, mechanism="preset"
        )
        assert a_keep == b_keep
        assert a_rep["mean_links_dropped"] == pytest.approx(
            b_rep["mean_links_dropped"], nan_ok=True
        )
        assert a_rep["mean_radius_dropped"] == pytest.approx(
            b_rep["mean_radius_dropped"], nan_ok=True
        )


class TestRoundFourFixes:
    """Regressions for the third adversarial pass.

    Two round-three fixes of mine introduced new silent failures. Both are
    pinned here with the measurement that exposed them.
    """

    @pytest.mark.parametrize("mechanism", ["mlp", "spline", "threshold"])
    def test_short_T_is_not_rejected_for_local_flatness(self, mechanism):
        # The late-window guard split the second half into four windows with no
        # minimum size, so at T=20 each window held ~2 points and an ordinary
        # smooth mechanism looked flat by chance: 3/20 mlp, 3/20 spline and 4/20
        # threshold seeds were rejected whose raw data are an exact PREFIX of a
        # T=300 sample that is accepted. Acceptance became a function of T,
        # which changes the graph population along the axis a T-curve measures.
        for seed in range(20):
            generate_scp(6, 20, seed, mechanism=mechanism, standardize=False)

    def test_restandardized_prefix_reconstructs_from_raw(self):
        # Storing the second-stage mean/sd described a transform that could not
        # map the raw trajectory to the returned prefix: max|diff| was 0.9393.
        big = generate_scp(6, 1000, 4, mechanism="mlp", standardize=True)
        prefix = subsample_scp(big, 300, restandardize=True)
        rng = _stream(4, "simulation", REGIME_IDX["gaussian"])
        raw = simulate_scp_with_noise(
            big["links"], 6, big["max_lag"], 1000, "gaussian", rng, big["func_map"]
        )
        recon = (raw[:300] - prefix["standardize_center"]) / prefix["standardize_scale"]
        assert np.abs(recon - prefix["df"].values).max() < 1e-12

    def test_scale_activity_conditions_on_other_parents(self):
        # The comment claimed the other scale parents were "accounted for" while
        # the code checked only this parent's own std. Two scale parents that
        # are affine functions of each other are not separately identifiable
        # from observational data, and a weaker guard passes both.
        # Collinearity is judged on the CONTRIBUTIONS coeff*tanh(x), not on the
        # raw parents: tanh is nonlinear, so x2 = -x1 - 0.5 gives two genuinely
        # different log-scale terms and is correctly still active. Duplicated
        # parents are the case that is not separately identifiable.
        x1 = np.random.default_rng(0).standard_normal(501)
        links = {0: [((1, -1), 0.5, "lin"), ((2, -1), 0.5, "lin")], 1: [], 2: []}
        collinear = np.column_stack([np.zeros(501), x1, x1])
        assert _scale_edge_activity(collinear, links, 1)[0] < 1e-6

        independent = np.column_stack(
            [np.zeros(501), x1, np.random.default_rng(1).standard_normal(501)]
        )
        assert _scale_edge_activity(independent, links, 1)[0] > 0.1

    def test_scale_activity_returns_an_exact_count(self):
        # Reconstructing it as int(fraction * n) truncated an exact 30 to 29.
        x = np.random.default_rng(0).standard_normal(501)
        X = np.column_stack([np.zeros(501), x])
        _act, count = _scale_edge_activity(X, {0: [((1, -1), 0.5, "lin")], 1: []}, 1)
        assert isinstance(count, int)
        assert count == 500

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"contemp_fraction": 1.2}, "contemp_fraction"),
            ({"contemp_fraction": -0.2}, "contemp_fraction"),
            ({"confound_fraction": 2.0}, "confound_fraction"),
            ({"n_links": -1}, "n_links"),
            ({"mechanism": "interaction", "interaction_strength": 0}, "interaction"),
        ],
    )
    def test_invalid_knobs_raise(self, kwargs, match):
        # contemp_fraction=1.2 did not clamp -- it changed the graph SIZE, 54
        # cross edges against a link budget of 11. n_links=-1 gave 209.
        kwargs.setdefault("mechanism", "linear")
        with pytest.raises(ValueError, match=match):
            generate_scp(8, 300, 0, **kwargs)

    def test_invalid_T_and_dimensions_raise(self):
        with pytest.raises(ValueError, match="T must be positive"):
            generate_scp(6, 0, 0, mechanism="linear")
        with pytest.raises(ValueError, match="scale_free"):
            generate_scp(2, 300, 0, topology="scale_free", mechanism="linear")
        with pytest.raises(ValueError, match="small_world"):
            generate_scp(2, 300, 0, topology="small_world", mechanism="linear")

    def test_infeasible_n_links_raises_rather_than_clamping(self):
        # 46 requested on 10 nodes silently became 45 realised.
        with pytest.raises(ValueError, match="exceeds"):
            generate_scp(
                10, 300, 0, topology="erdos_renyi", mechanism="linear", n_links=46
            )
        b = generate_scp(
            10, 300, 0, topology="erdos_renyi", mechanism="linear", n_links=45
        )
        assert b["meta"]["n_cross_edges_realised"] == 45

    def test_scp_topology_keeps_n_links_with_contemp_fraction(self):
        # contemp_fraction > 0 used to shrink n_links=10 on 4 variables to 6
        # (the N(N-1)/2 cap applied to the whole budget, not the lag-0 share).
        for cf in (0.0, 0.1, 0.5):
            b = generate_scp(
                4,
                300,
                0,
                n_links=10,
                contemp_fraction=cf,
                max_lag=2,
                mechanism="linear",
            )
            assert b["meta"]["n_cross_edges_realised"] == 10

    @pytest.mark.parametrize(
        "make",
        [
            lambda: generate_scp(1, 100, 0, mechanism="linear"),
            lambda: generate_scp(1, 100, 0, mechanism="linear", density="dense"),
            lambda: generate_mlp_scp(1, 100, 0),
            lambda: SCPGraphGenerator(1).sample(seed=0, T=100),
        ],
    )
    def test_univariate_default_budget_is_feasible(self, make):
        # The default link count for n_vars=1 was 1, which the link-budget
        # check rejects; one variable has no pair, so the default is now 0.
        b = make()
        assert b["df"].shape == (100, 1)
        assert all(i == 0 for (i, _l), _c, _f in b["links"][0])

    @pytest.mark.parametrize("n_links,max_lag", [(13, 2), (7, 0)])
    def test_scp_topology_infeasible_n_links_raises(self, n_links, max_lag):
        # 4 variables hold 12 cross links, or 6 acyclic lag-0 ones at max_lag=0.
        with pytest.raises(ValueError, match="topology='scp'"):
            generate_scp(
                4, 300, 0, n_links=n_links, max_lag=max_lag, mechanism="linear"
            )

    def test_scale_frac_reports_saturation(self):
        b = generate_scp(
            8,
            300,
            0,
            mechanism="linear",
            noise_regime="heteroscedastic_decoupled",
            scale_frac=0.5,
        )
        m = b["meta"]
        assert m["n_scale_edges"] == m["n_scale_requested"]
        assert m["n_scale_edges"] <= m["n_scale_candidates"]
        assert m["scale_in_degree"] * 8 == m["n_scale_edges"]

    def test_vertex_labels_are_exchangeable(self):
        # NetworkX BA labels encode arrival order, so low-index nodes were the
        # hubs: Spearman(label, degree) = -0.65 over 200 draws. Variable index
        # must not carry structural information.
        from scipy.stats import spearmanr

        rhos = []
        for seed in range(60):
            b = generate_scp(15, 120, seed, topology="scale_free", mechanism="linear")
            gt = b["ground_truth"].copy()
            for i in range(15):
                gt[i, i, :] = 0
            deg = gt.sum(axis=(1, 2)) + gt.sum(axis=(0, 2))
            if deg.std() > 0:
                rhos.append(spearmanr(np.arange(15), deg).correlation)
        assert abs(float(np.mean(rhos))) < 0.2

    def test_rejection_map_is_order_independent_and_complete(self):
        # Only the FIRST failure was recorded, keyed by list position, so 14 of
        # 16 rejected seeds changed their recorded reason when the condition
        # list was reversed.
        conds = [{"noise_regime": r} for r in ("gaussian", "student_t", "pnl")]
        k1, r1 = select_common_seeds(
            conds, range(20), report=True, n_vars=6, T=600, mechanism="preset"
        )
        k2, r2 = select_common_seeds(
            conds[::-1], range(20), report=True, n_vars=6, T=600, mechanism="preset"
        )
        assert k1 == k2
        assert r1["rejections"] == r2["rejections"]


class TestInteractionFeasibility:
    """The interaction family must not run on a silently denser graph population."""

    @pytest.mark.parametrize("topology", list(TOPOLOGY_NAMES))
    def test_accepted_interaction_bundles_really_interact(self, topology):
        # An accepted "interaction" bundle must contain a product term --
        # otherwise it IS the linear mechanism and scoring it as interaction
        # dilutes the condition. Infeasible seeds are REJECTED, not redrawn:
        # redrawing gave interaction a different graph from every other
        # mechanism at the same seed (8/80 seeds at d=6 scp, 58/80 at d=8
        # erdos_renyi, 73/80 at d=6 erdos_renyi), which broke pairing.
        accepted = 0
        for seed in range(20):
            try:
                b = generate_scp(
                    8, 300, seed, topology=topology, mechanism="interaction"
                )
            except RejectedSCPError:
                continue
            accepted += 1
            assert b["meta"]["n_interaction_terms"] > 0
        assert accepted > 0

    @pytest.mark.parametrize(
        "n_vars,topology",
        [(8, "scp"), (6, "scp"), (8, "erdos_renyi"), (6, "erdos_renyi")],
    )
    def test_graph_is_identical_across_mechanisms(self, n_vars, topology):
        # THE pairing contract: one structural draw per seed, shared by every
        # mechanism. Deliberately includes the sparse Erdos-Renyi settings where
        # interaction feasibility most often fails -- the earlier version of
        # this test used only d=8 default-scp seeds 0-7, a slice where the first
        # draw is almost always feasible, so it could not see the redraw.
        for seed in range(40):
            bundles = [
                _maybe(n_vars, 300, seed, mechanism=m, topology=topology)
                for m in MECHANISM_NAMES
            ]
            got = [b for b in bundles if b is not None]
            if len(got) < 2:
                continue
            for b in got[1:]:
                assert np.array_equal(got[0]["ground_truth"], b["ground_truth"])
                assert _coeffs(got[0]["links"]) == _coeffs(b["links"])
                # The structure must come from the SAME draw, not merely an
                # identical one: a mechanism-dependent attempt index is the
                # mechanism-dependent graph population, one step earlier.
                assert (
                    got[0]["meta"]["structure_attempt"]
                    == b["meta"]["structure_attempt"]
                )

    def test_infeasibly_sparse_graphs_are_rejected_not_redrawn(self):
        # d=3 sparse often admits no two-cross-parent target. That must be an
        # explicit rejection -- which select_common_seeds can intersect on --
        # rather than a quiet redraw that hands this mechanism a denser graph.
        rejected = 0
        for seed in range(40):
            try:
                b = generate_scp(3, 200, seed, mechanism="interaction")
            except DegenerateSCPError:
                rejected += 1
            except RejectedSCPError:
                pass
            else:
                assert b["meta"]["n_interaction_terms"] > 0
        assert rejected > 0

    def test_feasibility_is_a_structural_option_not_a_mechanism_effect(self):
        # require_interaction_feasible must behave identically whatever the
        # mechanism, so that passing it to every condition keeps a comparison
        # paired. If it were inferred from `mechanism`, these graphs would
        # differ.
        graphs = [
            _maybe(
                6,
                300,
                7,
                mechanism=m,
                topology="erdos_renyi",
                require_interaction_feasible=True,
            )
            for m in ("linear", "mlp", "interaction")
        ]
        got = [g for g in graphs if g is not None]
        assert len(got) >= 2
        for g in got[1:]:
            assert np.array_equal(got[0]["ground_truth"], g["ground_truth"])
        assert _has_interaction_target(got[0]["links"])


class TestLogScaleVarianceEdges:
    """The variance-only regime, after replacing the clipped mean-coupled scale.

    The old model was ``g = 0.3 + 0.7*min(|sum_s c_s x_s|, 5)``. Three separate
    defects traced to that one line, and each is pinned here.
    """

    @staticmethod
    def _edge_signal(b):
        """|corr(tanh(parent), log residual^2)| per scale edge, oracle residual."""
        X, ml, fmap = b["df"].values, b["max_lag"], b["func_map"]
        out = {}
        for j, plist in b["scale_links"].items():
            if not plist:
                continue
            mu = np.zeros(X.shape[0] - ml)
            for (i, lg), coeff, fname in b["links"].get(j, []):
                L = abs(int(lg))
                mu = mu + float(coeff) * np.asarray(
                    fmap[fname](X[ml - L : X.shape[0] - L, int(i)]), dtype=float
                )
            logsq = np.log((X[ml:, j] - mu) ** 2 + 1e-12)
            for (i, lg), _c, _f in plist:
                L = abs(int(lg))
                xi = X[ml - L : X.shape[0] - L, int(i)]
                out[(int(i), j, L)] = abs(np.corrcoef(np.tanh(xi), logsq)[0, 1])
        return out

    def _bundle(self, frac, T=8000, seed=0, n_vars=8):
        return generate_scp(
            n_vars,
            T,
            seed,
            mechanism="linear",
            noise_regime="heteroscedastic_decoupled",
            scale_frac=frac,
            standardize=False,
        )

    def test_variance_only_edges_carry_variance_and_no_mean(self):
        b = self._bundle(0.5, T=8000, n_vars=6)
        X, ml, fmap = b["df"].values, b["max_lag"], b["func_map"]
        mean_dep, var_dep = [], []
        for j, plist in b["scale_links"].items():
            if not plist:
                continue
            mu = np.zeros(X.shape[0] - ml)
            own = []
            for (i, lg), coeff, fname in b["links"].get(j, []):
                L = abs(int(lg))
                col = X[ml - L : X.shape[0] - L, int(i)]
                mu = mu + float(coeff) * np.asarray(fmap[fname](col), dtype=float)
                own.append((int(i), L, col))
            resid = X[ml:, j] - mu
            logsq = np.log(resid**2 + 1e-12)
            for (i, lg), _c, _f in plist:
                L = abs(int(lg))
                xi = X[ml - L : X.shape[0] - L, int(i)]
                other = [c for (ii, LL, c) in own if not (ii == int(i) and LL == L)]
                y, x = resid, xi
                if other:
                    Z = np.column_stack(other + [np.ones(resid.size)])
                    y = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
                    x = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
                mean_dep.append(abs(float(np.corrcoef(x, y)[0, 1])))
                var_dep.append(abs(float(np.corrcoef(np.tanh(xi), logsq)[0, 1])))
        assert var_dep, "no scale edges were drawn"
        # Variance signal present, mean signal absent: that is the definition.
        assert np.mean(var_dep) > 0.15
        assert np.mean(mean_dep) < 2 / np.sqrt(8000) * 2

    def test_scale_never_saturates(self):
        # The clipped model pinned g at 3.8 once |sum| left [-5, 5], leaving
        # every scale edge into that target exactly dead (std(g) = 0, 100% cap).
        b = self._bundle(0.6)
        X, ml = b["df"].values, b["max_lag"]
        for j, plist in b["scale_links"].items():
            if not plist:
                continue
            log_sigma = -0.5 * sum(float(c) ** 2 for _it, c, _f in plist)
            for (i, lg), c, _f in plist:
                L = abs(int(lg))
                log_sigma = log_sigma + float(c) * np.tanh(
                    X[ml - L : X.shape[0] - L, int(i)]
                )
            assert np.std(log_sigma) > 1e-3

    def test_raising_scale_frac_keeps_existing_edges_detectable(self):
        # What is guaranteed, and what is not. Under the clipped model a shared
        # edge collapsed 0.526 -> 0.112 through CANCELLATION: parents entered
        # one absolute value and silenced each other. That is fixed -- terms are
        # additive in the log scale.
        #
        # But scale_frac now sets a constant per-target in-degree, so raising it
        # adds parents to every target and each one necessarily explains less of
        # log sigma. The surviving guarantee is that shared edges keep their
        # identity, their coefficient, and detectability -- NOT their effect
        # size. Claiming otherwise would be claiming a free lunch.
        lo, hi = self._edge_signal(self._bundle(0.15)), self._edge_signal(
            self._bundle(0.45)
        )
        shared = set(lo) & set(hi)
        assert shared
        # still well above the sampling null of 2/sqrt(8000) = 0.022
        assert min(hi[k] for k in shared) > 0.05

    def test_every_target_is_heteroscedastic_in_the_same_way(self):
        # Targets with no scale parents must not fall
        # back to mean-coupled heteroscedasticity, so raising scale_frac
        # switched a newly touched target's whole noise model. Every target now
        # has the same scale in-degree, so none is a special case -- and none
        # has mean-coupled variance.
        b = self._bundle(0.3, T=8000)
        X, ml, fmap = b["df"].values, b["max_lag"], b["func_map"]
        for j, plist in b["scale_links"].items():
            assert plist, "every target should have scale parents"
            mu = np.zeros(X.shape[0] - ml)
            for (i, lg), coeff, fname in b["links"].get(j, []):
                L = abs(int(lg))
                mu = mu + float(coeff) * np.asarray(
                    fmap[fname](X[ml - L : X.shape[0] - L, int(i)]), dtype=float
                )
            resid = X[ml:, j] - mu
            # Some association is expected and is NOT mean-coupling of the
            # noise model: the scale parents live in the same system as the
            # mean parents, so |residual| and |mean| share ancestry through the
            # graph. Measured across seeds: median 0.081, p95 0.264. What must
            # not happen is a mean-coupled fallback, where sigma is a function
            # of this target's own conditional mean.
            assert abs(float(np.corrcoef(np.abs(mu), np.abs(resid))[0, 1])) < 0.45


class TestScaleParentCountDoesNotLeak:
    """The scale in-degree must not be inferable from the data.

    A varying in-degree is, at AUC 0.999 from residual kurtosis: log sigma is a
    sum of k terms, so the residual is a scale mixture whose SHAPE depends on k
    (excess kurtosis -0.02 / 1.88 / 4.81 / 8.11 for k = 0..3). That hands a
    method the degree sequence of the exact subgraph it is scored on recovering
    -- edge F1 0.388 -> 0.882 when the leaked counts are exploited.

    Matching the log-scale variance, its autocorrelation, the latent term count
    and the second moment closes one channel at a time and bottoms out at AUC
    0.78 from E[|r/sd(r)|]: a latent tanh(AR(1)) driver does not share the law
    of a transformed real parent. The construction
    now gives every target the SAME scale in-degree, which removes the quantity
    rather than hiding it.
    """

    @pytest.mark.parametrize("scale_frac", [0.2, 0.3, 0.5])
    @pytest.mark.parametrize("n_vars", [6, 8, 12])
    def test_scale_in_degree_is_constant(self, scale_frac, n_vars):
        for seed in range(6):
            try:
                b = generate_scp(
                    n_vars,
                    400,
                    seed,
                    mechanism="linear",
                    noise_regime="heteroscedastic_decoupled",
                    scale_frac=scale_frac,
                )
            except RejectedSCPError:
                continue
            degrees = {len(b["scale_links"].get(j, [])) for j in range(n_vars)}
            assert len(degrees) == 1, f"in-degree varies: {degrees}"
            assert degrees != {0}

    def test_no_target_level_statistic_can_rank_targets(self):
        # With a constant in-degree there is nothing for a target-level
        # statistic to separate. This asserts the premise directly rather than
        # re-measuring an AUC that is undefined with one class.
        b = generate_scp(
            8,
            1000,
            0,
            mechanism="linear",
            noise_regime="heteroscedastic_decoupled",
            scale_frac=0.3,
        )
        counts = [len(b["scale_links"].get(j, [])) for j in range(8)]
        assert len(set(counts)) == 1
        # ...and the residual second moments are comparable across targets, so
        # no target stands out by scale either.
        X, ml, fmap = b["df"].values, b["max_lag"], b["func_map"]
        m2 = []
        for j in range(8):
            mu = np.zeros(X.shape[0] - ml)
            for (i, lg), coeff, fname in b["links"].get(j, []):
                L = abs(int(lg))
                mu = mu + float(coeff) * np.asarray(
                    fmap[fname](X[ml - L : X.shape[0] - L, int(i)]), dtype=float
                )
            m2.append(float(((X[ml:, j] - mu) ** 2).mean()))
        assert max(m2) / max(min(m2), 1e-12) < 8.0


class TestScaleActivityGuardRobustness:
    """Constructed cases for the acceptance guard, where the answer is known."""

    def test_affine_duplicate_parents_are_rejected(self):
        # Non-identifiability is a property of the PARENTS. tanh(2x+1) is not an
        # affine function of tanh(x), so a fit in term space left a large
        # residual and this was accepted at activity 0.19 -- even though the two
        # direct scale effects cannot be separated by any observational data.
        rng = np.random.default_rng(0)
        a = rng.standard_normal(2000)
        links = {2: [((0, -1), 0.8, "lin"), ((1, -1), 0.8, "lin")]}
        for other in (2 * a + 1, a.copy(), -3 * a - 7):
            X = np.column_stack([a, other, rng.standard_normal(2000)])
            assert _scale_edge_activity(X, links, 1)[0] == 0.0
        X = np.column_stack([a, rng.standard_normal(2000), rng.standard_normal(2000)])
        assert _scale_edge_activity(X, links, 1)[0] > 0.1

    def test_out_of_range_lag_raises_instead_of_reporting_full_activity(self):
        # X[max_lag-lag : n-lag] with lag > max_lag is an EMPTY slice -> nan ->
        # min(inf, nan) is inf -> the function took its "no scale edges" branch
        # and reported activity 1.0 over 1998 points for an edge it had measured
        # on zero.
        X = np.random.default_rng(0).standard_normal((2000, 2))
        for bad_lag in (-3, -5, 0, 1):
            with pytest.raises(ValueError, match="lag"):
                _scale_edge_activity(X, {1: [((0, bad_lag), 0.8, "lin")]}, 2)
        act, npts = _scale_edge_activity(X, {1: [((0, -2), 0.8, "lin")]}, 2)
        assert act > 0 and npts == 1998
