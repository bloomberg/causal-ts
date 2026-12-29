# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for blocked cross-fitting and dependent calibration."""

import numpy as np
import pytest

from causalts.ci_tests._residual_score import (
    BlockCrossFitter,
    FeatureBank,
    SplineSelectRidge,
    bartlett_bandwidth,
    blocked_folds,
    hac_se,
    make_regressor,
    moving_block_bootstrap,
    multiplier_bootstrap,
)


class TestSplineSelectRidge:
    """The default nuisance learner of GCM/WGCM/PCM."""

    def test_spline_path_matches_sklearn_pipeline(self):
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import SplineTransformer, StandardScaler

        rng = np.random.default_rng(0)
        for n, dz in ((40, 1), (120, 2), (300, 3)):
            Z = rng.standard_normal((n, dz))
            y = np.sin(2 * Z[:, 0]) + 0.5 * rng.standard_normal(n)
            Zt = 1.3 * rng.standard_normal((50, dz))  # includes out-of-range rows
            ref = make_pipeline(
                StandardScaler(),
                SplineTransformer(n_knots=12, degree=3, include_bias=False),
                RidgeCV(alphas=np.logspace(-3, 3, 13)),
            ).fit(Z, y)
            ours = SplineSelectRidge(select=False).fit(Z, y)
            assert np.allclose(ours.predict(Zt), ref.predict(Zt), atol=1e-9)

    def test_wide_design_matches_sklearn(self):
        """p > n takes the dual-Gram path; it must give the same fit."""
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import SplineTransformer, StandardScaler

        rng = np.random.default_rng(7)
        Z = rng.standard_normal((40, 6))  # 6 x 13 = 78 basis columns > 40 rows
        y = np.sin(2 * Z[:, 0]) + 0.5 * rng.standard_normal(40)
        Zt = 1.3 * rng.standard_normal((30, 6))
        ref = make_pipeline(
            StandardScaler(),
            SplineTransformer(n_knots=12, degree=3, include_bias=False),
            RidgeCV(alphas=np.logspace(-3, 3, 13)),
        ).fit(Z, y)
        ours = SplineSelectRidge(select=False).fit(Z, y)
        assert np.allclose(ours.predict(Zt), ref.predict(Zt), atol=1e-8)

    def test_selects_linear_on_linear_data_and_spline_on_nonlinear(self):
        rng = np.random.default_rng(1)
        Z = rng.standard_normal((200, 2))
        lin = SplineSelectRidge().fit(Z, Z @ [1.0, -0.5] + rng.standard_normal(200))
        wig = SplineSelectRidge().fit(
            Z, np.sin(3 * Z[:, 0]) + 0.3 * rng.standard_normal(200)
        )
        assert lin.models_[0][0] is False
        assert wig.models_[0][0] is True

    def test_multi_output_equals_separate_fits(self):
        rng = np.random.default_rng(2)
        Z = rng.standard_normal((150, 3))
        y1 = Z[:, 0] + rng.standard_normal(150)
        y2 = np.cos(Z[:, 1]) + rng.standard_normal(150)
        joint = SplineSelectRidge().fit(Z, np.column_stack([y1, y2])).predict(Z)
        assert np.allclose(joint[:, 0], SplineSelectRidge().fit(Z, y1).predict(Z))
        assert np.allclose(joint[:, 1], SplineSelectRidge().fit(Z, y2).predict(Z))

    def test_degenerate_inputs_stay_finite(self):
        rng = np.random.default_rng(3)
        y = rng.standard_normal(30)
        const = np.column_stack([np.ones(30), rng.standard_normal(30)])
        wide = rng.standard_normal((30, 6))  # 6 x 13 basis columns > 30 rows
        for Z in (const, wide, np.ones((30, 1))):
            assert np.all(np.isfinite(SplineSelectRidge().fit(Z, y).predict(Z)))

    def test_constant_training_column_is_inert_on_held_out_rows(self):
        rng = np.random.default_rng(6)
        Z = np.column_stack([rng.standard_normal(60), np.zeros(60)])
        y = Z[:, 0] + 0.5 * rng.standard_normal(60)
        Zt = np.column_stack([np.linspace(-1, 1, 5), np.full(5, 7.0)])
        with_dead = SplineSelectRidge().fit(Z, y).predict(Zt)
        without = SplineSelectRidge().fit(Z[:, :1], y).predict(Zt[:, :1])
        assert np.allclose(with_dead, without, atol=1e-12)

    def test_trending_z_linear_null_stays_calibrated_under_blocked_crossfit(self):
        """Blocked folds on a drifting Z put held-out rows outside the training
        range, where the spline basis is flat; the linear candidate must still be
        picked when the truth is linear, so the null is not rejected."""
        from causalts.ci_tests import create_ci_test

        rej = {"gcm": 0, "pcm": 0}
        for r in range(40):
            g = np.random.default_rng(r)
            z = 3 * np.linspace(-1, 1, 200) + 0.3 * g.standard_normal(200)
            x = z + g.standard_normal(200)
            y = z + g.standard_normal(200)
            d = np.column_stack([x, y, z])
            for name in rej:
                rej[name] += create_ci_test(name, d)(0, 1, [2])[0] <= 0.05
        assert rej["gcm"] <= 8
        assert rej["pcm"] <= 8

    def test_is_the_score_tests_default(self):
        from causalts.ci_tests import create_ci_test

        d = np.random.default_rng(4).standard_normal((60, 3))
        for name in ("gcm", "wgcm", "pcm"):
            assert create_ci_test(name, d).regressors == ("spline_select",)
        assert create_ci_test("pcm", d).projection == "spline_select"

    def test_nonlinear_null_is_not_rejected_like_linear_ridge(self):
        """The regression this learner fixes: with E[X|Z], E[Y|Z] nonlinear and
        X indep Y | Z, a linear nuisance leaves signal in both residuals and GCM
        rejects far above alpha."""
        from causalts.ci_tests import create_ci_test

        rng = np.random.default_rng(5)
        rej = {"ridge": 0, "spline_select": 0}
        for _ in range(40):
            z = rng.standard_normal(150)
            x = np.sin(2 * z) + z**2 + 0.5 * rng.standard_normal(150)
            y = np.cos(2 * z) + z**2 + 0.5 * rng.standard_normal(150)
            d = np.column_stack([x, y, z])
            for reg in rej:
                p = create_ci_test("gcm", d, regressors=(reg,), crossfit="full")(
                    0, 1, [2]
                )[0]
                rej[reg] += p <= 0.05
        assert rej["ridge"] >= 20
        assert rej["spline_select"] <= 8


class TestBlockedFolds:
    def test_eval_blocks_partition_the_series(self):
        folds = list(blocked_folds(100, n_splits=5, gap=0))
        covered = np.concatenate([e for _, e in folds])
        assert np.array_equal(np.sort(covered), np.arange(100))

    def test_eval_blocks_are_contiguous(self):
        for _, eval_idx in blocked_folds(100, n_splits=5, gap=3):
            assert np.array_equal(eval_idx, np.arange(eval_idx[0], eval_idx[-1] + 1))

    @pytest.mark.parametrize("gap", [0, 1, 5, 10])
    def test_embargo_excludes_neighbours(self, gap):
        """The whole point: no training row sits within `gap` of an eval row."""
        n = 120
        for train_idx, eval_idx in blocked_folds(n, n_splits=4, gap=gap):
            lo, hi = eval_idx[0], eval_idx[-1]
            forbidden = set(range(max(0, lo - gap), min(n, hi + gap + 1)))
            assert not (set(train_idx.tolist()) & forbidden)

    def test_rejects_bad_arguments(self):
        with pytest.raises(ValueError):
            list(blocked_folds(50, n_splits=1))
        with pytest.raises(ValueError):
            list(blocked_folds(50, n_splits=3, gap=-1))


class TestBlockCrossFitter:
    def test_residuals_have_full_length(self):
        rng = np.random.default_rng(0)
        Z = rng.standard_normal((80, 2))
        y = Z[:, 0] + rng.standard_normal(80)
        res = BlockCrossFitter(n_splits=4, gap=2).residuals(y, Z)
        assert res.shape == (80,)
        assert np.all(np.isfinite(res))

    def test_removes_linear_signal(self):
        rng = np.random.default_rng(1)
        Z = rng.standard_normal((300, 1))
        y = 3.0 * Z[:, 0] + 0.1 * rng.standard_normal(300)
        res = BlockCrossFitter(n_splits=5, gap=1, regressors=("ridge",)).residuals(y, Z)
        assert res.std() < 0.5 * y.std()

    def test_empty_conditioning_set_centres_only(self):
        y = np.arange(50, dtype=float)
        res = BlockCrossFitter().residuals(y, np.zeros((50, 0)))
        assert np.allclose(res, y - y.mean())

    def test_gap_from_lag_structure(self):
        fitter = BlockCrossFitter(gap=None)
        assert fitter.effective_gap == 1
        fitter.set_gap(7)
        assert fitter.effective_gap == 7

    def test_unknown_learner_rejected(self):
        with pytest.raises(ValueError):
            BlockCrossFitter(regressors=("nope",))
        with pytest.raises(ValueError):
            make_regressor("nope")


class TestCalibration:
    def test_hac_matches_iid_when_uncorrelated(self):
        rng = np.random.default_rng(2)
        q = rng.standard_normal(500)
        iid = q.std(ddof=1) / np.sqrt(500)
        assert hac_se(q) == pytest.approx(iid, rel=0.35)

    def test_hac_exceeds_iid_under_positive_autocorrelation(self):
        rng = np.random.default_rng(3)
        e = rng.standard_normal(600)
        q = np.empty(600)
        q[0] = e[0]
        for t in range(1, 600):
            q[t] = 0.8 * q[t - 1] + e[t]
        assert hac_se(q) > 1.5 * q.std(ddof=1) / np.sqrt(600)

    def test_bandwidth_positive(self):
        assert bartlett_bandwidth(40) >= 1
        assert bartlett_bandwidth(1000) >= 1

    def test_multiplier_bootstrap_returns_valid_pvalue(self):
        rng = np.random.default_rng(4)
        Q = rng.standard_normal((150, 3))
        for kind in ("iid", "dependent"):
            p, stat = multiplier_bootstrap(Q, n_boot=199, kind=kind, rng=rng)
            assert 0.0 < p <= 1.0
            assert np.isfinite(stat)

    def test_multiplier_bootstrap_detects_a_shifted_score(self):
        rng = np.random.default_rng(5)
        Q = rng.standard_normal((200, 2)) + 0.6
        p, _ = multiplier_bootstrap(Q, n_boot=299, kind="iid", rng=rng)
        assert p < 0.05

    def test_multiplier_bootstrap_rejects_unknown_kind(self):
        with pytest.raises(ValueError):
            multiplier_bootstrap(np.zeros((20, 1)), kind="banana")

    def test_moving_block_bootstrap_runs(self):
        rng = np.random.default_rng(6)
        q = rng.standard_normal(120)
        p, stat = moving_block_bootstrap(
            q, lambda v: float(v.mean()), n_boot=99, rng=rng
        )
        assert 0.0 < p <= 1.0
        assert np.isfinite(stat)


class TestFeatureBank:
    def test_always_includes_constant(self):
        rng = np.random.default_rng(7)
        bank = FeatureBank()
        W = bank.build(rng.standard_normal((60, 2)))
        assert bank.names_[0] == "constant"
        assert np.allclose(W[:, 0], 1.0)

    def test_empty_conditioning_set(self):
        W = FeatureBank().build(None, n=30)
        assert W.shape == (30, 1)
        assert np.allclose(W, 1.0)

    def test_respects_max_weights(self):
        rng = np.random.default_rng(8)
        bank = FeatureBank(max_dirs=3, max_weights=4)
        W = bank.build(rng.standard_normal((80, 6)))
        assert W.shape[1] <= 4
        assert len(bank.names_) == W.shape[1]

    def test_bank_size_independent_of_conditioning_dimension(self):
        rng = np.random.default_rng(9)
        small = FeatureBank().build(rng.standard_normal((80, 2))).shape[1]
        large = FeatureBank().build(rng.standard_normal((80, 12))).shape[1]
        assert small == large

    def test_rejects_unknown_weight(self):
        with pytest.raises(ValueError):
            FeatureBank(weights=("constant", "nope"))


class TestStableSeeding:
    """Seeds must not come from Python's per-process-randomised hash()."""

    def test_stable_seed_is_deterministic_across_processes(self):
        import subprocess
        import sys

        code = (
            "from causalts.ci_tests.cit_test import stable_seed;"
            "print(stable_seed('abc', 'def'))"
        )
        seen = {
            subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True
            ).stdout.strip()
            for _ in range(3)
        }
        assert len(seen) == 1, f"seed varies across processes: {seen}"

    def test_bootstrap_pvalue_is_stable_across_processes(self):
        """A resampling test must return the same p-value in a fresh process."""
        import subprocess
        import sys

        code = (
            "import numpy as np;"
            "from causalts.ci_tests import create_ci_test;"
            "rng = np.random.default_rng(0);"
            "z = rng.standard_normal((150, 2));"
            "d = np.column_stack([z[:,0] + rng.standard_normal(150),"
            " z[:,0] + rng.standard_normal(150), z]);"
            "print(round(create_ci_test('wgcm', d, n_boot=199)(0, 1, [2, 3])[0], 10))"
        )
        seen = {
            subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True
            ).stdout.strip()
            for _ in range(3)
        }
        assert len(seen) == 1, f"p-value varies across processes: {seen}"


class TestReviewFixes:
    def test_tied_values_share_a_rank_weight(self):
        from causalts.ci_tests._residual_score import _centred_ranks

        r = _centred_ranks(np.array([3.0, 1.0, 3.0, 1.0, 2.0]))
        assert r[0] == r[2] and r[1] == r[3]
        assert np.allclose(_centred_ranks(np.full(6, 4.0)), 0.0)
        v = np.random.default_rng(0).standard_normal(50)
        ordinal = np.argsort(np.argsort(v))
        assert np.array_equal(_centred_ranks(v), 2.0 * ordinal / 49.0 - 1.0)

    @pytest.mark.parametrize("name", ["gcm", "wgcm", "pcm"])
    def test_conditioning_order_does_not_matter(self, name):
        from causalts.ci_tests import create_ci_test

        rng = np.random.default_rng(3)
        Z = rng.standard_normal((150, 3))
        x = np.tanh(Z[:, 0]) + 0.5 * Z[:, 1] + rng.standard_normal(150)
        y = Z[:, 0] - 0.4 * Z[:, 2] + 0.2 * x + rng.standard_normal(150)
        data = np.column_stack([x, y, Z])
        kw = {"max_weights": 3} if name == "wgcm" else {}
        a = create_ci_test(name, data, **kw)(0, 1, [2, 3, 4])
        b = create_ci_test(name, data, **kw)(0, 1, [4, 2, 3])
        assert a == b

    def test_wgcm_cache_key_covers_bank_settings(self):
        from causalts.ci_tests.wgcm import WGCM

        data = np.random.default_rng(0).standard_normal((40, 3))
        seed_material = WGCM(data)._param_hash()
        default = WGCM(data)._cache_hash()
        for kw in ({"max_dirs": 1}, {"max_weights": 4}, {"block_length": 5}):
            assert WGCM(data, **kw)._cache_hash() != default
            # The draws are seeded from _param_hash, which must not move.
            assert WGCM(data, **kw)._param_hash() == seed_material

    @pytest.mark.parametrize("name", ["gcm", "wgcm", "pcm"])
    def test_entries_from_older_cache_keys_are_not_reused(self, name):
        from causalts.ci_tests import create_ci_test

        rng = np.random.default_rng(2)
        data = rng.standard_normal((120, 3))
        ci = create_ci_test(name, data)
        key = ci._get_array_hash(0, 1, [2])
        if name == "pcm":
            from hashlib import sha1

            key += "_x" + sha1(np.ascontiguousarray(data[:, 0])).hexdigest()
        ci.pvalue_cache[(key, ci._param_hash())] = [0.123456, 9.0]  # pre-fix format
        assert ci(0, 1, [2])[0] != 0.123456

    def test_random_crossfit_does_not_depend_on_xy_order(self):
        from causalts.ci_tests import create_ci_test

        rng = np.random.default_rng(4)
        z = rng.standard_normal(150)
        data = np.column_stack(
            [z + rng.standard_normal(150), np.sin(z) + rng.standard_normal(150), z]
        )
        for name in ("gcm", "wgcm"):
            a = create_ci_test(name, data, crossfit="random")(0, 1, [2])
            b = create_ci_test(name, data, crossfit="random")(1, 0, [2])
            assert a == b, name

    def test_cache_identity_covers_min_samples(self):
        from causalts.ci_tests import create_ci_test
        from causalts.ci_tests.rcot import RCoT

        data = np.random.default_rng(0).standard_normal((60, 3))
        for name in ("gcm", "wgcm", "pcm"):
            a = create_ci_test(name, data, min_samples=30)._cache_hash()
            b = create_ci_test(name, data, min_samples=40)._cache_hash()
            assert a != b, name
        a = RCoT(data, device="cpu", min_samples=30).param_hash
        assert a != RCoT(data, device="cpu", min_samples=40).param_hash

    def test_pcm_rejects_an_unknown_projection(self):
        from causalts.ci_tests.pcm import PCM

        with pytest.raises(ValueError, match="nuisance learner"):
            PCM(np.zeros((40, 3)), projection="splines")

    def test_moving_block_bootstrap_detects_a_mean_shift(self):
        rng = np.random.default_rng(6)
        noise = rng.standard_normal(200)
        mean = lambda v: float(v.mean())  # noqa: E731
        p_shift, _ = moving_block_bootstrap(noise + 0.5, mean, n_boot=199, rng=rng)
        p_null, _ = moving_block_bootstrap(noise, mean, n_boot=199, rng=rng)
        assert p_shift < 0.01
        assert p_null > 0.05


class TestResidualCache:
    """The per-(column, Z) residual cache changes no result, call order or state."""

    @staticmethod
    def _data(T=150, nan=False, seed=0):
        rng = np.random.default_rng(seed)
        data = rng.standard_normal((T, 5))
        data[:, 0] += np.sin(data[:, 2])
        data[:, 1] += data[:, 3] ** 2 / 3
        if nan:
            data[rng.random(data.shape) < 0.05] = np.nan
        return data

    @staticmethod
    def _queries():
        qs = [(0, 1, [2]), (0, 1, [2, 3]), (0, 4, [2, 3]), (1, 4, [2, 3]), (0, 1, [])]
        qs += [(1, 0, [3, 2]), (4, 0, [2]), (0, 3, [1, 2, 4])]
        return qs + [(y, x, z) for x, y, z in qs]

    @pytest.mark.parametrize("name", ["gcm", "wgcm"])
    @pytest.mark.parametrize("crossfit", ["blocked", "full", "random"])
    @pytest.mark.parametrize("nan", [False, True])
    def test_cache_on_and_off_agree_bitwise(self, name, crossfit, nan):
        from causalts.ci_tests import create_ci_test

        data = self._data(nan=nan)
        on = create_ci_test(name, data, crossfit=crossfit)
        off = create_ci_test(name, data, crossfit=crossfit, resid_cache_mb=0)
        for q in self._queries():
            assert on(*q) == off(*q)
            assert on._fitter._selected == off._fitter._selected
            assert (on.n_tests, on.n_actual_tests) == (off.n_tests, off.n_actual_tests)
        assert on.pvalue_cache == off.pvalue_cache
        if crossfit == "random":
            assert not on._resid_cache._d
        else:
            assert on._resid_cache._d

    def test_cache_follows_column_contents_and_gap(self):
        from causalts.ci_tests import create_ci_test

        data = self._data()
        ci = create_ci_test("gcm", data)
        ref = create_ci_test("gcm", data, resid_cache_mb=0)
        assert ci(0, 1, [2]) == ref(0, 1, [2])
        # an adapter may swap the array, or the lag layout may widen the embargo
        data2 = data.copy()
        data2[:, 2] = data2[::-1, 2]
        ci.data = data2
        ref.data = data2
        ci.pvalue_cache.clear()
        ref.pvalue_cache.clear()
        assert ci(0, 1, [2]) == ref(0, 1, [2])
        ci.set_lag_structure(5, [0, 1, 2, 3])
        ref.set_lag_structure(5, [0, 1, 2, 3])
        ci.pvalue_cache.clear()
        ref.pvalue_cache.clear()
        assert ci(0, 1, [2]) == ref(0, 1, [2])

    def test_cache_is_bounded(self):
        from causalts.ci_tests import create_ci_test

        ci = create_ci_test("gcm", self._data(T=400), resid_cache_mb=0.04)
        for z in ([2], [3], [4], [2, 3], [2, 4], [3, 4]):
            ci(0, 1, z)
        # an entry counts residual + column + Z: 3.2 kB per column at 400 rows,
        # so 9.6 kB with one conditioning column and 12.8 kB with two
        d = ci._resid_cache._d
        assert ci._resid_cache._bytes == sum(nb for _, nb in d.values())
        assert sorted(nb for _, nb in d.values()) == [12800] * 3
        assert ci._resid_cache._bytes <= 0.04 * 2**20

    def test_an_entry_larger_than_the_budget_is_not_stored(self):
        """resid_cache_mb is a hard bound: at 400 rows an entry with one
        conditioning column counts 9.6 kB, so a 9 kB budget stores none (the
        results are those without the cache)."""
        from causalts.ci_tests import create_ci_test

        data = self._data(T=400)
        budget = 9000 / 2**20
        on = create_ci_test("gcm", data, resid_cache_mb=budget)
        off = create_ci_test("gcm", data, resid_cache_mb=0)
        for q in [(0, 1, [2]), (0, 4, [2]), (1, 0, [3])]:
            assert on(*q) == off(*q)
            assert on._fitter._selected == off._fitter._selected
        assert not on._resid_cache._d and on._resid_cache._bytes == 0
        assert on.pvalue_cache == off.pvalue_cache

    def test_a_digest_collision_is_caught(self, monkeypatch):
        """Every key colliding: a hit is checked against the stored inputs, so a
        different column or Z is fitted afresh."""
        from causalts.ci_tests import _residual_score as rs
        from causalts.ci_tests import create_ci_test

        monkeypatch.setattr(rs, "_digest", lambda b: b"same")
        data = self._data()
        on = create_ci_test("gcm", data)
        off = create_ci_test("gcm", data, resid_cache_mb=0)
        for q in self._queries():
            assert on(*q) == off(*q)
            assert on._fitter._selected == off._fitter._selected
        assert on.pvalue_cache == off.pvalue_cache
        assert 0 < len(on._resid_cache._d) <= 3  # one per (layout, shape) of Z

    @pytest.mark.parametrize("crossfit", ["full", "blocked"])
    def test_layout_is_part_of_the_key(self, crossfit):
        """C- and Fortran-ordered copies of one ill-conditioned Z each get the
        residual a fresh fit on that layout gives; strided or non-float64 arrays
        bypass the cache."""
        from causalts.ci_tests import create_ci_test

        rng = np.random.default_rng(2)
        base = rng.standard_normal((80, 3))
        Zc = np.column_stack([base, base @ [1, 1e-9, 1] + 1e-12 * base[:, 0]] * 2)
        Zc = np.ascontiguousarray(Zc[:, :7])
        Zf = np.asfortranarray(Zc)
        v = Zc @ rng.standard_normal(7) + rng.standard_normal(80)
        kw = dict(crossfit=crossfit, regressors=("ridge",))
        ci = create_ci_test("gcm", self._data(), **kw)
        ref = create_ci_test("gcm", self._data(), resid_cache_mb=0, **kw)
        wide = np.zeros((80, 14))
        wide[:, ::2] = Zc
        for Z in (Zc, Zf, Zc, Zf, wide[:, ::2], Zc.astype(np.float32)):
            got = ci._residuals(v, Z, None)
            want = ref._residuals(v, Z, None)
            assert got.tobytes() == want.tobytes()
        assert len(ci._resid_cache._d) == 2  # one per layout; the rest bypassed

    class _Overflowing(np.float64):
        """Finite as a NumPy scalar, ``inf`` as a Python float: a large
        ``np.longdouble`` on platforms where it is wider than float64."""

        def __float__(self):
            return float("inf")

    @pytest.mark.parametrize(
        "bad",
        [-1, True, np.bool_(True), float("nan"), "64", _Overflowing(1.0)],
    )
    def test_rejects_a_bad_budget(self, bad):
        from causalts.ci_tests import create_ci_test

        with pytest.raises(ValueError, match="resid_cache_mb"):
            create_ci_test("gcm", self._data(), resid_cache_mb=bad)

    def test_failed_fits_are_not_cached(self, monkeypatch):
        from causalts.ci_tests import _residual_score as rs
        from causalts.ci_tests import create_ci_test
        from causalts.ci_tests.cit_test import CIUntestableError

        class Failing:
            def fit(self, Z, y):
                raise np.linalg.LinAlgError("boom")

        monkeypatch.setitem(rs.NUISANCE_LEARNERS, "failing", Failing)
        data = self._data()
        on = create_ci_test("gcm", data, regressors=("failing",))
        off = create_ci_test("gcm", data, regressors=("failing",), resid_cache_mb=0)
        assert on(0, 1, [2]) == off(0, 1, [2])  # mean fallback
        on.set_strict_untestable(True)
        for _ in range(2):
            with pytest.raises(CIUntestableError):
                on(0, 1, [3])

    @staticmethod
    def _learners():
        from sklearn.linear_model import LinearRegression, Ridge

        class Noisy(Ridge):
            """Draws from the global NumPy stream on every fit."""

            def fit(self, Z, y):
                np.random.random()
                return super().fit(Z, y)

        return {"A": lambda: Ridge(alpha=1.0), "B": LinearRegression, "N": Noisy}

    @pytest.mark.parametrize("crossfit", ["blocked", "full"])
    @pytest.mark.parametrize("name", ["custom", "ridge"])
    def test_re_registered_learner_bypasses_the_cache(
        self, crossfit, name, monkeypatch
    ):
        """A learner registered under a used name, custom or built-in, is fitted
        afresh as on main, and a learner drawing random numbers draws them on
        every fit (the global stream ends where main's does)."""
        from causalts.ci_tests import _residual_score as rs
        from causalts.ci_tests import create_ci_test

        L = self._learners()
        data = self._data()
        kw = dict(crossfit=crossfit, regressors=(name,))
        monkeypatch.setitem(rs.NUISANCE_LEARNERS, name, L["A"])
        on = create_ci_test("gcm", data, **kw)
        off = create_ci_test("gcm", data, resid_cache_mb=0, **kw)
        for learner, q in [("A", (0, 1, [2, 3])), ("B", (0, 4, [2, 3]))]:
            monkeypatch.setitem(rs.NUISANCE_LEARNERS, name, L[learner])
            assert on(*q) == off(*q)
        monkeypatch.setitem(rs.NUISANCE_LEARNERS, name, L["N"])
        states = []
        for ci in (on, off):
            np.random.seed(5)
            ci.pvalue_cache.clear()
            ci(0, 1, [2, 3])
            ci(0, 3, [2, 4])
            ci(0, 1, [2, 3])  # p-value cache hit
            ci.pvalue_cache.clear()
            ci(0, 1, [2, 3])
            states.append(np.random.random())
        assert states[0] == states[1]
        assert not on._resid_cache._d

    def test_builtin_learners_are_cached(self):
        from causalts.ci_tests import create_ci_test

        ci = create_ci_test("gcm", self._data(), regressors=("ridge", "tree"))
        ci(0, 1, [2, 3])
        assert len(ci._resid_cache._d) == 2

    def test_copying_an_instance_keeps_the_cache_on(self):
        """copy.deepcopy (or pickling) makes copyreg cache ``__slotnames__`` on
        the fitter's class; that is not a code change and must not turn the
        cache off for the rest of the process."""
        import copy

        from causalts.ci_tests import create_ci_test

        copy.deepcopy(create_ci_test("gcm", self._data()))
        ci = create_ci_test("gcm", self._data())
        ci(0, 1, [2, 3])
        assert len(ci._resid_cache._d) > 0

    @pytest.mark.parametrize("crossfit", ["blocked", "full"])
    def test_a_changed_fitter_bypasses_the_cache(self, crossfit):
        """The fitter fitting with other learners than ``regressors`` names, or a
        fitter of another class, is fitted afresh as on main."""
        from causalts.ci_tests import _residual_score as rs
        from causalts.ci_tests import create_ci_test

        class Fitter(rs.BlockCrossFitter):
            def residuals(self, y, Z, strict=False):
                return super().residuals(y, Z, strict) + 1.0

        data = self._data()
        on = create_ci_test("gcm", data, crossfit=crossfit)
        off = create_ci_test("gcm", data, crossfit=crossfit, resid_cache_mb=0)
        assert on(0, 1, [2, 3]) == off(0, 1, [2, 3])
        n = len(on._resid_cache._d)
        for ci in (on, off):
            ci._fitter.regressors = ("ridge",)
        assert on(0, 4, [2, 3]) == off(0, 4, [2, 3])
        for ci in (on, off):
            ci._fitter = Fitter(regressors=ci.regressors)
            ci.set_lag_structure(5, [0, 1])
        assert on(0, 3, [2, 4]) == off(0, 3, [2, 4])
        assert len(on._resid_cache._d) == n

    @staticmethod
    def _same_run(on, off, steps):
        """Run ``steps`` (``(setup, query)``) on both; every output, counter,
        p-value cache entry, ``_selected`` and the global RNG state agree."""
        for setup, q in steps:
            outs = []
            for ci in (on, off):
                np.random.seed(11)
                with setup():
                    outs.append((ci(*q), ci._fitter._selected, np.random.random()))
            assert outs[0] == outs[1]
            assert (on.n_tests, on.n_actual_tests) == (off.n_tests, off.n_actual_tests)
        assert on.pvalue_cache == off.pvalue_cache

    @pytest.mark.parametrize("crossfit", ["blocked", "full"])
    def test_thread_limits_are_part_of_the_key(self, crossfit, monkeypatch):
        """Two queries sharing X | Z, the BLAS thread limit changed from 1 to 2
        between them, with a fit whose last bits follow the thread count (as
        OpenBLAS's do; emulated, since this test cannot rely on the platform's
        BLAS): the second query refits X | Z, as main does."""
        import contextlib

        from sklearn.linear_model import Ridge

        from causalts.ci_tests import _residual_score as rs
        from causalts.ci_tests import create_ci_test

        limit = {"n": 1}

        orig_predict = Ridge.predict
        predicts = {"n": 0}

        # Patched inside scikit-learn (outside the code snapshot, so the cache
        # stays on and only the runtime key separates the fits).
        def predict(self, X):
            predicts["n"] += 1
            return orig_predict(self, X) * (1 + limit["n"] * 2.0**-50)

        monkeypatch.setattr(Ridge, "predict", predict)
        sig = lambda: (("blas", "", limit["n"]),)  # noqa: E731
        monkeypatch.setattr(rs, "pool_signature", sig, raising=False)

        @contextlib.contextmanager
        def limits(n):
            old, limit["n"] = limit["n"], n
            try:
                yield
            finally:
                limit["n"] = old

        data = self._data()
        kw = dict(crossfit=crossfit, regressors=("ridge",))
        on = create_ci_test("gcm", data, **kw)
        off = create_ci_test("gcm", data, resid_cache_mb=0, **kw)
        q1, q2 = (0, 1, [2, 3]), (0, 4, [2, 3])
        self._same_run(on, off, [(lambda: limits(1), q1), (lambda: limits(2), q2)])
        self._same_run(on, off, [(lambda: limits(1), (0, 3, [2, 4]))])
        self._same_run(on, off, [(lambda: limits(2), (0, 1, [2, 4]))])
        self._same_run(on, off, [(lambda: limits(2), (0, 4, [2, 4]))])  # a hit
        # the patched predict ran, and the cache did reuse fits across steps
        n_on = predicts["n"]
        predicts["n"] = 0
        fresh = create_ci_test("gcm", data, resid_cache_mb=0, **kw)
        for n, q in [
            (1, q1),
            (2, q2),
            (1, (0, 3, [2, 4])),
            (2, (0, 1, [2, 4])),
            (2, (0, 4, [2, 4])),
        ]:
            with limits(n):
                fresh(*q)
        n_off = predicts["n"]
        assert 0 < n_on - n_off < n_off  # cache on: fewer fits, but some
        assert on._resid_cache._d

    @pytest.mark.parametrize("crossfit", ["blocked", "full"])
    @pytest.mark.parametrize("name", ["Ridge", "StandardScaler", "make_pipeline", "np"])
    def test_a_replaced_module_global_bypasses_the_cache(
        self, crossfit, name, monkeypatch
    ):
        """``rs.Ridge`` (which the built-in ``ridge`` factory resolves at call
        time) or another global it uses, replaced between two queries sharing
        X | Z: the second refits with the replacement, as on main."""
        import types

        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        from causalts.ci_tests import _residual_score as rs
        from causalts.ci_tests import create_ci_test

        used = {"n": 0}

        class HalfRidge(Ridge):
            def predict(self, X):
                used["n"] += 1
                return super().predict(X) * 0.5

        class CountingScaler(StandardScaler):
            def transform(self, X, copy=None):
                used["n"] += 1
                return super().transform(X, copy=copy) * 1.5

        def counting_pipeline(*steps):
            used["n"] += 1
            return make_pipeline(*steps[:-1], HalfRidge())

        np_proxy = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np)})
        replacement = {
            "Ridge": HalfRidge,
            "StandardScaler": CountingScaler,
            "make_pipeline": counting_pipeline,
            "np": np_proxy,
        }[name]
        data = self._data()
        kw = dict(crossfit=crossfit, regressors=("ridge",))
        on = create_ci_test("gcm", data, **kw)
        off = create_ci_test("gcm", data, resid_cache_mb=0, **kw)
        assert on(0, 1, [2, 3]) == off(0, 1, [2, 3])
        n = len(on._resid_cache._d)
        assert n  # cached before the replacement
        monkeypatch.setattr(rs, name, replacement)
        assert on(0, 4, [2, 3]) == off(0, 4, [2, 3])
        assert on._fitter._selected == off._fitter._selected
        assert len(on._resid_cache._d) == n  # bypassed, nothing new stored
        if name != "np":
            assert used["n"] > 0  # the replacement really was used

    @pytest.mark.parametrize(
        "target, name, crossfit",
        [
            ("SplineSelectRidge", "predict", "blocked"),
            ("SplineSelectRidge", "_design", "full"),
            ("BlockCrossFitter", "residuals", "blocked"),
            ("BlockCrossFitter", "_select_learner", "blocked"),
            ("module", "_loo_ridge", "blocked"),
            ("module", "blocked_folds", "blocked"),
            ("folds", "_LOO_ALPHAS", "blocked"),
            ("ResidualScoreCIT", "_fit_residuals", "full"),
        ],
    )
    def test_a_replaced_method_bypasses_the_cache(
        self, target, name, crossfit, monkeypatch
    ):
        """A method of the fitting classes, or a module function they call,
        replaced in place after a first query: the next query sharing X | Z is
        fitted with the replacement, as on main."""
        from causalts.ci_tests import _residual_score as rs
        from causalts.ci_tests import create_ci_test

        regs = ("spline_select", "ridge") if name == "_select_learner" else None
        kw = dict(crossfit=crossfit) | ({"regressors": regs} if regs else {})
        data = self._data()
        on = create_ci_test("gcm", data, **kw)
        off = create_ci_test("gcm", data, resid_cache_mb=0, **kw)
        assert on(0, 1, [2, 3]) == off(0, 1, [2, 3])
        n = len(on._resid_cache._d)
        from causalts.ci_tests import _folds_ridge

        owner = {"module": rs, "folds": _folds_ridge}.get(target) or getattr(rs, target)
        orig = getattr(owner, name)
        if name == "_LOO_ALPHAS":
            patched = orig[:1].copy()  # one penalty: a different selected fit
        elif name == "_select_learner":

            def patched(self, Z, y):
                return self.regressors[-1]

        elif name == "blocked_folds":

            def patched(n, n_splits=5, gap=0):
                return orig(n, n_splits=n_splits, gap=gap + 2)

        elif name == "_loo_ridge":

            def patched(X, Y):
                loo, coef, xm, ym = orig(X, Y)
                return loo, coef * 0.5, xm, ym

        else:

            def patched(*a, **k):
                out = orig(*a, **k)
                return out + 1.0 if isinstance(out, np.ndarray) else out

        monkeypatch.setattr(owner, name, patched)
        assert on(0, 4, [2, 3]) == off(0, 4, [2, 3])
        assert on._fitter._selected == off._fitter._selected
        assert len(on._resid_cache._d) == n

    @pytest.mark.parametrize(
        "target, crossfit",
        [("ci", "blocked"), ("ci", "full"), ("fitter", "blocked")],
    )
    def test_an_instance_shadowed_method_bypasses_the_cache(self, target, crossfit):
        """``_fit_residuals`` set on the CI-test instance, or a fitter method
        set on the fitter instance, after a first query: the next query sharing
        X | Z is fitted through the override, as on main. (Full cross-fitting
        does not use the fitter.)"""
        from causalts.ci_tests import create_ci_test

        data = self._data()
        kw = dict(crossfit=crossfit, regressors=("ridge",))
        on = create_ci_test("gcm", data, **kw)
        off = create_ci_test("gcm", data, resid_cache_mb=0, **kw)
        assert on(0, 1, [2, 3]) == off(0, 1, [2, 3])
        n = len(on._resid_cache._d)
        assert n
        used = {"n": 0}
        for ci in (on, off):
            if target == "ci":
                orig = ci._fit_residuals

                def neg(*a, _orig=orig, **k):
                    used["n"] += 1
                    return -_orig(*a, **k)

                ci._fit_residuals = neg
            else:
                orig = ci._fitter.residuals

                def neg(*a, _orig=orig, **k):
                    used["n"] += 1
                    return -_orig(*a, **k)

                ci._fitter.residuals = neg
        assert on(0, 4, [2, 3]) == off(0, 4, [2, 3])
        assert on._fitter._selected == off._fitter._selected
        assert len(on._resid_cache._d) == n  # bypassed, nothing new stored
        assert used["n"] > 0

    @pytest.mark.parametrize("crossfit", ["blocked", "full"])
    @pytest.mark.parametrize("strict", [False, True])
    def test_warnings_as_errors_refit_as_on_main(self, crossfit, strict, monkeypatch):
        """A fit that warns, cached under the default filters; then the same
        X | Z under ``simplefilter("error")``: the warning becomes an exception
        in the refit (mean fallback, or CIUntestableError when strict), as on
        main; back under the first filters, the first residual is reused. A hit
        does not repeat the warning itself."""
        import warnings

        from causalts.ci_tests import create_ci_test

        fits = self._warning_ridge(monkeypatch)
        data = self._data()
        kw = dict(crossfit=crossfit, regressors=("ridge",))
        on = create_ci_test("gcm", data, **kw)
        off = create_ci_test("gcm", data, resid_cache_mb=0, **kw)
        for ci in (on, off):
            ci.set_strict_untestable(strict)

        def run(ci, action, q):
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter(action)
                try:
                    out = ci(*q)
                except Exception as exc:  # noqa: BLE001 - compared below
                    out = type(exc)
            return out, ci._fitter._selected, len(seen) > 0

        steps = [("always", (0, 1, [2, 3])), ("error", (0, 4, [2, 3]))]
        steps += [("always", (0, 3, [2, 3]))]
        n_on = n_off = 0
        for action, q in steps:
            before = fits["n"]
            got = run(on, action, q)
            n_on += fits["n"] - before
            before = fits["n"]
            want = run(off, action, q)
            n_off += fits["n"] - before
            assert got[:2] == want[:2]
        assert on.pvalue_cache == off.pvalue_cache
        assert (on.n_tests, on.n_actual_tests) == (off.n_tests, off.n_actual_tests)
        assert 0 < n_on < n_off  # the warning Ridge ran; the third query reused X | Z

    @staticmethod
    def _warning_ridge(monkeypatch):
        """Make scikit-learn's ``Ridge.fit`` warn (patched inside scikit-learn,
        outside the code snapshot, so the residual cache stays on and only its
        warning-state key separates the fits); returns its fit counter."""
        import warnings

        from sklearn.linear_model import Ridge

        fits = {"n": 0}
        orig_fit = Ridge.fit

        def fit(self, X, y, sample_weight=None):
            fits["n"] += 1
            warnings.warn("ill-conditioned", UserWarning)
            return orig_fit(self, X, y, sample_weight)

        monkeypatch.setattr(Ridge, "fit", fit)
        return fits

    def _warning_pair(self, crossfit, strict):
        from causalts.ci_tests import create_ci_test

        kw = dict(crossfit=crossfit, regressors=("ridge",))
        on = create_ci_test("gcm", self._data(), **kw)
        off = create_ci_test("gcm", self._data(), resid_cache_mb=0, **kw)
        for ci in (on, off):
            ci.set_strict_untestable(strict)
        return on, off

    @staticmethod
    def _run_outcome(ci, q, setup):
        import warnings

        with warnings.catch_warnings():
            setup()
            try:
                out = ci(*q)
            except Exception as exc:  # noqa: BLE001 - compared below
                out = type(exc)
        return out, list(ci._fitter._selected)

    @pytest.mark.parametrize("crossfit", ["blocked", "full"])
    @pytest.mark.parametrize("strict", [False, True])
    def test_default_action_is_part_of_the_key(self, crossfit, strict, monkeypatch):
        """No filters at all and ``warnings.defaultaction`` "ignore", then
        "error" (``warnings.filters`` unchanged), on two queries sharing X | Z:
        the second refits and raises in the fit, as on main."""
        import warnings

        fits = self._warning_ridge(monkeypatch)
        on, off = self._warning_pair(crossfit, strict)

        def only_default(action):
            def setup():
                warnings.resetwarnings()
                monkeypatch.setattr(warnings, "defaultaction", action)

            return setup

        steps = [(only_default("ignore"), (0, 1, [2, 3]))]
        steps += [(only_default("error"), (0, 4, [2, 3]))]
        steps += [(only_default("ignore"), (0, 3, [2, 3]))]
        n_on = n_off = 0
        for setup, q in steps:
            before = fits["n"]
            got = self._run_outcome(on, q, setup)
            n_on += fits["n"] - before
            before = fits["n"]
            want = self._run_outcome(off, q, setup)
            n_off += fits["n"] - before
            assert got == want
        assert on.pvalue_cache == off.pvalue_cache
        assert n_off > 0 and n_on < n_off  # the patched learner ran; X | Z reused

    def test_warning_hooks_are_part_of_the_key(self, monkeypatch):
        """A ``showwarning`` that raises, installed between two queries sharing
        X | Z: the second refits, so the hook runs (and raises inside the fit),
        as on main."""
        import warnings

        fits = self._warning_ridge(monkeypatch)
        on, off = self._warning_pair("full", False)

        def raising(*a, **k):
            raise RuntimeError("hook")

        def plain():
            warnings.simplefilter("always")

        def hooked():
            warnings.simplefilter("always")
            warnings.showwarning = raising

        for setup, q in [(plain, (0, 1, [2, 3])), (hooked, (0, 4, [2, 3]))]:
            assert self._run_outcome(on, q, setup) == self._run_outcome(off, q, setup)
        assert on.pvalue_cache == off.pvalue_cache
        assert fits["n"] > 0

    @pytest.mark.parametrize("crossfit", ["blocked", "full"])
    @pytest.mark.parametrize("strict", [False, True])
    def test_numpy_error_modes_are_part_of_the_key(self, crossfit, strict):
        """X at 1e153 overflows in the blocked spline_select fit's leave-one-out
        errors: under ``errstate(all="ignore")`` the query passes, under
        ``all="raise"`` it raises (CIUntestableError when strict). Two queries
        sharing X | Z, the first under "ignore", the second under "raise": the
        second refits, as on main (p, stat, ``_selected``, exception status)."""
        from causalts.ci_tests import create_ci_test

        rng = np.random.default_rng(0)
        data = rng.standard_normal((150, 5))
        data[:, 1] += np.sin(data[:, 2])
        data[:, 0] *= 1e153
        on = create_ci_test("gcm", data, crossfit=crossfit)
        off = create_ci_test("gcm", data, crossfit=crossfit, resid_cache_mb=0)
        for ci in (on, off):
            ci.set_strict_untestable(strict)

        def run(ci, mode, q):
            with np.errstate(all=mode):
                try:
                    out = ci(*q)
                except Exception as exc:  # noqa: BLE001 - compared below
                    out = type(exc)
            return out, list(ci._fitter._selected)

        outs = []
        for mode, q in [("ignore", (0, 1, [2, 3])), ("raise", (0, 4, [2, 3]))]:
            got, want = run(on, mode, q), run(off, mode, q)
            assert got == want
            outs.append(want[0])
        if (
            strict and crossfit == "blocked"
        ):  # the gate is real: raises only under "raise"
            assert not isinstance(outs[0], type) and isinstance(outs[1], type)
        assert on.pvalue_cache == off.pvalue_cache
        assert (on.n_tests, on.n_actual_tests) == (off.n_tests, off.n_actual_tests)

    def test_numpy_error_callbacks_bypass_the_cache(self):
        from causalts.ci_tests import _residual_score as rs

        with np.errstate(over="call"):
            old = np.seterrcall(lambda *a: None)
            try:
                assert rs._runtime_signature() is None
            finally:
                np.seterrcall(old)
        with np.errstate(under="log"):
            assert rs._runtime_signature() is None
        assert rs._runtime_signature() is not None

    def test_context_aware_warnings_bypass_the_cache(self, monkeypatch):
        """Python 3.14's context-aware warnings keep filters out of
        ``warnings.filters``: the residual cache is not used at all."""
        import types

        from causalts.ci_tests import _residual_score as rs

        flags = types.SimpleNamespace(context_aware_warnings=True)
        monkeypatch.setattr(rs, "sys", types.SimpleNamespace(flags=flags))
        assert rs._runtime_signature() is None
        on, off = self._warning_pair("blocked", False)
        assert on(0, 1, [2, 3]) == off(0, 1, [2, 3])
        assert not on._resid_cache._d

    def test_real_thread_limits_and_sklearn_config_change_the_key(self):
        """With the real threadpoolctl: queries under threadpool_limits(1) then
        (2) give main's results, and the runtime signature follows the limits of
        every library threadpoolctl controls and sklearn's configuration. (On
        macOS with Accelerate, the BLAS is not among them and its results do not
        change with these limits; OpenMP is.)"""
        threadpoolctl = pytest.importorskip("threadpoolctl")
        import sklearn

        from causalts.ci_tests import _residual_score as rs
        from causalts.ci_tests import create_ci_test

        data = self._data()
        kw = dict(crossfit="full", regressors=("ridge",))
        on = create_ci_test("gcm", data, **kw)
        off = create_ci_test("gcm", data, resid_cache_mb=0, **kw)
        lim = threadpoolctl.threadpool_limits
        self._same_run(
            on,
            off,
            [
                (lambda: lim(limits=1), (0, 1, [2, 3])),
                (lambda: lim(limits=2), (0, 4, [2, 3])),
            ],
        )
        if rs.pool_signature():
            with lim(limits=1):
                one = rs._runtime_signature()
            with lim(limits=2):
                two = rs._runtime_signature()
            assert one != two
        base = rs._runtime_signature()
        flip = not sklearn.get_config()["assume_finite"]
        with sklearn.config_context(assume_finite=flip):
            assert rs._runtime_signature() != base
