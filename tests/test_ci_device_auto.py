# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""device="auto" for the torch CI tests (causalts.ci_tests._device).

CUDA is mocked: the decision logic runs against a fake test and a fake clock,
so these tests need no GPU. The real-CUDA check at the end is skipped without
one.
"""

import importlib
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from causalts.ci_tests import _device, create_ci_test, device_record, probe_device
from causalts.ci_tests._device import (
    maybe_probe,
    maybe_probe_batch,
    resolve_device,
    rng_device,
)
from causalts.ci_tests.cit_test import CIT_Base

# ── golden values: explicit device="cpu" must reproduce the base release ─────
# (p, stat) from causalts at d1e3b057c (before device="auto"), device="cpu",
# on _golden_data() and _QUERIES, and unchanged on the torch backend by the
# NumPy/torch array-backend shim (backend=). Bit-level float results depend on
# the BLAS and torch build, so the exact comparison runs only on the platform
# that produced them; elsewhere regenerate them from the base commit.
_GOLDEN_ENV = ("darwin", "arm64", "2.13.0")

_SPECS = [
    ("cmiknn", "causalts.ci_tests.cmiknn", "CMIknn", {"sig_samples": 100}),
    (
        "cmiknn_mixed",
        "causalts.ci_tests.cmiknn_mixed",
        "CMIknnMixed",
        {"discrete_cols": [5], "sig_samples": 100},
    ),
    ("dfcit", "causalts.ci_tests.dfcit", "DFCIT", {"n_perm": 100}),
    ("gcmi", "causalts.ci_tests.gcmi", "GCMI", {}),
    ("kci", "causalts.ci_tests.kci", "KCI", {}),
    ("kci_perm", "causalts.ci_tests.kci", "KCI", {"approx": "perm"}),
    ("linsig", "causalts.ci_tests.linsig", "LinSig", {"n_perm": 100}),
    ("parcorr", "causalts.ci_tests.parcorr", "ParCorr", {}),
    ("parcorr_ols", "causalts.ci_tests.parcorr", "ParCorr", {"method": "ols"}),
    ("rcot", "causalts.ci_tests.rcot", "RCoT", {}),
    ("rcot_perm", "causalts.ci_tests.rcot", "RCoT", {"approx": "perm"}),
    ("splitkci", "causalts.ci_tests.splitkci", "SplitKCI", {}),
]

_QUERIES = [(0, 1, []), (1, 2, [0]), (0, 3, [1, 2]), (2, 4, [0, 1, 3]), (5, 3, [0])]

# fmt: off
_GOLDEN = {
    "cmiknn": [(0.0, 0.4114704132080078), (0.0, 0.18813228607177734), (0.0, 0.06414556503295898), (0.8048780487804879, 0.01734447479248047), (0.6829268292682927, 0.011840343475341797)],
    "cmiknn_mixed": [(0.0, 0.4114704132080078), (0.0, 0.18813228607177734), (0.0, 0.06414556503295898), (0.8048780487804879, 0.01734447479248047), (0.41, 0.021897983137302734)],
    "dfcit": [(0.0, 0.010507948696613312), (0.0, 0.004897003062069416), (0.0, 0.0010047537507489324), (0.09, 0.0005972312646917999), (0.72, 0.0003347478050272912)],
    "gcmi": [(1.9608716795167694e-28, 0.38824793135813285), (1.5618066025484604e-17, 0.2320231261428707), (1.5462887232027928e-06, 0.0742395870492897), (0.33073545322799514, 0.0030615195492442564), (0.8720744622259272, 8.283900876931273e-05)],
    "kci": [(0.0, 926.4252319335938), (3.090697697771816e-10, 157.81234741210938), (0.002377596368797863, 32.45380783081055), (0.3037299404804934, 4.531691074371338), (0.9191374273022606, 10.446046829223633)],
    "kci_perm": [(0.0, 926.4252319335938), (0.0, 157.81234741210938), (0.19, 32.45380783081055), (1.0, 4.531691074371338), (1.0, 10.446046829223633)],
    "linsig": [(0.0, 201.89820861816406), (4.4087696937644694e-08, 14.549403190612793), (8.510410420381476e-06, 3.677966594696045), (0.288338970304193, 0.08531636744737625), (0.3241412411126888, 0.841749370098114)],
    "parcorr_batch": [(9.427565413399016e-31, 0.7549137942849192), (1.6068864991716945e-15, 0.5774741626820982), (8.39548884333867e-08, 0.41060194219239976), (0.204393984820042, 0.10183800850236252), (0.4313159575511516, -0.0628426659267534)],
    "parcorr": [(9.427565413399016e-31, 0.7549137942849192), (1.6068864991716945e-15, 0.5774741626820982), (8.39548884333867e-08, 0.4106019421923997), (0.20439398482004195, 0.10183800850236255), (0.4313159575511518, -0.06284266592675339)],
    "parcorr_ols_batch": [(9.42729776560834e-31, 0.754913866519928), (1.6068860545065524e-15, 0.5774741768836975), (8.395480347076987e-08, 0.41060197353363037), (0.20439400226654358, 0.10183800756931305), (0.4313159720878855, -0.06284266710281372)],
    "parcorr_ols": [(9.427375678140386e-31, 0.754913866519928), (1.6068833569383825e-15, 0.5774741768836975), (8.3954679726583e-08, 0.41060197353363037), (0.20439398898825997, 0.10183800756931305), (0.4313159489125534, -0.06284266710281372)],
    "rcot": [(5.68087747954138e-08, 7525.998246800664), (1.9326379718798137e-08, 832.4376771640232), (0.001926366639980026, 260.44031262904355), (0.46214586904377875, 46.56134937464362), (0.6950530889765147, 68.82220184430781)],
    "rcot_perm": [(0.0, 7525.998246800664), (0.0, 830.8751577120341), (0.0, 260.43051099310225), (0.41500000000000004, 46.56134758191464), (0.71, 69.59529628661383)],
    "splitkci": [(2.317130800711263e-24, 0.03644326329231262), (1.5881110034775256e-05, 0.01293964870274067), (0.11152830596756508, 0.005842987913638353), (0.2299650514811558, 0.004216390196233988), (0.9787357584350181, 0.0007489433628506958)],
}
# fmt: on


def _golden_data(T=160, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(T)
    x1 = 0.8 * x0 + 0.6 * rng.standard_normal(T)
    x2 = np.tanh(x1) + 0.5 * rng.standard_normal(T)
    x3 = 0.5 * x0 - 0.4 * x2 + 0.7 * rng.standard_normal(T)
    x4 = rng.standard_normal(T)
    x5 = rng.integers(0, 3, T).astype(float)
    return np.column_stack([x0, x1, x2, x3, x4, x5])


def _cls(mod, name):
    try:
        return getattr(importlib.import_module(mod), name)
    except ImportError:  # a test module absent from this distribution
        pytest.skip(f"{mod} not available")


def _run(cls, kw, device, batch=False, T=160):
    ci = cls(_golden_data(T), device=device, **kw)
    if batch:
        out = ci.batch_test([(X, Y, list(Z)) for X, Y, Z in _QUERIES])
    else:
        out = [ci(X, Y, list(Z)) for X, Y, Z in _QUERIES]
    return [(float(p), float(s)) for p, s in out], ci


def _golden_cases():
    for name, mod, cls_name, kw in _SPECS:
        yield pytest.param(name, mod, cls_name, kw, False, id=name)
        if cls_name == "ParCorr":
            yield pytest.param(name, mod, cls_name, kw, True, id=name + "_batch")


def _explicit_cpu_results():
    """(p, stat) of every golden case under device="cpu", keyed like _GOLDEN."""
    out = {}
    for name, mod, cls_name, kw in _SPECS:
        try:
            cls = getattr(importlib.import_module(mod), cls_name)
        except ImportError:
            continue
        out[name] = _run(cls, kw, "cpu")[0]
        if cls_name == "ParCorr":
            out[name + "_batch"] = _run(cls, kw, "cpu", batch=True)[0]
    return out


@pytest.fixture(scope="module")
def fresh_cpu_results():
    """The golden cases computed in a fresh interpreter.

    Process state left by earlier tests in a full run moves float32 results
    (ParCorr's OLS lstsq) in the last bits, for the base release as much as
    for this one, so the exact comparison runs where no other test has run.
    """
    import causalts

    # the causalts this run imported, ahead of any other install
    root = os.path.dirname(os.path.dirname(os.path.abspath(causalts.__file__)))
    env = dict(os.environ, PYTHONPATH=root)
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]);"
        "import test_ci_device_auto as t;"
        "print(json.dumps(t._explicit_cpu_results()))"
    )
    # No -P (Python 3.11+): run from an empty directory so nothing shadows root.
    with tempfile.TemporaryDirectory() as cwd:
        res = subprocess.run(
            [sys.executable, "-c", code, os.path.dirname(os.path.abspath(__file__))],
            capture_output=True,
            text=True,
            env=env,
            cwd=cwd,
        )
    assert res.returncode == 0, res.stderr[-3000:]
    data = json.loads(res.stdout.strip().splitlines()[-1])
    return {k: [tuple(r) for r in v] for k, v in data.items()}


@pytest.mark.parametrize("name,mod,cls_name,kw,batch", list(_golden_cases()))
def test_explicit_cpu_matches_base_release(
    fresh_cpu_results, name, mod, cls_name, kw, batch
):
    env = (sys.platform, platform.machine(), torch.__version__.split("+")[0])
    if env != _GOLDEN_ENV:
        pytest.skip(f"golden values are for {_GOLDEN_ENV}, running on {env}")
    _cls(mod, cls_name)  # skip when the module is absent
    key = name + ("_batch" if batch else "")
    assert fresh_cpu_results[key] == _GOLDEN[key]


@pytest.mark.parametrize("name,mod,cls_name,kw,batch", list(_golden_cases()))
def test_auto_without_cuda_equals_cpu(monkeypatch, name, mod, cls_name, kw, batch):
    """No CUDA: auto is CPU with no probe, and its draws are the CPU draws."""
    monkeypatch.setattr(_device, "_cuda_available", lambda: False)
    monkeypatch.setattr(_device, "_run_probe", _fail)
    cls = _cls(mod, cls_name)
    want, _ = _run(cls, kw, "cpu", batch)
    got, ci = _run(cls, kw, "auto", batch)
    if name == "parcorr_ols":
        from tests._lstsq_probe import lstsq_rtol

        # Exact where torch's CPU lstsq repeats itself; where it does not, 200
        # calls moved rho by 2.4e-7 and p by 8.2e-6 (relative, at p ~ 1e-30).
        got, want = np.array(got), np.array(want)
        np.testing.assert_allclose(got[:, 1], want[:, 1], rtol=lstsq_rtol(2e-6))
        np.testing.assert_allclose(got[:, 0], want[:, 0], rtol=lstsq_rtol(1e-4))
    else:
        assert got == want
    assert str(ci.device) == "cpu"
    assert ci.device_probe == {"chose": "cpu", "reason": "no_cuda"}
    assert rng_device(ci) == "cpu"


def _fail(*a, **k):
    raise AssertionError("probe must not run")


# ── decision logic on a fake test and a fake clock ───────────────────────────
class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def __deepcopy__(self, memo):  # one clock, also for copied tests
        return self


class FakeCIT(CIT_Base):
    """A CI test whose call costs ``cost[device](k)`` fake seconds."""

    computed = []  # (device, query) of every computed (non-cached) call

    def __init__(self, data, device=None, cost=None, clock=None, **kwargs):
        device = resolve_device(self, device, locals())
        super().__init__(data, method="fake", **kwargs)
        self.device = device or "cpu"
        self.cost = cost
        self.clock = clock

    def __call__(self, X, Y, condition_set=None):
        maybe_probe(self, X, Y, condition_set)
        Z = list(condition_set or [])
        key = (X, Y, tuple(Z))
        if key in self.pvalue_cache:
            return self.pvalue_cache[key]
        if self.clock is not None:
            self.clock.t += self.cost[str(self.device)](len(Z))
        FakeCIT.computed.append((str(self.device), key))
        self.pvalue_cache[key] = (0.5, 0.0)
        return 0.5, 0.0

    def batch_test(self, tests):
        maybe_probe_batch(self, tests)
        return [self(X, Y, Z) for X, Y, Z in tests]


@pytest.fixture
def fake_cuda(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    monkeypatch.setattr(_device, "_sync", lambda dev: None)
    monkeypatch.setattr(_device, "_timer", clock)
    monkeypatch.setattr(_device, "PROBE_BUDGET_S", 1e9)  # fake seconds
    FakeCIT.computed = []
    return clock


def _data(T=500, d=8, seed=1):
    return np.random.default_rng(seed).standard_normal((T, d))


def _fake(clock, cpu, cuda, **kw):
    return FakeCIT(
        _data(**kw), device="auto", clock=clock, cost={"cpu": cpu, "cuda": cuda}
    )


def test_auto_picks_cuda_when_faster(fake_cuda):
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    assert ci.device == "cpu" and ci.device_probe is None  # not probed yet
    ci(0, 1, [2])
    rec = ci.device_probe
    assert rec["chose"] == "cuda" and rec["reason"] == "faster"
    assert ci.device == "cuda"
    assert sorted(rec["by_k"]) == [0, 1, 3, 6]  # the real query's |Z| too
    assert rec["cpu"] == pytest.approx(4.0) and rec["cuda"] == pytest.approx(0.8)
    assert device_record(ci) == {"device": "cuda", "device_probe": rec, "backend": None}


def test_auto_near_tie_goes_to_cuda_by_default(fake_cuda):
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.95)  # CUDA 5% faster
    ci(0, 1)
    assert ci.device_probe["chose"] == "cuda" and ci.device == "cuda"


def test_auto_near_tie_stays_on_cpu_with_a_margin(fake_cuda, monkeypatch):
    monkeypatch.setattr(_device, "PROBE_MARGIN", 0.2)
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.85)  # 15% faster < 20%
    ci(0, 1)
    assert ci.device_probe["chose"] == "cpu"
    assert ci.device_probe["reason"] == "within_margin"
    assert ci.device == "cpu"
    ci2 = _fake(fake_cuda, lambda k: 1.0, lambda k: 1.5)
    ci2(0, 1)
    assert ci2.device_probe["reason"] == "cpu_faster"


def test_auto_discards_warmup(fake_cuda):
    """A huge first CUDA call (context init) must not count."""
    first = {"done": False}

    def cuda_cost(k):
        if not first["done"]:
            first["done"] = True
            return 1000.0
        return 0.1

    ci = _fake(fake_cuda, lambda k: 1.0, cuda_cost)
    ci(0, 1)
    assert ci.device_probe["chose"] == "cuda"


def test_probe_never_hits_the_cache(fake_cuda):
    """Every probe call computes: warmup and timed calls bypass the cache."""
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    ci(0, 1)
    rec = ci.device_probe
    n_sizes = len(rec["by_k"])
    per_dev = n_sizes * (1 + _device.PROBE_REPEATS)  # warmup + timed
    probe_calls = FakeCIT.computed[: 2 * per_dev]
    assert sum(d == "cpu" for d, _ in probe_calls) == per_dev
    assert sum(d == "cuda" for d, _ in probe_calls) == per_dev
    assert rec["n_timed"] == {"cpu": 9, "cuda": 9}
    # the timed calls of a size use queries other than its warmup query
    groups = _device._probe_queries(8, (0, 1, None), (0, 3, 6), 4)
    for qs in groups.values():
        assert len(set(map(repr, qs))) == len(qs) >= 2


class WarningFakeCIT(FakeCIT):
    def __call__(self, X, Y, condition_set=None):
        maybe_probe(self, X, Y, condition_set)
        warnings.warn("from the test", UserWarning, stacklevel=2)
        return 0.5, 0.0


def test_warnings_point_at_the_caller_and_probe_is_quiet(fake_cuda):
    """The hooks add no stack frame (stacklevel still reaches the caller), and
    the probe's clones do not warn on the user's behalf."""
    ci = WarningFakeCIT(
        _data(),
        device="auto",
        clock=fake_cuda,
        cost={"cpu": lambda k: 1.0, "cuda": lambda k: 0.2},
    )
    with pytest.warns(UserWarning, match="from the test") as record:
        ci(0, 1)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert ci.device_probe is not None  # the probe ran (its warnings were muted)
    assert ci._device_ctor[0] is WarningFakeCIT  # clones of the subclass


def test_probe_runs_once_per_instance(fake_cuda, monkeypatch):
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    ci(0, 1)
    rec = ci.device_probe
    monkeypatch.setattr(_device, "_run_probe", _fail)
    ci(1, 2, [3])
    ci(2, 3)
    assert ci.device_probe is rec


def test_probe_leaves_instance_state_alone(fake_cuda):
    """The probe times clones: the instance's cache and RNG are untouched."""
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    state = ci.random_state.bit_generator.state
    ci(0, 1)
    assert list(ci.pvalue_cache) == [(0, 1, ())]
    assert ci.random_state.bit_generator.state == state


def test_probe_budget(fake_cuda, monkeypatch):
    monkeypatch.setattr(_device, "PROBE_BUDGET_S", 3.5)
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    ci(0, 1)
    rec = ci.device_probe
    # warmups end at 1.2 s, two timed pairs at k=0 end at 3.6 s > budget:
    # the probe stops with only size 0 measured
    assert list(rec["by_k"]) == [0]
    assert rec["chose"] == "cuda"

    # Calls so slow that the warmups alone exceed the budget (CMIknn at large T):
    # decide on the warmup times instead of defaulting to CPU.
    monkeypatch.setattr(_device, "PROBE_BUDGET_S", 0.5)
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    ci(0, 1)
    rec = ci.device_probe
    assert rec["chose"] == "cuda" and rec["reason"] == "faster_warmup"
    assert rec["by_k"] == {} and list(rec["by_k_warmup"]) == [0]
    assert rec["n_timed"] == {"cpu": 0, "cuda": 0}
    monkeypatch.setattr(_device, "PROBE_MARGIN", 0.2)
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.9)  # within the margin
    ci(0, 1)
    assert ci.device_probe["chose"] == "cpu"
    assert ci.device_probe["reason"] == "within_margin_warmup"


def test_probe_budget_no_pair_stays_on_cpu(fake_cuda, monkeypatch):
    """If even the warmups give no CPU/CUDA pair (CUDA fails), stay on CPU."""
    monkeypatch.setattr(_device, "PROBE_BUDGET_S", 0.5)

    def cuda_cost(k):
        raise RuntimeError("CUDA error")

    ci = _fake(fake_cuda, lambda k: 1.0, cuda_cost)
    ci(0, 1)
    assert ci.device_probe["chose"] == "cpu"
    assert ci.device_probe["reason"] == "budget"


def test_small_T_skips_probe(fake_cuda):
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.01, T=_device.AUTO_MIN_T - 1)
    ci(0, 1)
    assert ci.device_probe["chose"] == "cpu"
    assert ci.device_probe["reason"].startswith("T<")
    assert FakeCIT.computed == [("cpu", (0, 1, ()))]  # only the real call


def test_no_cuda_resolves_at_construction(monkeypatch):
    monkeypatch.setattr(_device, "_cuda_available", lambda: False)
    monkeypatch.setattr(_device, "_run_probe", _fail)
    ci = FakeCIT(_data(), device="auto")
    assert ci.device == "cpu"
    assert ci.device_probe == {"chose": "cpu", "reason": "no_cuda"}
    assert not ci._device_pending
    ci(0, 1)


def test_explicit_device_untouched(fake_cuda, monkeypatch):
    monkeypatch.setattr(_device, "_run_probe", _fail)
    for dev in ("cpu", None):
        ci = FakeCIT(_data(), device=dev)
        ci(0, 1)
        assert ci.device == "cpu" and ci.device_probe is None
        assert not ci._device_auto


class ThresholdFakeCIT(FakeCIT):
    """A fake test whose ``device=None`` moves to CUDA from 300 rows."""

    _cuda_min_T = 300


class CpuOnlyFakeCIT(FakeCIT):
    _cuda_min_T = None


def test_default_device_moves_to_cuda_from_threshold(fake_cuda, monkeypatch):
    monkeypatch.setattr(_device, "_run_probe", _fail)
    ci = ThresholdFakeCIT(_data(T=300))
    assert ci.device == "cpu" and ci.device_probe is None  # rows not known yet
    ci(0, 1)
    assert ci.device == "cuda"
    assert ci.device_probe == {"chose": "cuda", "reason": "T>=300", "T": 300}
    assert FakeCIT.computed == [("cuda", (0, 1, ()))]
    assert device_record(ci)["device"] == "cuda"


def test_default_device_below_threshold_stays_open(fake_cuda, monkeypatch):
    monkeypatch.setattr(_device, "_run_probe", _fail)
    ci = ThresholdFakeCIT(_data(T=299))
    ci(0, 1)
    assert ci.device == "cpu" and ci.device_probe["reason"] == "T<300"
    ci.data = _data(T=400)  # e.g. a discovery run replacing a placeholder
    ci(0, 2)
    assert ci.device == "cuda" and ci.device_probe["reason"] == "T>=300"


def test_default_device_placeholder_data_then_real_data(fake_cuda, monkeypatch):
    """Discovery builds the test on a placeholder and sets the data later."""
    monkeypatch.setattr(_device, "_run_probe", _fail)
    ci = ThresholdFakeCIT(np.zeros((2, 2)))
    ci.data = _data(T=500)
    ci(0, 1)
    assert ci.device == "cuda"


def test_default_device_failed_move_falls_back_to_cpu(fake_cuda, monkeypatch):
    """A CUDA failure moving the data (e.g. out of memory) leaves a CPU test."""
    monkeypatch.setattr(_device, "_run_probe", _fail)

    def move(ci, dev):
        ci.device = dev
        if dev == "cuda":
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(_device, "_move", move)
    ci = ThresholdFakeCIT(_data(T=500))
    ci(0, 1)
    assert ci.device == "cpu"
    assert ci.device_probe["chose"] == "cpu"
    assert ci.device_probe["reason"].startswith("setup_error: RuntimeError")
    assert not ci._device_pending
    assert FakeCIT.computed == [("cpu", (0, 1, ()))]


def test_default_device_draws_on_cpu_before_and_after_the_move(fake_cuda, monkeypatch):
    """Seeded draws must not depend on whether the move to CUDA has happened."""
    monkeypatch.setattr(_device, "_run_probe", _fail)
    ci = ThresholdFakeCIT(_data(T=299))
    ci(0, 1)
    assert ci.device == "cpu" and rng_device(ci) == "cpu"
    ci.data = _data(T=400)
    ci(0, 2)
    assert ci.device == "cuda" and rng_device(ci) == "cpu"
    # explicit devices keep drawing on their own device
    assert rng_device(ThresholdFakeCIT(_data(), device="cuda")) == "cuda"
    assert rng_device(CpuOnlyFakeCIT(_data())) == "cpu"


class HashKeyFakeCIT(ThresholdFakeCIT):
    """Caches under ``(_get_array_hash, param_hash)``, as the torch tests do."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.param_hash = "fake-p1"
        self._base_seed = 7

    def __call__(self, X, Y, condition_set=None):
        key = (self._get_array_hash(X, Y, condition_set), self.param_hash)
        if key in self.pvalue_cache:
            return self.pvalue_cache[key]
        maybe_probe(self, X, Y, condition_set)  # a no-op: the key settled it
        FakeCIT.computed.append((str(self.device), key))
        self.pvalue_cache[key] = (0.5, 0.0)
        return 0.5, 0.0


def test_cache_key_names_the_cuda_device_but_seeds_do_not(fake_cuda, monkeypatch):
    monkeypatch.setattr(_device, "_run_probe", _fail)
    cpu = HashKeyFakeCIT(_data(T=299))
    gpu = HashKeyFakeCIT(_data(T=299), device="cuda")
    assert cpu.device == "cpu" and cpu.param_hash == "fake-p1"
    assert gpu.param_hash == "fake-p1_cuda"
    # the query hash seeds per-test draws: the same on both devices
    k_cpu, k_gpu = cpu._get_array_hash(0, 1, [2]), gpu._get_array_hash(0, 1, [2])
    assert k_cpu == k_gpu
    assert cpu._test_seed(k_cpu) == gpu._test_seed(k_gpu)


def test_pending_device_is_settled_before_the_cache_lookup(fake_cuda, monkeypatch):
    """A CPU-computed entry must not answer a query the test runs on CUDA."""
    monkeypatch.setattr(_device, "_run_probe", _fail)
    ci = HashKeyFakeCIT(_data(T=500))
    assert ci.param_hash == "fake-p1"  # CPU until the first query
    h = ci._get_array_hash(0, 1, [])  # settles the choice: CUDA
    assert ci.device == "cuda" and ci.param_hash == "fake-p1_cuda"
    ci.pvalue_cache[(h, "fake-p1")] = (0.01, 9.9)  # a CPU entry
    assert ci(0, 1) == (0.5, 0.0)  # computed on CUDA, not the CPU entry
    assert FakeCIT.computed[-1][0] == "cuda"


def test_cpu_cache_keys_unchanged(monkeypatch):
    """Without CUDA the keys are as before, so existing caches stay valid."""
    monkeypatch.setattr(_device, "_cuda_available", lambda: False)
    ci = HashKeyFakeCIT(_data(T=500))
    ci(0, 1, [2])
    assert ci.param_hash == ci.__dict__["_param_hash_base"] == "fake-p1"


def test_param_hash_append_on_cuda_tags_once(fake_cuda):
    """``param_hash += s`` (as KCI and LinSig build it) on a CUDA test
    stores the untagged value; the tag is added once, on read."""
    ci = HashKeyFakeCIT(_data(T=50), device="cuda")
    ci.param_hash += "-seed7"
    ci.param_hash += ""
    assert ci.__dict__["_param_hash_base"] == "fake-p1-seed7"
    assert ci.param_hash == "fake-p1-seed7_cuda"


def test_cache_device_tag_names_each_device_type():
    tag = _device.cache_device_tag
    for dev, want in (
        (None, ""),
        ("cpu", ""),
        ("cpu:0", ""),
        ("cuda", "_cuda"),
        ("cuda:1", "_cuda"),
        ("mps", "_mps"),
    ):
        ci = HashKeyFakeCIT.__new__(HashKeyFakeCIT)
        ci.device = dev
        assert tag(ci) == want, dev


def test_param_hash_survives_old_pickles():
    ci = HashKeyFakeCIT(_data(T=50))
    state = dict(ci.__dict__)
    state["param_hash"] = state.pop("_param_hash_base")  # as pickled before
    old = HashKeyFakeCIT.__new__(HashKeyFakeCIT)
    old.__dict__.update(state)
    assert old.param_hash == "fake-p1"


def test_default_device_cpu_only_test_never_moves(fake_cuda, monkeypatch):
    monkeypatch.setattr(_device, "_run_probe", _fail)
    ci = CpuOnlyFakeCIT(_data(T=5000))
    ci(0, 1)
    assert ci.device == "cpu" and ci.device_probe is None
    assert not ci.__dict__.get("_device_pending", False)


def test_default_device_without_cuda_is_cpu(monkeypatch):
    monkeypatch.setattr(_device, "_cuda_available", lambda: False)
    monkeypatch.setattr(_device, "_run_probe", _fail)
    ci = ThresholdFakeCIT(_data(T=5000))
    ci(0, 1)
    assert ci.device == "cpu" and ci.device_probe is None


def test_default_device_numpy_backend_is_cpu(fake_cuda, monkeypatch):
    monkeypatch.setattr(_device, "_run_probe", _fail)
    monkeypatch.setattr(_device, "_cuda_available", _fail)  # would import torch
    ci = ThresholdFakeCIT(_data(T=5000), backend="numpy")
    ci(0, 1)
    assert ci.device == "cpu"
    assert not ci.__dict__.get("_device_pending", False)


@pytest.mark.parametrize(
    "mod,cls_name,min_T",
    [
        ("causalts.ci_tests.parcorr", "ParCorr", None),
        ("causalts.ci_tests.gcmi", "GCMI", None),
        ("causalts.ci_tests.linsig", "LinSig", None),
        ("causalts.ci_tests.rcot", "RCoT", None),
        ("causalts.ci_tests.dfcit", "DFCIT", 0),
        ("causalts.ci_tests.kci", "KCI", 500),
        ("causalts.ci_tests.splitkci", "SplitKCI", 500),
        ("causalts.ci_tests.cmiknn", "CMIknn", 750),
        ("causalts.ci_tests.cmiknn_mixed", "CMIknnMixed", 750),
    ],
)
def test_default_device_thresholds(mod, cls_name, min_T):
    assert _cls(mod, cls_name)._cuda_min_T == min_T


def test_gcmi_default_device_is_never_mps(monkeypatch):
    monkeypatch.setattr(_device, "_cuda_available", lambda: False)
    ci = _cls("causalts.ci_tests.gcmi", "GCMI")(_golden_data())
    assert str(ci.device) == "cpu"


def test_cuda_failure_falls_back_to_cpu(fake_cuda):
    """CUDA errors during setup or in every call: stay on CPU."""

    def boom(k):
        raise RuntimeError("CUDA error")

    ci = _fake(fake_cuda, lambda k: 1.0, boom)
    ci(0, 1)
    assert ci.device_probe["chose"] == "cpu"
    assert ci.device_probe["reason"] == "no_timings"
    assert ci.device_probe["errors"]["cuda"] > 0


def test_partial_cuda_failure_stays_on_cpu(fake_cuda):
    """CUDA faster where it runs but failing at larger |Z| (e.g. out of
    memory): stay on CPU rather than move and hit the failure on real calls."""

    def cuda_cost(k):
        if k >= 3:
            raise RuntimeError("CUDA out of memory")
        return 0.1

    ci = _fake(fake_cuda, lambda k: 1.0, cuda_cost)
    ci(0, 1, [2, 3, 4])
    rec = ci.device_probe
    assert rec["chose"] == "cpu" and rec["reason"] == "cuda_errors"
    assert ci.device == "cpu"
    assert rec["errors"]["cuda"] > rec["errors"]["cpu"] == 0


def test_cuda_failures_matched_by_query_not_count(fake_cuda):
    """CPU fails |Z|=3, CUDA fails |Z|=0 (the real query): equal error counts
    must not cancel out; CUDA failed a query CPU ran, so stay on CPU."""

    def cpu_cost(k):
        if k == 3:
            raise RuntimeError("cpu-only failure")
        return 1.0

    def cuda_cost(k):
        if k == 0:
            raise RuntimeError("CUDA error")
        return 0.1

    ci = _fake(fake_cuda, cpu_cost, cuda_cost)
    ci(0, 1)
    rec = ci.device_probe
    assert rec["errors"]["cpu"] == rec["errors"]["cuda"] > 0
    assert rec["chose"] == "cpu" and rec["reason"] == "cuda_errors"


def test_batch_probe_uses_batch_test(fake_cuda):
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.1)
    tests = [(i, i + 1, [i + 2]) for i in range(5)]
    ci.batch_test(tests)
    rec = ci.device_probe
    assert list(rec["by_k"]) == ["batch"]
    assert rec["chose"] == "cuda"
    assert rec["cpu"] == pytest.approx(5.0)  # one timed batch of 5 tests


def test_probe_device_helper(fake_cuda):
    data = _data()
    dev, rec = probe_device(
        FakeCIT,
        data,
        device="ignored",
        clock=fake_cuda,
        cost={"cpu": lambda k: 1.0, "cuda": lambda k: 0.2},
        return_record=True,
    )
    assert dev == "cuda" and rec["chose"] == "cuda"
    near = probe_device(
        FakeCIT,
        data,
        clock=fake_cuda,
        cost={"cpu": lambda k: 1.0, "cuda": lambda k: 0.9},
        margin=0.2,
    )
    assert near == "cpu"


def test_probe_device_without_cuda_by_name(monkeypatch):
    monkeypatch.setattr(_device, "_cuda_available", lambda: False)
    assert probe_device("kci", _data()) == "cpu"


def test_probe_queries_respect_column_count():
    groups = _device._probe_queries(4, (0, 1, [2]), (0, 3, 6), 4)
    assert sorted(groups) == [0, 1]  # |Z|=3 needs 5 columns, |Z|=6 needs 8
    assert groups[1][0] == (0, 1, [2])  # the real query comes first


def test_probe_queries_with_array_variables():
    """A multivariate query (X an array of columns) must not crash the
    de-duplication, and is still the first query of its size."""
    X = np.array([0, 1])
    groups = _device._probe_queries(8, (X, 2, None), (0, 3), 4)
    assert groups[0][0][0] is X and len(groups[0]) == 4
    # the same query given as an array is not added twice
    groups = _device._probe_queries(8, (np.array([0]), 1, []), (0,), 4)
    assert len(groups[0]) == 4
    assert sum(_device_key_is(q, (0, 1, ())) for q in groups[0]) == 1


def test_probe_queries_real_size_first():
    groups = _device._probe_queries(8, (0, 1, [2]), (0, 3, 6), 4)
    assert list(groups) == [1, 0, 3, 6]
    assert list(_device._probe_queries(8, None, (6, 0, 3), 4)) == [0, 3, 6]


def test_budget_spent_on_first_warmup_still_checks_the_real_query(
    fake_cuda, monkeypatch
):
    """A slow first warmup ends the probe; it must have been the real
    (conditional) query, which CUDA fails here, so the test stays on CPU."""
    monkeypatch.setattr(_device, "PROBE_BUDGET_S", 5.0)

    def cuda_cost(k):
        if k >= 1:
            raise RuntimeError("CUDA out of memory")
        return 0.1

    ci = _fake(fake_cuda, lambda k: 6.0, cuda_cost)
    ci(0, 1, [2])
    assert ci.device_probe["chose"] == "cpu"
    assert ci.device_probe["errors"]["cuda"] == 1


def test_first_warmup_runs_after_slow_setup(fake_cuda, monkeypatch):
    """Setup that alone exceeds the budget still gets one call per device."""
    monkeypatch.setattr(_device, "PROBE_BUDGET_S", -1.0)
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    ci(0, 1)
    rec = ci.device_probe
    assert rec["chose"] == "cuda" and rec["reason"] == "faster_warmup"


class RngFakeCIT(FakeCIT):
    rng_devices = []

    def __call__(self, X, Y, condition_set=None):
        maybe_probe(self, X, Y, condition_set)
        RngFakeCIT.rng_devices.append((str(self.device), rng_device(self)))
        return super().__call__(X, Y, condition_set)


def test_probe_copies_draw_on_cpu_like_the_auto_instance(fake_cuda):
    """Under auto the probe's CUDA copy draws on CPU (as the moved instance
    will), so the timing includes the draw and transfer."""
    RngFakeCIT.rng_devices = []
    ci = RngFakeCIT(
        _data(),
        device="auto",
        clock=fake_cuda,
        cost={"cpu": lambda k: 1.0, "cuda": lambda k: 0.2},
    )
    ci(0, 1)
    assert ci.device == "cuda"
    assert set(RngFakeCIT.rng_devices) == {("cpu", "cpu"), ("cuda", "cpu")}


class DrawFakeCIT(FakeCIT):
    """Draws from ``self.random_state`` on every computed call."""

    def __call__(self, X, Y, condition_set=None):
        maybe_probe(self, X, Y, condition_set)
        self.random_state.random()
        return super().__call__(X, Y, condition_set)


def test_probe_does_not_advance_a_generator_seed(fake_cuda):
    """seed=np.random.Generator is kept by reference (default_rng returns it):
    the probe's copies must draw from their own copies of it."""
    gen = np.random.default_rng(7)
    ci = DrawFakeCIT(
        _data(),
        device="auto",
        clock=fake_cuda,
        cost={"cpu": lambda k: 1.0, "cuda": lambda k: 1.5},  # stays on CPU
        seed=gen,
    )
    assert ci.random_state is gen
    before = gen.bit_generator.state
    ci(0, 1)
    assert ci.device == "cpu" and ci.device_probe["n_timed"]["cpu"] > 0
    expected = np.random.default_rng(7)
    expected.random()  # only the instance's own call drew
    assert gen.bit_generator.state == expected.bit_generator.state != before


class GlobalDrawFakeCIT(FakeCIT):
    """Draws from the global torch and NumPy RNGs (as seed=None helpers do)."""

    def __call__(self, X, Y, condition_set=None):
        maybe_probe(self, X, Y, condition_set)
        torch.rand(1)
        np.random.random()
        return super().__call__(X, Y, condition_set)


def test_probe_leaves_global_rngs_alone(fake_cuda):
    torch.manual_seed(11)
    np.random.seed(11)
    ci = GlobalDrawFakeCIT(
        _data(),
        device="auto",
        clock=fake_cuda,
        cost={"cpu": lambda k: 1.0, "cuda": lambda k: 0.85},
    )
    ci(0, 1)
    assert ci.device_probe["n_timed"]["cpu"] > 0
    got = (torch.rand(1).item(), np.random.random())
    torch.manual_seed(11)
    np.random.seed(11)
    torch.rand(1), np.random.random()  # the instance's own call only
    assert got == (torch.rand(1).item(), np.random.random())


def test_probe_device_leaves_global_rngs_alone(fake_cuda):
    torch.manual_seed(5)
    np.random.seed(5)
    probe_device(
        GlobalDrawFakeCIT,
        _data(),
        clock=fake_cuda,
        cost={"cpu": lambda k: 1.0, "cuda": lambda k: 0.2},
    )
    got = (torch.rand(1).item(), np.random.random())
    torch.manual_seed(5)
    np.random.seed(5)
    assert got == (torch.rand(1).item(), np.random.random())


def test_unreadable_cuda_rng_state_does_not_break_auto(fake_cuda, monkeypatch):
    """CUDA detectable but failing to initialise: reading its RNG state raises.
    auto still works (here the probe's own setup succeeds on the fakes)."""

    def broken():
        raise RuntimeError("CUDA driver initialization failed")

    monkeypatch.setattr(torch.cuda, "get_rng_state_all", broken)
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    ci(0, 1)
    assert ci.device_probe["chose"] == "cuda"
    small = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2, T=_device.AUTO_MIN_T - 1)
    small(0, 1)
    assert small.device_probe["reason"].startswith("T<")


def test_medians_use_completed_pairs_only(fake_cuda, monkeypatch):
    """Budget ends between the two calls of a pair: CPU [0.01, 0.5, 1.0] vs
    CUDA [0.014, 0.7]. CUDA is 40% slower on every query; comparing unmatched
    medians (0.5 vs 0.357) would pick it."""
    monkeypatch.setattr(_device, "PROBE_BUDGET_S", 2.0)
    # warmup, timed calls, then the instance's own call
    seqs = {"cpu": iter([0.0, 0.01, 0.5, 1.0, 0.0]), "cuda": iter([0.0, 0.014, 0.7])}
    ci = _fake(
        fake_cuda,
        lambda k: next(seqs["cpu"]),
        lambda k: next(seqs["cuda"]),
        d=2,  # one conditioning-set size only
    )
    ci(0, 1)
    rec = ci.device_probe
    assert rec["n_timed"] == {"cpu": 3, "cuda": 2}
    assert rec["by_k"][0] == {"cpu": pytest.approx(0.255), "cuda": pytest.approx(0.357)}
    assert rec["chose"] == "cpu"


class MixedFakeCIT(FakeCIT):
    """Takes ``discrete_cols`` like CMIknnMixed; records each copy's."""

    seen = []

    def __init__(
        self, data, discrete_cols, device=None, cost=None, clock=None, **kwargs
    ):
        device = resolve_device(self, device, locals())
        super().__init__(data, device=device, cost=cost, clock=clock, **kwargs)
        self.discrete_cols = list(discrete_cols)
        MixedFakeCIT.seen.append(self.discrete_cols)


def test_probe_replays_live_discrete_cols(fake_cuda):
    """CDNOTS re-points discrete_cols at the embedded columns after
    construction; the probe's copies must use the live mapping."""
    MixedFakeCIT.seen = []
    ci = MixedFakeCIT(
        _data(),
        [1],
        device="auto",
        clock=fake_cuda,
        cost={"cpu": lambda k: 1.0, "cuda": lambda k: 0.2},
    )
    ci.discrete_cols = [1, 5]
    ci(0, 2)
    assert MixedFakeCIT.seen == [[1], [1, 5], [1, 5]], ci.device_probe


def test_deep_copies_share_one_probe(fake_cuda, monkeypatch):
    """MIPooledCIT deep-copies the test once per imputation before any call:
    the copies probe once between them and all use the chosen device."""
    import copy

    runs = []
    real = _device._run_probe

    def counting(*a, **k):
        runs.append(1)
        return real(*a, **k)

    monkeypatch.setattr(_device, "_run_probe", counting)
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    copies = [copy.deepcopy(ci) for _ in range(3)]
    for c in copies:
        c(0, 1)
    assert len(runs) == 1
    assert [c.device for c in copies] == ["cuda"] * 3
    assert all(c.device_probe is copies[0].device_probe for c in copies)
    ci(0, 1)  # the template adopts it too
    assert len(runs) == 1 and ci.device == "cuda"


def test_small_data_leaves_probe_pending(fake_cuda):
    """StratifiedCIT runs the inner test on one stratum's rows: fewer than
    AUTO_MIN_T rows must not lock in CPU for later full-data calls."""
    ci = _fake(fake_cuda, lambda k: 1.0, lambda k: 0.2)
    full = ci.data
    ci.data = full[: _device.AUTO_MIN_T - 1]
    ci(0, 1)
    assert ci.device == "cpu" and ci.device_probe["reason"].startswith("T<")
    ci.data = full
    ci(1, 2)
    assert ci.device == "cuda" and ci.device_probe["reason"] == "faster"


def test_copy_rngs_torch_generator():
    g = torch.Generator().manual_seed(3)
    out = _device._copy_rngs({"gen": g, "n": 5})
    assert out["gen"] is not g and out["n"] == 5
    assert torch.equal(torch.rand(3, generator=out["gen"]), torch.rand(3, generator=g))


def test_probe_queries_with_set_condition_set():
    """A set-valued conditioning set (accepted by ParCorr) is a set of
    columns, not one column."""
    groups = _device._probe_queries(8, (0, 1, {2, 3}), (0, 3), 4)
    assert sorted(groups[2][0][2]) == [2, 3]
    groups = _device._probe_queries(8, (0, 1, np.int64(2)), (0,), 4)
    assert groups[1][0] == (0, 1, [2])


class LaggedFakeCIT(FakeCIT):
    """Costs depend on the registered lag layout, as LinSig's code path does."""

    def set_lag_structure(self, n_vars, lags):
        self._n_vars, self._lags = n_vars, lags
        self._has_lag_structure = True

    def __call__(self, X, Y, condition_set=None):
        maybe_probe(self, X, Y, condition_set)
        if self.clock is not None:  # layout-dependent workload
            lagged = self.__dict__.get("_has_lag_structure", False)
            self.clock.t += self.cost[str(self.device)](-1 if lagged else 0)
        return 0.5, 0.0


def test_probe_replays_lag_structure(fake_cuda):
    """The probe's copies get the instance's lag layout, so they time the
    code path the instance will run (CUDA wins only with the layout here)."""

    def cuda_cost(k):
        return 0.1 if k == -1 else 10.0

    ci = LaggedFakeCIT(
        _data(),
        device="auto",
        clock=fake_cuda,
        cost={"cpu": lambda k: 1.0, "cuda": cuda_cost},
    )
    ci.set_lag_structure(4, [0, 1])
    ci(0, 1)
    assert ci.device_probe["chose"] == "cuda"


def _device_key_is(q, ref):
    X, Y, Z = q
    return (
        tuple(np.atleast_1d(X).tolist()) == (ref[0],)
        and tuple(np.atleast_1d(Y).tolist()) == (ref[1],)
        and tuple(Z) == ref[2]
    )


def test_real_test_array_query_under_auto(monkeypatch):
    """KCI with X given as an array of columns runs under auto with CUDA
    'available' (constructor failure mocked) and matches explicit CPU."""
    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    from causalts.ci_tests.kci import KCI

    class KCIBrokenCuda(KCI):
        def __init__(self, data, device=None, **kwargs):
            device = resolve_device(self, device, locals())
            if device == "cuda":
                raise RuntimeError("no CUDA device")
            super().__init__(data, device=device, **kwargs)

    data = _data(T=250, d=5)
    X = np.array([0, 1])
    p = KCIBrokenCuda(data, device="auto")(X, 2, [3])
    assert p == KCI(data, device="cpu", backend="torch")(X, 2, [3])


# ── the real tests under mocked CUDA ─────────────────────────────────────────
def test_real_test_cuda_setup_error_stays_cpu(monkeypatch):
    """CUDA 'available' but unusable: auto stays on CPU and gives the CPU
    answer. The CUDA constructor failure is mocked, so this holds on GPU hosts."""
    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    from causalts.ci_tests.kci import KCI

    class KCIBrokenCuda(KCI):
        def __init__(self, data, device=None, **kwargs):
            device = resolve_device(self, device, locals())
            if device == "cuda":
                raise RuntimeError("CUDA error: no CUDA-capable device is detected")
            super().__init__(data, device=device, **kwargs)

    data = _data(T=250, d=5)
    ci = KCIBrokenCuda(data, device="auto")
    p = ci(0, 1, [2])
    assert ci.device == "cpu"
    assert ci.device_probe["chose"] == "cpu"
    assert ci.device_probe["reason"].startswith("setup_error")
    assert p == KCI(data, device="cpu", backend="torch")(0, 1, [2])


def test_real_probe_end_to_end(monkeypatch):
    """The probe machinery on a real test, with 'cuda' served by the CPU."""
    from causalts.ci_tests.kci import KCI

    class KCIFakeCuda(KCI):
        def __init__(self, data, device=None, **kwargs):
            device = resolve_device(self, device, locals())
            super().__init__(
                data, device="cpu" if device == "cuda" else device, **kwargs
            )

    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    monkeypatch.setattr(_device, "_sync", lambda dev: None)
    monkeypatch.setattr(_device, "PROBE_BUDGET_S", 1e9)  # complete on slow hosts
    moved = []
    monkeypatch.setattr(_device, "_move", lambda ci, dev: moved.append(dev))
    data = _data(T=250, d=8)
    ci = KCIFakeCuda(data, device="auto", approx="perm", nperms=50)
    p = ci(0, 1, [2])
    rec = ci.device_probe
    assert ci._device_ctor == (KCIFakeCuda, {"approx": "perm", "nperms": 50})
    assert sorted(rec["by_k"]) == [0, 1, 3, 6]
    assert rec["n_timed"] == {"cpu": 12, "cuda": 12}
    assert rec["errors"] == {"cpu": 0, "cuda": 0}
    assert moved == (["cuda"] if rec["chose"] == "cuda" else [])
    # the instance's answer is the explicit-CPU one: the probe ran on clones
    ref = KCI(data, device="cpu", backend="torch", approx="perm", nperms=50)
    assert p == ref(0, 1, [2])
    assert ci.n_actual_tests == 1


def test_move_relocates_data_torch():
    """_move retargets .device and data_torch (meta tensors stand in for CUDA)."""
    from causalts.ci_tests.kci import KCI

    ci = KCI(_data(T=50, d=3), device="cpu", backend="torch")
    ci._device_auto = True
    _device._move(ci, "meta")
    assert ci.device == "meta"
    assert ci.data_torch.device.type == "meta"
    assert rng_device(ci) == "cpu"  # draws stay on CPU under auto


def test_move_keeps_torch_device_type():
    from causalts.ci_tests.gcmi import GCMI

    ci = GCMI(_data(T=50, d=3), device="cpu", backend="torch")
    _device._move(ci, "meta")
    assert ci.device == torch.device("meta")


def test_subclass_captures_outer_constructor(monkeypatch):
    """CMIknnMixed(CMIknn): the probe clones the subclass, with its
    own arguments."""
    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    from causalts.ci_tests.cmiknn_mixed import CMIknnMixed

    ci = CMIknnMixed(_data(T=50, d=4), discrete_cols=[3], device="auto", k=0.1)
    owner, ctor = ci._device_ctor
    assert owner is CMIknnMixed
    assert ctor == {"discrete_cols": [3], "k": 0.1}
    assert str(ci.device) == "cpu" and ci._device_pending


def test_create_ci_test_and_pickle(monkeypatch):
    monkeypatch.setattr(_device, "_cuda_available", lambda: False)
    ci = create_ci_test("kci", _data(T=60, d=3), device="auto")
    assert ci.device == "cpu" and ci._device_auto
    clone = pickle.loads(pickle.dumps(ci))
    assert clone(0, 1) == ci(0, 1)
    # CPU-only tests drop the device argument
    create_ci_test("parcorr", _data(T=60, d=3), device="auto")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name,mod,cls_name,kw,batch", list(_golden_cases()))
def test_real_cuda_auto(name, mod, cls_name, kw, batch):
    """With CUDA: the probe runs and the answer is that of the chosen device."""
    cls = _cls(mod, cls_name)
    got, ci = _run(cls, kw, "auto", batch, T=_device.AUTO_MIN_T + 50)
    rec = ci.device_probe
    assert rec is not None and "chose" in rec
    assert rec["reason"] != "no_cuda" and not rec["reason"].startswith("T<")
    assert sum(rec.get("n_timed", {}).values()) > 0 or rec.get("by_k_warmup")
    assert str(ci.device).startswith(ci.device_probe["chose"])


def test_parcorr_batch_settles_the_device_before_its_cache_keys(monkeypatch):
    """A pending batch first settles the device, then builds its keys: when the
    choice is CUDA, a CPU cache entry for the same query is not used, and the
    new result is stored under the CUDA-tagged key."""
    import causalts.ci_tests.cit_test as cit_mod
    import causalts.ci_tests.parcorr as pg

    chose_cuda = []
    monkeypatch.setattr(
        cit_mod, "cache_device_tag", lambda ci: "_cuda" if chose_cuda else ""
    )

    def fake_probe(ci, tests):
        if ci.__dict__.pop("_device_pending", False):
            chose_cuda.append(1)
            ci.__dict__["device"] = torch.device("cpu")  # new object: retag

    monkeypatch.setattr(pg, "maybe_probe_batch", fake_probe)
    pc = pg.ParCorr(_data(T=200, d=4), device="cpu")
    cpu_hash = pc.param_hash
    key = ("parcorr-" + pc._get_array_hash(0, 1, [2]), cpu_hash)
    pc.pvalue_cache[key] = (0.123456, 9.0)  # a CPU entry for the same query
    pc.__dict__["_device_pending"] = True

    (p, _), (p2, _) = pc.batch_test([(0, 1, [2]), (0, 3, [2])])
    assert chose_cuda and p != 0.123456
    assert pc.param_hash == cpu_hash + "_cuda"
    stored = {k[1] for k in pc.pvalue_cache if k != key}
    assert stored == {cpu_hash + "_cuda"}


def test_first_query_settles_the_device_even_when_cached(monkeypatch):
    """A run resumed from a p-value cache: the first query settles a pending
    "auto" choice before its cache lookup (the key names the device), so it
    probes even when cached; a CPU choice then reuses the CPU entries."""
    from causalts.ci_tests.kci import KCI
    from causalts.ci_tests.parcorr import ParCorr

    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    runs = []
    monkeypatch.setattr(
        _device,
        "_run_probe",
        lambda *a, **k: runs.append(1) or {"chose": "cpu", "reason": "stub"},
    )
    data = _data(T=250, d=6)

    warm = KCI(data, device="cpu", backend="torch")
    warm(0, 1, [2])
    ci = KCI(data, device="auto")
    ci.pvalue_cache = dict(warm.pvalue_cache)
    assert ci(0, 1, [2]) == warm(0, 1, [2])
    assert runs == [1] and ci.device_probe["reason"] == "stub"
    ci(0, 3, [2])
    assert runs == [1]  # once per instance

    runs.clear()
    tests = [(0, 1, [2]), (1, 3, [])]
    warm = ParCorr(data, device="cpu", backend="torch")
    warm.batch_test(tests)
    pc = ParCorr(data, device="auto")
    pc.pvalue_cache = dict(warm.pvalue_cache)
    assert pc.batch_test(tests) == warm.batch_test(tests)
    assert runs == [1]
    pc.batch_test(tests + [(2, 4, [0])])
    assert runs == [1]


def test_empty_batch_does_not_spend_the_probe(monkeypatch):
    """An empty batch has nothing to time: the one-time "auto" probe waits for
    the first non-empty batch, cached or not."""
    from causalts.ci_tests.parcorr import ParCorr

    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    runs = []
    monkeypatch.setattr(
        _device,
        "_run_probe",
        lambda *a, **k: runs.append(1) or {"chose": "cpu", "reason": "stub"},
    )
    data = _data(T=250, d=6)
    for caching in (True, False):
        runs.clear()
        pc = ParCorr(data, device="auto", enable_caching=caching)
        assert pc.batch_test([]) == []
        assert runs == [] and pc.__dict__.get("_device_pending")
        pc.batch_test([(0, 1, [2])])
        assert runs == [1]


def test_probe_device_bad_arguments_raise(fake_cuda):
    """Wrong constructor arguments are the caller's error, not "CPU is
    faster": the CPU copy is built outside the CUDA-failure guard."""

    class StrictFake(FakeCIT):
        def __init__(self, data, device=None, cost=None, clock=None):
            super().__init__(data, device=device, cost=cost, clock=clock)

    with pytest.raises(TypeError):
        probe_device(StrictFake, _data(), no_such_argument=1)


def test_probe_device_mixed_by_name_gets_default_discrete_cols(monkeypatch):
    """Like create_ci_test, probe_device("cmiknn-mixed-gpu") fills in
    discrete_cols. Without it the CPU copy would raise TypeError."""
    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    rng = np.random.default_rng(0)
    data = np.column_stack(
        [rng.standard_normal((250, 2)), rng.integers(0, 3, 250).astype(float)]
    )
    dev, rec = probe_device("cmiknn-mixed-gpu", data, return_record=True)
    assert dev in ("cpu", "cuda") and "discrete_cols" not in rec["reason"]


# ── the NumPy backend ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("name,mod,cls_name,kw,batch", list(_golden_cases()))
def test_auto_on_numpy_backend_is_cpu_without_probe(
    monkeypatch, name, mod, cls_name, kw, batch
):
    """backend="numpy" is CPU only: "auto" resolves to CPU at construction,
    never probes (even with CUDA present) and equals explicit CPU on NumPy."""
    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    monkeypatch.setattr(_device, "_run_probe", _fail)
    cls = _cls(mod, cls_name)
    kw = {**kw, "backend": "numpy"}
    want, _ = _run(cls, kw, "cpu", batch)
    got, ci = _run(cls, kw, "auto", batch)
    assert got == want
    assert ci.backend_name == "numpy" and str(ci.device) == "cpu"
    assert ci.device_probe == {"chose": "cpu", "reason": "numpy_backend"}


def test_probe_device_on_numpy_backend(monkeypatch):
    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    dev, rec = probe_device("kci", _data(), backend="numpy", return_record=True)
    assert dev == "cpu" and rec["reason"] == "numpy_backend"


def test_probe_clones_keep_the_backend(fake_cuda, monkeypatch):
    """The probe's CPU and CUDA copies are built with the instance's backend."""
    from causalts.ci_tests.parcorr import ParCorr

    seen = []
    real = _device._run_probe

    def spy(cls, data, ctor, **k):
        seen.append(ctor.get("backend"))
        return real(cls, data, ctor, **k)

    monkeypatch.setattr(_device, "_run_probe", spy)
    ParCorr(_data(), device="auto", backend="torch")(0, 1, [2])
    assert seen == ["torch"]


def test_auto_without_torch_imports_no_torch():
    """With torch unimportable, the device helpers and an "auto" test import
    and run on NumPy and CPU, without trying to import torch."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = f"""
import importlib.abc, sys, types
attempts = []
class _NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "torch":
            attempts.append(name)
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
sys.meta_path.insert(0, _NoTorch())
# a bare root package: only causalts.ci_tests is under test here
pkg = types.ModuleType("causalts")
pkg.__path__ = [{os.path.join(root, "causalts")!r}]
sys.modules["causalts"] = pkg
import numpy as np
from causalts.ci_tests import _device, probe_device
from causalts.ci_tests.kci import KCI
from causalts.ci_tests.parcorr import ParCorr
assert not _device._cuda_available()
x = np.random.default_rng(0).standard_normal((300, 4))
for cls in (ParCorr, KCI):
    ci = cls(x, device="auto")
    p, _ = ci(0, 1, [2])
    assert 0 <= p <= 1
    assert ci.backend_name == "numpy" and ci.device == "cpu", (ci.backend_name, ci.device)
    assert ci.device_probe == {{"chose": "cpu", "reason": "numpy_backend"}}, ci.device_probe
assert ParCorr(x, device="auto").batch_test([(0, 1, [2])])
assert probe_device("parcorr-gpu", x) == "cpu"
assert not any(k.split(".")[0] == "torch" for k in sys.modules)
print("ok", attempts)
"""
    with tempfile.TemporaryDirectory() as cwd:
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONPATH=root),
            cwd=cwd,
        )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    assert "ok" in res.stdout


def _mixed_data(T=120):
    rng = np.random.default_rng(0)
    return np.c_[rng.standard_normal((T, 2)), rng.integers(0, 3, T)]


@pytest.mark.parametrize("cuda", [True, False])
@pytest.mark.parametrize(
    "name, device, on_cuda",
    [
        # device=None with a row threshold: may still move, so torch at any T
        ("KCI", None, "torch"),
        ("SplitKCI", None, "torch"),
        ("DFCIT", None, "torch"),
        ("CMIknn", None, "torch"),
        ("CMIknnMixed", None, "torch"),
        # no threshold: never moves
        ("ParCorr", None, "numpy"),
        ("GCMI", None, "numpy"),
        ("LinSig", None, "numpy"),
        ("RCoT", None, "numpy"),
        # device="auto" may move; an explicit CPU never does
        ("ParCorr", "auto", "torch"),
        ("KCI", "cpu", "numpy"),
    ],
)
def test_auto_backend_by_device_and_class(monkeypatch, cuda, name, device, on_cuda):
    import causalts.ci_tests as ci_tests

    monkeypatch.setattr(_device, "_cuda_available", lambda: cuda)
    kw = {"discrete_cols": [2]} if name == "CMIknnMixed" else {}
    ci = getattr(ci_tests, name)(_mixed_data(), device=device, **kw)
    assert ci.backend_name == (on_cuda if cuda else "numpy")


def test_probe_device_times_the_backend_a_worker_gets(monkeypatch):
    """A worker built as ParCorr(data, device="cpu") with backend="auto" runs
    NumPy, so probe_device must time NumPy on the CPU side, not torch."""
    from causalts.ci_tests import ParCorr

    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    built = []

    class Spy(ParCorr):
        def __init__(self, data, device=None, **kwargs):
            if device == "cuda":
                built.append(("cuda", None))
                raise RuntimeError("no CUDA here")
            super().__init__(data, device=device, **kwargs)
            built.append((device, self.backend_name))

    data = _data(T=300, d=4)
    rec = probe_device(Spy, data, min_T=0, return_record=True)[1]
    assert built == [("cpu", "numpy"), ("cuda", None)]
    assert rec["reason"].startswith("setup_error")
    built.clear()
    probe_device(Spy, data, min_T=0, backend="torch")
    assert built[0] == ("cpu", "torch")


@pytest.mark.parametrize("name", ["KCI", "CMIknnMixed", "ParCorr"])
def test_auto_instance_probe_times_torch_on_both_devices(monkeypatch, name):
    """A device="auto" instance stays on torch, so its probe must time torch on
    the CPU too, also for classes taking backend only through **kwargs (KCI,
    CMIknnMixed). No stub of the probe's own construction."""
    import causalts.ci_tests as ci_tests

    cls = getattr(ci_tests, name)
    monkeypatch.setattr(_device, "_cuda_available", lambda: True)
    built = []
    real = cls.__init__

    def spy(self, *args, **kwargs):
        device = kwargs.get("device")
        if device == "cuda":
            built.append(("cuda", kwargs.get("backend")))
            raise RuntimeError("no CUDA here")
        real(self, *args, **kwargs)
        built.append((device, self.backend_name))

    monkeypatch.setattr(cls, "__init__", spy)
    kw = {"discrete_cols": [2]} if name == "CMIknnMixed" else {}
    ci = cls(_mixed_data(T=400), device="auto", **kw)
    assert ci.backend_name == "torch"
    built.clear()
    ci(0, 1, [])
    assert built == [("cpu", "torch"), ("cuda", "torch")]
    assert str(ci.device) == "cpu"
    assert ci.device_probe["reason"].startswith("setup_error")
