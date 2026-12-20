# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``device="auto"`` for the torch CI tests: time CPU and CUDA, keep the faster.

A torch CI test built with ``device="auto"`` starts on CPU. The first call
that needs a device (``__call__``, or ``batch_test`` for ``ParCorr``) times
a few CI calls on fresh CPU and CUDA copies of the test, on the test's own
data, and moves the instance to CUDA if CUDA is faster (by more than
:data:`PROBE_MARGIN`, 0 by default). The choice is made once per instance and
recorded:

- ``ci.device``: the device in use (CPU until the probe has run);
- ``ci.device_probe``: the timings and the reason for the choice, e.g.
  ``{"chose": "cuda", "cpu": 0.012, "cuda": 0.004, ...}``.

Without CUDA, or when the test runs on the NumPy backend (``backend="numpy"``,
or ``"auto"`` without a usable torch), ``"auto"`` resolves to CPU at
construction: no probe, no cost.
An explicit ``device`` is untouched, so results under an explicit device are
exactly those of earlier releases.

``device=None`` (the default) needs no probe: each test class sets
``_cuda_min_T``, the number of rows from which it ran faster on CUDA than on
CPU in CDNOTS benchmarks on an NVIDIA L4 (``None``: CPU at every ``T``). On a
machine with CUDA the test starts on CPU and its first call moves it to CUDA
if the data has at least that many rows; without CUDA it runs on CPU (never
on Apple MPS). ``ci.device_probe`` then records the choice, e.g.
``{"chose": "cuda", "reason": "T>=500", "T": 998}``.

Under ``"auto"`` every randomised test draws its random numbers on CPU and
copies them to the device, so a seed gives the same draws whichever device the
probe picks. P-values can still differ slightly between devices (float32
rounding, and ``CMIknn`` computes distances in float32 on CUDA).

For a process pool, call :func:`probe_device` once in the parent and pass the
result to the workers as an explicit ``device``: workers that each probe while
competing for one GPU measure contention, not speed. The probe initialises
CUDA, so start such workers with ``spawn`` or ``forkserver``, not ``fork``.
"""

import contextlib
import copy
import sys
import time
import warnings

import numpy as np

from .._warnings import external_stacklevel
from ._backend import _import_torch, get_backend, torch_available

AUTO = "auto"

#: Conditioning-set sizes the probe times, where the data has enough columns.
PROBE_SIZES = (0, 3, 6)
#: Timed calls per device and conditioning-set size (after one discarded warmup).
PROBE_REPEATS = 3
#: CUDA is chosen when its median time is below ``(1 - margin) * cpu``. With a
#: margin, near-ties went to CPU and lost: in CDNOTS runs on an L4 every such
#: case was a 6-22% CUDA win, and the probe's ratio tracked the full run's.
PROBE_MARGIN = 0.0
#: Soft cap on the probe's wall time in seconds, checked before each call. One
#: warmup call per device always runs; if the budget ends before any timed
#: call, the choice uses the warmup times.
PROBE_BUDGET_S = 5.0
#: Below this many rows CPU is chosen without probing (CUDA launch overhead
#: dominates there; on an L4, one CPU core beat the GPU for KCI and RCoT up to
#: about T = 400).
AUTO_MIN_T = 200
#: Most tests the batch probe times per call (``ParCorr.batch_test``).
PROBE_BATCH_CAP = 512

# Indirections the unit tests patch.
_timer = time.perf_counter


def _torch():
    """The torch module, imported on first use; ``None`` if missing or broken.

    This module must not import torch itself: ``causalts.ci_tests`` imports
    without torch, and the NumPy backend never needs it.
    """
    if not torch_available() or _import_torch() is not None:
        return None
    return sys.modules["torch"]


def _cuda_available():
    torch = _torch()
    return torch is not None and torch.cuda.is_available()


def _sync(dev):
    if dev == "cuda" and _cuda_available():
        _torch().cuda.synchronize()


_warned_broken_torch = False


def _torch_broken():
    """PyTorch is installed but failed to import."""
    return torch_available() and _import_torch() is not None


def _warn_broken_torch():
    """Once per process: say why CUDA is not considered (see _wants_numpy)."""
    global _warned_broken_torch
    if _warned_broken_torch:
        return
    _warned_broken_torch = True
    err = _import_torch()
    warnings.warn(
        f"PyTorch is installed but failed to import ({type(err).__name__}: {err}); "
        "CUDA is not considered and backend='auto' uses NumPy on the CPU",
        RuntimeWarning,
        stacklevel=external_stacklevel(),
    )


def _wants_numpy(backend):
    """True when a test built with ``backend`` cannot run on torch: ``"numpy"``
    (or a NumPy backend object), or ``"auto"`` without a usable torch (a
    broken install warns once)."""
    if not isinstance(backend, str):
        return getattr(backend, "name", None) == "numpy"
    if backend == "auto":
        if _torch() is not None:
            return False
        if _torch_broken():
            _warn_broken_torch()
        return True
    return backend == "numpy"


def _cpu_only_reason(ctor):
    """The probe record's reason when ``ctor`` rules out torch."""
    backend = ctor.get("backend", "auto")
    if isinstance(backend, str) and backend == "auto" and _torch_broken():
        return "torch_import_error"
    return "numpy_backend"


def _numpy_backend(ctor):
    """True when constructor arguments ``ctor`` rule out torch (see _wants_numpy)."""
    return _wants_numpy(ctor.get("backend", "auto"))


def resolve_backend(ci, backend, device):
    """The array backend for a CI test whose ``__init__`` has called
    :func:`resolve_device` (``device`` is what it returned).

    ``"auto"`` is NumPy on the CPU (see ``_backend.get_backend``), except for a
    test that may still move to CUDA on a CUDA machine (``device="auto"``, or
    ``device=None`` for a class with a row threshold, at any ``T``: the rows
    are known only at the first call): it starts on torch on the CPU, as
    before, so the move stays possible, and stays on torch if it never moves.
    Sets ``ci._backend_auto`` (CDNOTS phase 3 then picks its own backend).
    """
    ci._backend_auto = isinstance(backend, str) and backend == "auto"
    if ci._backend_auto:
        if ci.__dict__.get("_device_pending", False):
            backend = "torch"
    return get_backend(backend, device)


def rng_device(ci):
    """Device a test should create its torch generator on.

    CPU when the device is chosen at run time (``device="auto"``, or
    ``device=None`` on a CUDA machine for a test with a CUDA threshold), so
    draws do not depend on which device is picked or when; otherwise the test's
    own device, as in earlier releases.
    """
    if getattr(ci, "_device_auto", False) or "_device_default_min_T" in ci.__dict__:
        return "cpu"
    return ci.device


def device_record(ci):
    """Where a CI test ran, for result records.

    ``{"device", "device_probe", "backend"}``: ``backend`` is ``"numpy"`` or
    ``"torch"`` (``None`` for a test without a backend choice). A test built by
    :func:`~causalts.ci_tests.create_ci_test` adds ``"ci_test"`` (its registry
    name) and, when it was asked for by a former name, ``"ci_test_requested"``.
    Meant to sit next to ``code_version`` in a harness's saved record, so a
    result says which test and device produced it. ``device`` is the device
    the test was built for (or chose): a test may run some queries elsewhere,
    e.g. ParCorr runs every query on data with NaN, and its near-singular
    fallback, on the CPU in float64.
    """
    dev = getattr(ci, "device", None)
    rec = {
        "device": None if dev is None else str(dev),
        "device_probe": getattr(ci, "device_probe", None),
        "backend": getattr(ci, "backend_name", None),
    }
    name = getattr(ci, "ci_test_name", None)
    if name is not None:
        rec["ci_test"] = name
        requested = getattr(ci, "ci_test_requested", name)
        if requested != name:
            rec["ci_test_requested"] = requested
    return rec


# ── constructor and call hooks ────────────────────────────────────────────────
# Called inline, as the first statement of each test's ``__init__`` /
# ``__call__`` / ``batch_test``, rather than as decorators: a wrapper adds a
# stack frame, and the tests' ``warnings.warn(..., stacklevel=n)`` would then
# point at this module instead of the caller.
def resolve_device(ci, device, args):
    """The ``device`` a torch CI test's ``__init__`` should continue with.

    Call first thing in ``__init__`` as ``device = resolve_device(self, device,
    locals())``. An explicit device is returned unchanged. ``None`` becomes
    ``"cpu"``; on a CUDA machine, a test whose class sets a ``_cuda_min_T``
    threshold may then move to CUDA on its first call (see
    :func:`_resolve_default`). For ``"auto"``, returns ``"cpu"`` and keeps the constructor arguments (from
    ``args``, the constructor's ``locals()``) so the probe can build CPU and
    CUDA copies. In a subclass that calls a parent's ``__init__`` only the
    outermost call counts.
    """
    if "_device_auto" in ci.__dict__:
        return device  # a parent __init__ called from an "auto" subclass
    if device is None and hasattr(type(ci), "_cuda_min_T"):
        return _resolve_default(ci, args)
    if not (isinstance(device, str) and device == AUTO):
        ci._device_auto = False
        ci.device_probe = None
        return device
    # Clone type(ci) when its constructor is the one whose arguments these are
    # (also a subclass that overrides only __call__); otherwise the class that
    # defines this __init__ (a subclass whose own __init__ takes other args).
    owner = args.get("__class__", type(ci))
    if type(ci).__init__ is owner.__init__:
        owner = type(ci)
    ctor = {
        k: v
        for k, v in args.items()
        if k not in ("self", "data", "device", "kwargs", "__class__")
    }
    ctor.update(args.get("kwargs") or {})
    ci._device_auto = True
    ci._device_ctor = (owner, ctor)
    if _numpy_backend(ctor):  # CPU only: nothing to choose
        ci._device_pending = False
        ci.device_probe = {"chose": "cpu", "reason": _cpu_only_reason(ctor)}
    elif _cuda_available():
        ci._device_pending = True
        ci._device_shared = _SharedChoice()
        ci.device_probe = None
    else:
        ci._device_pending = False
        ci.device_probe = {"chose": "cpu", "reason": "no_cuda"}
    return "cpu"


def _ctor_backend(args):
    """The ``backend`` argument among a constructor's ``locals()``."""
    return args.get("backend", (args.get("kwargs") or {}).get("backend", "auto"))


def _resolve_default(ci, args):
    """``device=None``: CUDA when available and ``T`` reaches the test's threshold.

    ``type(ci)._cuda_min_T`` is the number of rows from which the test runs
    faster on CUDA than on CPU (``None``: CPU at every ``T``). The rows are
    known only once the data is set (discovery replaces a placeholder), so on
    a CUDA machine the test starts on CPU and the first call moves it to CUDA
    if ``T`` is large enough. The choice stays open while ``T`` is below the
    threshold, as the data may be a subset (``StratifiedCIT`` swaps in one
    stratum's rows) and later calls larger.
    """
    ci._device_auto = False
    ci.device_probe = None
    min_T = type(ci)._cuda_min_T
    if min_T is None:
        return "cpu"
    # NumPy first: it never needs torch, and asking for CUDA imports it.
    if _wants_numpy(_ctor_backend(args)):
        return "cpu"
    if not _cuda_available():
        return "cpu"
    ci._device_pending = True
    ci._device_default_min_T = int(min_T)
    return "cpu"


def _default_choice(ci, T):
    """First calls under ``device=None`` on a CUDA machine (see _resolve_default)."""
    min_T = ci._device_default_min_T
    if T >= min_T:
        ci._device_pending = False
        try:
            _move(ci, "cuda")
        except Exception as e:  # e.g. CUDA out of memory copying the data
            _move(ci, "cpu")  # undo a half-done move: device and data agree
            reason = f"setup_error: {type(e).__name__}: {e}"[:200]
            ci.device_probe = {"chose": "cpu", "reason": reason, "T": T}
            return
        ci.device_probe = {"chose": "cuda", "reason": f"T>={min_T}", "T": T}
    else:
        ci.device_probe = {"chose": "cpu", "reason": f"T<{min_T}", "T": T}


class _SharedChoice:
    """The probe's decision, shared by deep copies of an ``"auto"`` test.

    Wrappers that copy a test before its first call (``MIPooledCIT`` keeps one
    copy per imputation) then probe once, and every copy uses the same device.
    Not shared across processes: a pickled copy probes again (use
    :func:`probe_device` for process pools).
    """

    def __init__(self):
        self.rec = None

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self


def resolve_pending_device(ci, X, Y, condition_set):
    """Settle a pending ``device=None`` / ``"auto"`` choice before a cache lookup.

    Called by ``CIT_Base._get_array_hash``: the cache key names the device, so
    the device must be known before the key is built. A probe that stays
    pending (too few rows so far) leaves the test on CPU for this call.
    """
    if ci.__dict__.get("_device_pending", False):
        _probe_instance(ci, query=(X, Y, condition_set))


def cache_device_tag(ci):
    """Suffix of a cache key computed off the CPU, e.g. ``_cuda`` or ``_mps``
    (empty on CPU, as in earlier releases, so existing CPU caches stay valid)."""
    dev = getattr(ci, "device", None)
    if dev is None or dev == "cpu":  # the common case, without str()
        return ""
    kind = str(dev).split(":", 1)[0]
    return "" if kind == "cpu" else f"_{kind}"


#: The tests' own call before computing: usually a no-op, since building the
#: cache key (``_get_array_hash``) already settled the device.
maybe_probe = resolve_pending_device


def maybe_probe_batch(ci, tests):
    """Run a pending ``"auto"`` probe on (a sample of) this batch.

    An empty batch has nothing to time, so the probe waits for a later one.
    """
    if tests and ci.__dict__.get("_device_pending", False):
        _probe_instance(ci, batch=tests)


def _probe_instance(ci, query=None, batch=None):
    data = getattr(ci, "data", None)
    if data is None:
        return  # the call raises 'Data not set'; probe on a later call
    if "_device_default_min_T" in ci.__dict__:  # device=None: no probe
        _default_choice(ci, int(np.shape(data)[0]))
        return
    shared = ci.__dict__.get("_device_shared")
    if shared is not None and shared.rec is not None:
        _adopt(ci, shared.rec)  # a copy of this test already probed
        return
    T = int(np.shape(data)[0])
    if T < AUTO_MIN_T:
        # CPU for now, but keep the probe pending: the data may be a subset
        # (StratifiedCIT swaps in one stratum's rows) and later calls larger.
        ci.device_probe = {"chose": "cpu", "reason": f"T<{AUTO_MIN_T}", "T": T}
        return
    ci._device_pending = False  # once, even if the probe fails
    owner, ctor = ci._device_ctor
    with warnings.catch_warnings():  # the clones' warnings are not the user's
        warnings.simplefilter("ignore")
        # CDNOTS registers the lag layout after construction; time copies that
        # run the same code path as this instance (LinSig).
        layout = None
        if ci.__dict__.get("_has_lag_structure", False):
            layout = (ci._n_vars, ci._lags)
        if "discrete_cols" in ctor:  # CDNOTS re-points it at embedded columns
            ctor = {**ctor, "discrete_cols": list(ci.discrete_cols)}
        if getattr(ci, "backend_name", None) == "torch":
            # This instance stays on torch on either device; a CPU copy built
            # with backend="auto" would be NumPy (KCI takes backend in kwargs,
            # so it may be absent from ctor).
            backend = ctor.get("backend", "auto")
            if isinstance(backend, str) and backend == "auto":
                ctor = {**ctor, "backend": "torch"}
        rec = _run_probe(
            owner,
            data,
            ctor,
            query=query,
            batch=batch,
            layout=layout,
            rng_cpu=True,
        )
    if shared is not None:
        shared.rec = rec
    _adopt(ci, rec)


def _adopt(ci, rec):
    ci._device_pending = False
    ci.device_probe = rec
    if rec["chose"] == "cuda":
        _move(ci, "cuda")


def _move(ci, dev):
    """Point an instance built on CPU at ``dev``: ``.device`` and ``data_torch``.

    ``data_torch`` is the only device-resident state the torch tests keep
    between calls (ParCorr's covariance stays on CPU by design). Only torch
    instances get here: on NumPy ``"auto"`` never chooses CUDA.
    """
    torch = _torch()
    ci.device = torch.device(dev) if isinstance(ci.device, torch.device) else dev
    t = ci.__dict__.get("data_torch")
    if isinstance(t, torch.Tensor):
        ci.data_torch = t.to(dev)


# ── the probe ─────────────────────────────────────────────────────────────────
def _resolve_class(ci_test_class):
    if isinstance(ci_test_class, str):
        from . import ci_test_class as _class_of

        return _class_of(ci_test_class)
    return ci_test_class


def _probe_queries(n_cols, query, sizes, n_per_size):
    """Distinct queries per conditioning-set size, the real query first."""

    def key(q):  # comparable even when X or Y is an array of columns
        return tuple(tuple(np.atleast_1d(np.asarray(v)).tolist()) for v in q)

    groups, seen = {}, set()
    if query is not None:
        X, Y, Z = query
        if Z is None:
            Z = []
        elif isinstance(Z, (int, np.integer)):
            Z = [Z]
        else:
            Z = list(Z)  # list, tuple, array, set
        groups[len(Z)] = [(X, Y, Z)]
        seen.add(key((X, Y, Z)))
    for k in sizes:
        if n_cols < k + 2:
            continue
        qs = groups.setdefault(k, [])
        for i in range(n_cols):
            if len(qs) >= n_per_size:
                break
            q = (i, (i + 1) % n_cols, [(i + 2 + j) % n_cols for j in range(k)])
            if key(q) not in seen:
                seen.add(key(q))
                qs.append(q)
    # The real query's size first, so a probe cut short by its budget has
    # still run the call about to be made; then the other sizes in order.
    first = [] if query is None else [len(Z)]
    order = first + sorted(k for k in groups if k not in first)
    return {k: groups[k] for k in order}


@contextlib.contextmanager
def _preserve_rngs():
    """Restore the global NumPy / torch RNG states afterwards.

    Tests built with ``seed=None`` draw from the global RNGs; the probe's calls
    must not move them, or later results would depend on the time budget. The
    CUDA states are kept when they can be read (a CUDA that fails to initialise
    is the probe's setup error, handled there).
    """
    torch = _torch()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    try:
        cuda_states = torch.cuda.get_rng_state_all()
    except Exception:
        cuda_states = None
    try:
        yield
    finally:
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            try:
                torch.cuda.set_rng_state_all(cuda_states)
            except Exception:
                pass


_RNG_TYPES = (
    np.random.Generator,
    np.random.RandomState,
    np.random.BitGenerator,
    np.random.SeedSequence,
)


def _copy_rngs(ctor):
    """``ctor`` with RNG objects deep-copied (other values are shared)."""
    torch = sys.modules.get("torch")  # a torch.Generator implies torch is loaded
    out = {}
    for k, v in ctor.items():
        if isinstance(v, _RNG_TYPES):
            v = copy.deepcopy(v)
        elif torch is not None and isinstance(v, torch.Generator):
            g = torch.Generator(device=v.device)
            g.set_state(v.get_state())
            v = g
        out[k] = v
    return out


def _timed(fn, dev):
    t0 = _timer()
    fn()
    _sync(dev)
    return _timer() - t0


def _clear_cache(ci):
    ci.pvalue_cache = {}
    ci.pvalue_local = {}


def _run_probe(
    cls,
    data,
    ctor,
    query=None,
    batch=None,
    layout=None,
    rng_cpu=False,
    sizes=None,
    repeats=None,
    margin=None,
    budget=None,
    min_T=None,
):
    """Time ``cls`` on CPU and CUDA on ``data``; return the probe record.

    Each side is built as ``cls(data, device=...)`` with ``ctor``, so
    ``backend="auto"`` times NumPy on the CPU, as a worker built with
    ``device="cpu"`` runs. A ``device="auto"`` instance, which stays on
    torch, passes ``backend="torch"`` in ``ctor`` (see _probe_instance).
    """
    sizes = PROBE_SIZES if sizes is None else tuple(sizes)
    repeats = PROBE_REPEATS if repeats is None else int(repeats)
    margin = PROBE_MARGIN if margin is None else float(margin)
    budget = PROBE_BUDGET_S if budget is None else float(budget)
    min_T = AUTO_MIN_T if min_T is None else int(min_T)
    data = np.asarray(data)
    T = int(data.shape[0])
    rec = {
        "chose": "cpu",
        "reason": "",
        "cpu": None,
        "cuda": None,
        "T": T,
        "threads": None,
        "margin": margin,
    }
    if _numpy_backend(ctor):
        rec["reason"] = _cpu_only_reason(ctor)
        return rec
    rec["threads"] = _torch().get_num_threads()
    if not _cuda_available():
        rec["reason"] = "no_cuda"
        return rec
    if T < min_T:
        rec["reason"] = f"T<{min_T}"
        return rec

    with _preserve_rngs():
        return _measure(
            rec,
            cls,
            data,
            ctor,
            query,
            batch,
            sizes,
            repeats,
            margin,
            budget,
            layout,
            rng_cpu,
        )


def _measure(
    rec,
    cls,
    data,
    ctor,
    query,
    batch,
    sizes,
    repeats,
    margin,
    budget,
    layout,
    rng_cpu,
):
    """The timed part of :func:`_run_probe`; returns the completed ``rec``."""
    start = _timer()
    ctor = {**ctor, "cache_dir": None}

    def build(dev):
        # each copy gets its own copy of a mutable RNG passed as an argument
        # (e.g. seed=np.random.default_rng(0)): the probe must not advance it
        inst = cls(data, device=dev, **_copy_rngs(ctor))
        if layout is not None:
            inst.set_lag_structure(*layout)
        if rng_cpu:  # draw on CPU like the "auto" instance (see rng_device)
            inst._device_auto = True
        return inst

    # Outside the guard: wrong constructor arguments (a typo, a CPU-only test
    # that takes no device) raise rather than read as "CPU is faster".
    insts = {"cpu": build("cpu")}
    try:
        insts["cuda"] = build("cuda")
    except Exception as e:  # e.g. CUDA out of memory copying the data
        rec["reason"] = f"setup_error: {type(e).__name__}: {e}"[:200]
        return rec

    if batch is not None:
        tests = [(X, Y, [] if Z is None else list(Z)) for X, Y, Z in batch]
        tests = tests[:PROBE_BATCH_CAP]
        groups = {"batch": [tests]}

        def call(inst, q):
            return inst.batch_test([(X, Y, list(Z)) for X, Y, Z in q])

    else:
        groups = _probe_queries(data.shape[1], query, sizes, repeats + 1)

        def call(inst, q):
            return inst(q[0], q[1], q[2])

    times = {dev: {k: [] for k in groups} for dev in insts}
    warm = {dev: {} for dev in insts}
    errors = {dev: 0 for dev in insts}
    failed = {dev: set() for dev in insts}  # (size, query index) that raised
    over = False
    for i, (k, qs) in enumerate(groups.items()):
        # the first warmup pair always runs, however long setup took
        if over or (i > 0 and _timer() - start > budget):
            over = True
            break
        for dev, inst in insts.items():  # warmup: CUDA init, first kernels
            _clear_cache(inst)
            try:
                warm[dev][k] = _timed(lambda: call(inst, qs[0]), dev)
            except Exception:
                errors[dev] += 1
                failed[dev].add((k, 0))
        for r in range(repeats):
            order = list(insts) if r % 2 == 0 else list(insts)[::-1]
            for dev in order:
                if _timer() - start > budget:
                    over = True
                    break
                inst = insts[dev]
                qi = (r + 1) % len(qs)
                q = qs[qi]
                _clear_cache(inst)  # every timed call computes, never a cache hit
                try:
                    times[dev][k].append(_timed(lambda: call(inst, q), dev))
                except Exception:
                    errors[dev] += 1
                    failed[dev].add((k, qi))
            if over:
                break

    by_k = {}
    tot = {"cpu": 0.0, "cuda": 0.0}
    for k in groups:
        # only completed pairs: repeat r times the same query on both devices
        n = min(len(times["cpu"][k]), len(times["cuda"][k]))
        if n:
            m = {dev: float(np.median(times[dev][k][:n])) for dev in tot}
            by_k[k] = m
            for dev in tot:
                tot[dev] += m[dev]
    rec["by_k"] = by_k
    rec["n_timed"] = {dev: sum(len(v) for v in times[dev].values()) for dev in times}
    rec["errors"] = errors
    rec["elapsed"] = _timer() - start
    suffix = ""
    if not by_k:
        # Calls so slow that the budget ran out during the warmups: decide on
        # the warmup times. They include CUDA init, so this errs towards CPU.
        both = [k for k in groups if k in warm["cpu"] and k in warm["cuda"]]
        if not both:
            rec["reason"] = "budget" if over else "no_timings"
            return rec
        tot = {dev: sum(warm[dev][k] for k in both) for dev in tot}
        rec["by_k_warmup"] = {k: {dev: warm[dev][k] for dev in tot} for k in both}
        suffix = "_warmup"
    rec["cpu"], rec["cuda"] = tot["cpu"], tot["cuda"]
    if failed["cuda"] - failed["cpu"]:
        # CUDA failed a query that CPU did not (e.g. out of memory at larger
        # |Z|): a CUDA instance would hit the same failure on real queries.
        rec["reason"] = "cuda_errors"
    elif tot["cuda"] < (1.0 - margin) * tot["cpu"]:
        rec["chose"] = "cuda"
        rec["reason"] = "faster" + suffix
    else:
        reason = "within_margin" if tot["cuda"] < tot["cpu"] else "cpu_faster"
        rec["reason"] = reason + suffix
    # Would a per-|Z| choice differ? Recorded only: the instance keeps one device.
    picks = {
        k: m["cuda"] < (1.0 - margin) * m["cpu"]
        for k, m in by_k.items()
        if k != "batch"
    }
    rec["split_by_k"] = len(set(picks.values())) > 1
    return rec


def probe_device(ci_test_class, data, *, return_record=False, **kwargs):
    """Time a CI test on CPU and CUDA on ``data``; return ``"cpu"`` or ``"cuda"``.

    For process pools: probe once in the parent, under the thread settings the
    workers will use, and build each worker's test with the returned device
    and the same arguments. With ``backend="auto"`` the CPU side is timed on
    NumPy and the CUDA side on torch, which is what such workers run.
    The probe initialises CUDA in the parent, and CUDA cannot be re-initialised
    in a forked child, so start the workers with ``spawn`` or ``forkserver``
    (``multiprocessing.get_context("spawn")``), not ``fork``.

    Parameters
    ----------
    ci_test_class : type or str
        A torch CI test class (e.g. ``KCI``) or its registered name
        (e.g. ``"kci"``).
    data : numpy.ndarray
        The ``(T, d)`` data the test will run on.
    return_record : bool
        Also return the probe record (timings, reason): ``(device, record)``.
    **kwargs
        Constructor arguments for the test. ``device`` is ignored. Probe
        settings ``sizes``, ``repeats``, ``margin``, ``budget``, ``min_T`` and
        ``query`` (an ``(X, Y, Z)`` to time first) are taken out first.
    """
    opts = {
        k: kwargs.pop(k)
        for k in ("sizes", "repeats", "margin", "budget", "min_T", "query")
        if k in kwargs
    }
    kwargs.pop("device", None)
    if isinstance(ci_test_class, str) and "discrete_cols" not in kwargs:
        from . import _default_discrete_cols, resolve_ci_test

        if resolve_ci_test(ci_test_class).auto_discrete_cols:
            # the default create_ci_test uses
            kwargs["discrete_cols"] = _default_discrete_cols(data)
    rec = _run_probe(_resolve_class(ci_test_class), data, kwargs, **opts)
    return (rec["chose"], rec) if return_record else rec["chose"]
