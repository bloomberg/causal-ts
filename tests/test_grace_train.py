# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``causalts.grace._train.fit``, GRACE's training loop, on scripted toy models."""

import math
import os
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from causalts.grace._train import check_seed, fit, seed_everything  # noqa: E402


class Scripted(torch.nn.Module):
    """Epoch e reports ``train[e]`` (and ``val[e]``) as its loss on every batch."""

    def __init__(self, train, val=None, fail_at=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.train_losses, self.val_losses = train, val
        self.fail_at = fail_at
        self.epoch = self.val_epoch = -1

    def training_step(self, batch, batch_idx):
        if batch_idx == 0:
            self.epoch += 1
        if self.epoch == self.fail_at:
            raise RuntimeError("scripted failure")
        assert self.training and torch.is_grad_enabled()
        loss = self.w.sum() * 0 + self.train_losses[self.epoch]
        return loss, {"train_loss": loss}

    def validation_step(self, batch, batch_idx):
        if batch_idx == 0:
            self.val_epoch += 1
        assert not self.training and not torch.is_grad_enabled()
        loss = self.w.sum() * 0 + self.val_losses[self.val_epoch]
        return loss, {"val_loss": loss}

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _loader(n=6, batch_size=2):
    return DataLoader(TensorDataset(torch.arange(float(n))[:, None]), batch_size)


def test_ties_count_towards_patience():
    r = fit(Scripted([3.0, 2.0, 2.0, 2.0, 1.0]), _loader(), max_epochs=10,
            monitor="train_loss", patience=2)  # fmt: skip
    assert (r.epochs, r.stopped_early) == (4, True)
    assert r.metrics["train_loss"] == 2.0


def test_strict_decrease_runs_to_max_epochs():
    r = fit(Scripted([5.0, 4.0, 3.0, 2.0, 1.0]), _loader(), max_epochs=5,
            monitor="train_loss", patience=1)  # fmt: skip
    assert (r.epochs, r.stopped_early) == (5, False)
    assert r.metrics["train_loss"] == 1.0


def test_non_finite_loss_stops():
    r = fit(Scripted([1.0, math.nan, 0.5]), _loader(), max_epochs=10,
            monitor="train_loss", patience=5)  # fmt: skip
    assert (r.epochs, r.stopped_early) == (2, True)
    assert math.isnan(r.metrics["train_loss"])


def test_monitors_val_loss_with_a_val_loader():
    model = Scripted([4.0, 3.0, 2.0, 1.0, 0.5], val=[1.0, 0.5, 0.6, 0.7, 0.1])
    r = fit(model, _loader(), _loader(4), max_epochs=5, monitor="val_loss", patience=2)
    assert (r.epochs, r.stopped_early) == (4, True)
    assert r.metrics == {"train_loss": 1.0, "val_loss": pytest.approx(0.7)}
    assert model.training  # back in train mode after each validation pass


def test_no_monitor_runs_every_epoch():
    r = fit(Scripted([1.0, 2.0, 3.0]), _loader(), max_epochs=3)
    assert (r.epochs, r.stopped_early) == (3, False)


def test_max_epochs_minus_one_trains_until_early_stopping():
    # Lightning's max_epochs=-1 means no limit, not zero epochs.
    r = fit(Scripted([5.0] + [4.0] * 20), _loader(), max_epochs=-1,
            monitor="train_loss", patience=3)  # fmt: skip
    assert (r.epochs, r.stopped_early) == (5, True)
    with pytest.raises(ValueError, match="needs a monitor"):
        fit(Scripted([1.0]), _loader(), max_epochs=-1)


def test_max_epochs_none_is_lightning_s_1000_with_a_warning():
    with pytest.warns(UserWarning, match="at most 1000 epochs") as rec:
        r = fit(Scripted([5.0, 4.0, 4.0]), _loader(), max_epochs=None,
                monitor="train_loss", patience=1)  # fmt: skip
    assert r.epochs == 3
    assert rec[0].filename == __file__  # points at the caller


@pytest.mark.parametrize("bad", [-2, 1.5, "10", True])
def test_invalid_max_epochs_raises(bad):
    with pytest.raises(ValueError, match="non-negative integer or -1"):
        fit(Scripted([1.0]), _loader(), max_epochs=bad, monitor="train_loss")


def test_zero_max_epochs_trains_nothing():
    r = fit(Scripted([1.0]), _loader(), max_epochs=0, monitor="train_loss")
    assert (r.epochs, r.metrics) == (0, {})


def test_missing_monitor_key_raises():
    with pytest.raises(RuntimeError, match="val_loss"):
        fit(Scripted([1.0]), _loader(), max_epochs=1, monitor="val_loss")


class Mean(Scripted):
    """Reports the batch mean of the data, to check the epoch average."""

    def training_step(self, batch, batch_idx):
        (x,) = batch
        loss = self.w.sum() * 0 + x.mean()
        return loss, {"train_loss": loss, "train_count": float(x.shape[0])}


def test_epoch_metric_is_the_batch_size_weighted_mean():
    # 5 rows in batches of 2, 2, 1: the weighted mean is the mean of the rows (2),
    # the plain mean of the batch means (0.5, 2.5, 4) would be 7/3.
    r = fit(Mean([0.0]), _loader(n=5), max_epochs=1)
    assert r.metrics["train_loss"] == 2.0
    assert r.metrics["train_count"] == pytest.approx(9 / 5)  # a Python float too


@pytest.fixture
def det_state():
    prev = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.benchmark,
    )
    yield
    torch.use_deterministic_algorithms(prev[0], warn_only=prev[1])
    torch.backends.cudnn.benchmark = prev[2]


@pytest.mark.parametrize("before", [(False, False), (True, False)])
@pytest.mark.parametrize("fails", [False, True])
def test_deterministic_and_grad_flags_are_restored(det_state, before, fails):
    torch.use_deterministic_algorithms(before[0], warn_only=before[1])
    seen = {}

    class Probe(Scripted):
        def training_step(self, batch, batch_idx):
            seen["det"] = torch.are_deterministic_algorithms_enabled()
            seen["warn"] = torch.is_deterministic_algorithms_warn_only_enabled()
            return super().training_step(batch, batch_idx)

    model = Probe([1.0, 0.5], fail_at=1 if fails else None)
    with torch.no_grad():
        if fails:
            with pytest.raises(RuntimeError, match="scripted failure"):
                fit(model, _loader(), max_epochs=2, deterministic=True)
        else:
            fit(model, _loader(), max_epochs=2, deterministic=True)
        assert not torch.is_grad_enabled()
    assert seen == {"det": True, "warn": True}
    assert torch.are_deterministic_algorithms_enabled() == before[0]
    assert torch.is_deterministic_algorithms_warn_only_enabled() == before[1]
    assert model.w.device.type == "cpu"


def test_model_ends_on_the_cpu():
    accelerator = "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():
        accelerator = "gpu"
    devices = []

    class Where(Scripted):
        def training_step(self, batch, batch_idx):
            devices.append((self.w.device.type, batch[0].device.type))
            return super().training_step(batch, batch_idx)

    model = Where([1.0])
    fit(model, _loader(), max_epochs=1, accelerator=accelerator)
    want = {"gpu": "cuda"}.get(accelerator, accelerator)
    assert set(devices) == {(want, want)}
    assert model.w.device.type == "cpu"


def test_unknown_accelerator_raises():
    with pytest.raises(ValueError, match="accelerator"):
        fit(Scripted([1.0]), _loader(), max_epochs=1, accelerator="tpu")


def test_device_names(monkeypatch):
    from causalts.grace._train import _device, check_device

    assert _device("cpu") == _device(None) == torch.device("cpu")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert _device("gpu") == _device("cuda") == torch.device("cuda", 0)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert _device("gpu") == torch.device("mps", 0)  # Lightning: MPS before CUDA
    monkeypatch.undo()
    assert _device("CUDA:1") == torch.device("cuda", 1)
    assert _device("mps") == torch.device("mps", 0)
    for bad in ("tpu", "cuda:x", "xla", ""):  # "" is not the CPU
        with pytest.raises(ValueError, match="accelerator"):
            check_device(bad)
    check_device(None)
    check_device("auto")
    check_device("cpu")


def test_check_device_checks_availability(monkeypatch):
    from causalts.grace._train import check_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for dev in ("gpu", "cuda", "cuda:0"):
        with pytest.raises(ValueError, match="CUDA is not available"):
            check_device(dev)
    with pytest.raises(ValueError, match="MPS is not available"):
        check_device("mps")
    with pytest.raises(ValueError, match="MPS is not available"):
        fit(Scripted([1.0]), _loader(), max_epochs=1, accelerator="mps")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    check_device("cuda:1")
    check_device("mps")
    check_device("mps:0")
    with pytest.raises(ValueError, match="one MPS device"):
        check_device("mps:1")
    with pytest.raises(ValueError, match="2 CUDA device"):
        check_device("cuda:2")


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_out_of_range_seed_raises_lightning_s_error(seed):
    msg = f"{seed} is not in bounds, numpy accepts from 0 to 4294967295"
    with pytest.raises(ValueError, match=msg):
        check_seed(seed)
    with pytest.raises(ValueError, match=msg):
        seed_everything(seed)


def test_seed_range_edges_seed_every_generator():
    for seed in (0, 2**32 - 1):
        seed_everything(seed)
        a = (np.random.rand(), torch.rand(1).item())
        seed_everything(seed)
        assert (np.random.rand(), torch.rand(1).item()) == a


@pytest.mark.grace
@pytest.mark.parametrize("entry", ["run_cdnots_gated", "run_stability_selection"])
def test_grace_rejects_an_out_of_range_seed_before_the_skeleton(entry, monkeypatch):
    import pandas as pd

    import causalts.grace.gated_discovery as gd

    def no_skeleton(*args, **kwargs):
        raise AssertionError("reached the skeleton")

    import causalts.cdnots.phase3_utils as p3

    monkeypatch.setattr(gd, "run_ci_skeleton", no_skeleton)  # stability selection
    monkeypatch.setattr(p3, "run_cdnots", no_skeleton)  # run_cdnots_gated
    df = pd.DataFrame(
        np.random.default_rng(0).standard_normal((60, 2)), columns=list("ab")
    )
    with pytest.raises(ValueError, match="not in bounds"):
        getattr(gd, entry)(df, max_lag=1, model_seed=-1, verbose=False)
    with pytest.raises(ValueError, match="max_epochs must be"):
        getattr(gd, entry)(df, max_lag=1, max_epochs=-2, verbose=False)
    with pytest.raises(ValueError, match="unknown accelerator"):
        getattr(gd, entry)(df, max_lag=1, device="tpu", verbose=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is not available"):
        getattr(gd, entry)(df, max_lag=1, device="cuda:0", verbose=False)


def test_cli_rejects_an_out_of_range_seed():
    from click.testing import CliRunner

    from causalts.cli import main

    out = CliRunner().invoke(main, ["--seed", "-1", "ci-test-info"])
    assert out.exit_code == 2 and "Invalid value for '-s' / '--seed'" in out.output


class GradProbe(Scripted):
    """Records whether the parameters hold gradients during validation."""

    def validation_step(self, batch, batch_idx):
        self.val_grads = [p.grad for p in self.parameters()]
        return super().validation_step(batch, batch_idx)


def test_gradients_are_cleared_before_validation():
    # as Lightning (on_validation_model_zero_grad); train-only fits keep the last
    # gradients in both
    model = GradProbe([2.0, 1.0], val=[2.0, 1.0])
    fit(model, _loader(), _loader(4), max_epochs=2, monitor="val_loss")
    assert model.val_grads == [None]
    assert model.w.grad is None
    model = Scripted([2.0, 1.0])
    fit(model, _loader(), max_epochs=2)
    assert model.w.grad is not None


@pytest.mark.parametrize("fails", [False, True])
def test_seeded_fit_turns_off_and_restores_the_cudnn_autotuner(det_state, fails):
    torch.backends.cudnn.benchmark = True
    seen = []

    class Probe(Scripted):
        def training_step(self, batch, batch_idx):
            seen.append(torch.backends.cudnn.benchmark)
            return super().training_step(batch, batch_idx)

    model = Probe([1.0, 0.5], fail_at=1 if fails else None)
    try:
        fit(model, _loader(), max_epochs=2, deterministic=True)
    except RuntimeError:
        assert fails
    assert seen and not any(seen)
    assert torch.backends.cudnn.benchmark is True
    fit(Probe([1.0]), _loader(), max_epochs=1)  # unseeded: left alone
    assert seen[-1] is True


@pytest.mark.parametrize(
    "before, after, warns",
    [
        (None, ":4096:8", False),
        (":16:8", ":16:8", False),  # a deterministic value of the application's
        (":4096:8", ":4096:8", False),
        ("bogus", ":4096:8", True),
    ],
)
def test_cublas_workspace_policy(monkeypatch, recwarn, before, after, warns):
    from causalts.grace._train import _deterministic_cublas

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    if before is None:
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    else:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", before)
    _deterministic_cublas()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == after
    msgs = [str(w.message) for w in recwarn.list]
    assert any("not deterministic" in m for m in msgs) == warns


def test_cublas_workspace_set_after_cuda_started_warns(monkeypatch):
    from causalts.grace._train import _deterministic_cublas

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.warns(RuntimeWarning, match="may not repeat exactly"):
        _deterministic_cublas()
    with warnings.catch_warnings():  # already deterministic: nothing to say
        warnings.simplefilter("error")
        _deterministic_cublas()


def test_unseeded_fit_leaves_cublas_workspace_alone(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    fit(Scripted([1.0]), _loader(), max_epochs=1)
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_seeded_cpu_fit_leaves_cublas_workspace_alone(monkeypatch, det_state):
    """The workspace setting is CUDA's: a seeded CPU fit neither sets it, nor
    replaces a user's value, nor warns, even with CUDA already running."""
    import warnings

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "bogus")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fit(Scripted([1.0]), _loader(), max_epochs=1, deterministic=True)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == "bogus"


def test_check_device_auto_is_exact():
    from causalts.grace._train import check_device

    check_device("auto")
    with pytest.raises(ValueError, match="accelerator"):
        check_device("AUTO")


class BadCpu(Scripted):
    def cpu(self):
        raise RuntimeError("cpu cleanup")


def test_a_failing_cleanup_keeps_the_original_error_and_restores_state(det_state):
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    with torch.no_grad():
        with pytest.warns(RuntimeWarning, match="cpu cleanup"):
            with pytest.raises(RuntimeError, match="scripted failure"):
                fit(BadCpu([1.0], fail_at=0), _loader(), max_epochs=1,
                    deterministic=True)  # fmt: skip
        assert not torch.is_grad_enabled()
    assert not torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.benchmark is True


def test_a_failing_cleanup_keeps_the_original_error_with_warnings_as_errors(
    det_state,
):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match="scripted failure"):
            fit(BadCpu([1.0], fail_at=0), _loader(), max_epochs=1, deterministic=True)
    assert torch.is_grad_enabled()


def test_a_failing_cleanup_after_a_good_fit_raises_and_restores_state(det_state):
    torch.use_deterministic_algorithms(False)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="cpu cleanup"):
            fit(BadCpu([1.0]), _loader(), max_epochs=1, deterministic=True)
        assert not torch.is_grad_enabled()
    assert not torch.are_deterministic_algorithms_enabled()


class WithBuffer(Scripted):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("scale", torch.ones(1))

    def training_step(self, batch, batch_idx):
        self.where = (self.w.device, self.scale.device, batch[0].device)
        return super().training_step(batch, batch_idx)

    def configure_optimizers(self):
        self.opt_devices = {p.device for p in self.parameters()}
        return super().configure_optimizers()


def _accelerators():
    out = []
    if torch.cuda.is_available():
        out.append("cuda:0")
    if torch.backends.mps.is_available():
        out.append("mps")
    return out


@pytest.mark.parametrize("accelerator", _accelerators() or ["none"])
def test_parameters_and_buffers_move_and_seeded_fits_repeat(accelerator):
    if accelerator == "none":
        pytest.skip("no CUDA or MPS device")
    model = WithBuffer([1.0])
    fit(model, _loader(), max_epochs=1, accelerator=accelerator)
    dev = _available(accelerator)
    assert model.opt_devices == {dev} and set(model.where) == {dev}
    assert model.scale.device.type == "cpu"


def _available(accelerator):
    from causalts.grace._train import _available_device

    return _available_device(accelerator)


@pytest.mark.grace
@pytest.mark.parametrize("accelerator", _accelerators() or ["none"])
def test_seeded_grace_fits_repeat_on_an_accelerator(accelerator):
    if accelerator == "none":
        pytest.skip("no CUDA or MPS device")
    import pandas as pd

    from causalts import run_cdnots_gated

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((120, 3)), columns=list("abc"))
    kw = dict(max_lag=1, skeleton=np.ones((3, 3, 2)), grow_rounds=0, max_epochs=5,
              model_seed=0, device=accelerator, verbose=False)  # fmt: skip
    a = run_cdnots_gated(df, **kw).gate_values
    b = run_cdnots_gated(df, **kw).gate_values
    np.testing.assert_array_equal(a, b)


#: Epochs after which the unlimited-epoch GRACE test fails instead of hanging.
EPOCH_GUARD = 500


@pytest.mark.grace
def test_grace_max_epochs_minus_one_is_no_limit(monkeypatch):
    # -1 used to give an untrained model (zero epochs); as in Lightning it trains
    # until early stopping, so it matches a budget early stopping never reaches.
    import pandas as pd

    import causalts.grace.gated_discovery as gd
    from causalts import run_cdnots_gated

    real_fit, runs = gd.fit_model, []

    def guarded_fit(model, *args, **kwargs):
        # A broken early stop fails after EPOCH_GUARD epochs, not never.
        step, epochs = model.training_step, [0]

        def counted(batch, batch_idx):
            if batch_idx == 0:
                epochs[0] += 1
                assert epochs[0] <= EPOCH_GUARD, "early stopping never stopped"
            return step(batch, batch_idx)

        model.training_step = counted
        try:
            r = real_fit(model, *args, **kwargs)
        finally:
            del model.training_step
        runs.append(r)
        return r

    monkeypatch.setattr(gd, "fit_model", guarded_fit)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((120, 3)), columns=list("abc"))
    kw = dict(max_lag=1, skeleton=np.ones((3, 3, 2)), grow_rounds=0, patience=3,
              model_seed=0, device="cpu", verbose=False)  # fmt: skip
    a = run_cdnots_gated(df, max_epochs=-1, **kw).gate_values
    b = run_cdnots_gated(df, max_epochs=100_000, **kw).gate_values
    assert len(runs) == 2 and all(r.stopped_early for r in runs)
    assert runs[0].epochs == runs[1].epochs > 0
    np.testing.assert_array_equal(a, b)
    untrained = run_cdnots_gated(df, max_epochs=0, **kw).gate_values
    assert not np.array_equal(a, untrained)
