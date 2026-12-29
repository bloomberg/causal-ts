# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The training loop of GRACE's gated model, in plain PyTorch.

It replaced a PyTorch Lightning ``Trainer`` with an ``EarlyStopping`` callback and
reproduces what that ran on one device, so seeded fits give the same gates:

* each epoch makes a fresh iterator over the training loader, then for every batch
  computes the loss, zeroes the gradients, back-propagates and steps the optimizer;
* with a validation loader, each epoch ends with a pass over it in eval mode under
  ``torch.no_grad``, after the gradients are cleared (set to None), as Lightning
  did (its pre-training sanity check ran with the RNG state restored afterwards
  and changed nothing, so it is not repeated);
* an epoch metric is the batch-size-weighted mean of its per-batch values;
* after the epoch (and its validation pass) early stopping compares the monitored
  metric with the best so far: a strict decrease resets the patience counter, any
  other value (ties included) counts one, a count of ``patience`` or a non-finite
  value stops training;
* the model is moved to the device and back to the CPU when the fit ends.

It trains on ONE device. With several visible GPUs, ``"cuda"`` / ``"gpu"`` (and
GRACE's auto-detection) use ``cuda:0``, where Lightning's default ``devices="auto"``
launched multi-GPU DDP from a script (one GPU in a notebook); pick another GPU with
``"cuda:N"``. Under a ``torchrun`` / DDP launch every rank fits its own model.
An exception, including ``KeyboardInterrupt``, propagates after the cleanup
(Lightning 2.6's ``Trainer.fit`` caught Ctrl-C, shut down and called
``sys.exit(1)``). Without ``deterministic``
the process's deterministic-algorithms setting is left as it is (Lightning's
``deterministic=False`` switched it off for the whole process).

Seeding covers the global Python, NumPy and torch generators only. Lightning's
``seed_everything(workers=True)`` also seeded DataLoader worker processes; GRACE's
loaders use none (``num_workers=0``), so that is out of scope here.
"""

import itertools
import operator
import os
import random
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import torch

from causalts._warnings import external_stacklevel

#: Seeds NumPy's global generator accepts, and so ``seed_everything``.
SEED_RANGE = (0, 2**32 - 1)

#: The ``CUBLAS_WORKSPACE_CONFIG`` values that make cuBLAS deterministic.
CUBLAS_DETERMINISTIC = (":4096:8", ":16:8")


def check_seed(seed) -> int:
    """``seed`` as an int, or the ``ValueError`` Lightning 2.6 raised for a seed
    NumPy cannot take (earlier Lightning releases warned and used another seed)."""
    seed = int(seed)
    lo, hi = SEED_RANGE
    if not lo <= seed <= hi:
        raise ValueError(f"{seed} is not in bounds, numpy accepts from {lo} to {hi}")
    return seed


#: The epoch budget Lightning used for ``max_epochs=None`` (with a warning).
DEFAULT_MAX_EPOCHS = 1000


def check_epochs(max_epochs, name: str = "max_epochs") -> int:
    """``max_epochs`` as Lightning read it: a count >= 0, ``-1`` for no limit (early
    stopping ends the fit) or None for 1000 epochs (warned); ValueError otherwise."""
    if max_epochs is None:
        warnings.warn(
            f"{name}=None: training for at most {DEFAULT_MAX_EPOCHS} epochs; "
            f"pass {name}=-1 to train until early stopping ends the fit",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
        return DEFAULT_MAX_EPOCHS
    try:
        if isinstance(max_epochs, bool):
            raise TypeError
        epochs = operator.index(max_epochs)
    except TypeError:
        epochs = None
    if epochs is None or epochs < -1:
        raise ValueError(
            f"{name} must be a non-negative integer or -1 (no limit), "
            f"got {max_epochs!r}"
        )
    return epochs


def seed_everything(seed: int) -> None:
    """Seed Python's, NumPy's and torch's global generators (all devices)."""
    seed = check_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _device(accelerator: str) -> torch.device:
    """The torch device for an accelerator name: ``"cpu"`` (also None), ``"cuda"``
    (device 0), ``"cuda:N"``, ``"mps"`` or ``"gpu"`` (as Lightning: MPS when
    available, else CUDA device 0). Never more than one device."""
    name = "cpu" if accelerator is None else str(accelerator).lower()
    if name == "gpu":
        mps = getattr(torch.backends, "mps", None)
        name = "mps" if mps is not None and mps.is_available() else "cuda"
    try:
        dev = torch.device(name)
    except RuntimeError:
        dev = None
    if dev is None or dev.type not in ("cpu", "cuda", "mps"):
        raise ValueError(
            f"unknown accelerator {accelerator!r}: use 'cpu', 'gpu', 'cuda[:N]' or 'mps'"
        )
    if dev.type != "cpu" and dev.index is None:
        dev = torch.device(dev.type, 0)
    return dev


def _available_device(accelerator: str) -> torch.device:
    """:func:`_device`, or a ValueError when that device is not available here."""
    dev = _device(accelerator)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"device {accelerator!r}: CUDA is not available")
        n = torch.cuda.device_count()
        if dev.index >= n:
            raise ValueError(
                f"device {accelerator!r}: there are {n} CUDA device(s), "
                f"indexed 0 to {n - 1}"
            )
    elif dev.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise ValueError(f"device {accelerator!r}: MPS is not available")
        if dev.index != 0:
            raise ValueError(f"device {accelerator!r}: there is one MPS device, mps:0")
    return dev


def check_device(device) -> None:
    """Raise ValueError now for a device the trainer would refuse later: an unknown
    name, or a CUDA / MPS device this machine does not have (None and ``"auto"``
    pick one automatically)."""
    # Exactly "auto", as the callers compare it ("AUTO" would reach the trainer).
    if device is not None and device != "auto":
        _available_device(device)


def _deterministic_cublas() -> None:
    """Point cuBLAS at a deterministic workspace, as seeded Lightning fits did.

    A deterministic value the application already set (``:4096:8`` or ``:16:8``)
    is kept; an unset or other value becomes ``:4096:8`` (with a warning when it
    was set). The variable is process-global and stays set. cuBLAS reads it when
    CUDA starts, so if CUDA is already running and it was not deterministic
    before, determinism on CUDA cannot be guaranteed (warned).
    """
    value = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if value in CUBLAS_DETERMINISTIC:
        return
    if value is not None:
        warnings.warn(
            f"CUBLAS_WORKSPACE_CONFIG={value!r} is not deterministic; set it to "
            "':4096:8' for this seeded fit",
            RuntimeWarning,
            stacklevel=external_stacklevel(),
        )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_DETERMINISTIC[0]
    if torch.cuda.is_initialized():
        warnings.warn(
            "CUDA was initialized before CUBLAS_WORKSPACE_CONFIG was set to a "
            "deterministic value, so seeded GRACE fits on CUDA may not repeat "
            "exactly; set CUBLAS_WORKSPACE_CONFIG=:4096:8 before using CUDA",
            RuntimeWarning,
            stacklevel=external_stacklevel(),
        )


class _EpochMean:
    """Batch-size-weighted means of the metrics a step returns: in the logged
    tensor's dtype, Python values in the default floating dtype (as Lightning)."""

    def __init__(self):
        self.sums: Dict[str, torch.Tensor] = {}
        self.sizes: Dict[str, torch.Tensor] = {}

    def update(self, metrics: Dict[str, object], batch: tuple) -> None:
        batch_size = batch[0].shape[0]
        for name, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().squeeze()
            else:  # a Python number, e.g. a ``.item()``
                value = torch.tensor(
                    value, dtype=torch.get_default_dtype(), device=batch[0].device
                )
            if value.dtype not in (torch.float32, torch.float64):
                value = value.to(torch.get_default_dtype())
            if name not in self.sums:
                self.sums[name] = torch.tensor(
                    0.0, dtype=torch.get_default_dtype(), device=value.device
                )
                self.sizes[name] = torch.tensor(0, device=value.device)
            self.sums[name] = self.sums[name] + value * batch_size
            self.sizes[name] = self.sizes[name] + batch_size

    def compute(self) -> Dict[str, torch.Tensor]:
        return {name: self.sums[name] / self.sizes[name] for name in self.sums}


@dataclass
class FitResult:
    """Metrics of the last epoch (``train_loss``, ``val_loss``, ...), the number of
    epochs run, whether early stopping ended the fit and the monitored metric of
    every epoch (``history``)."""

    metrics: Dict[str, float] = field(default_factory=dict)
    epochs: int = 0
    stopped_early: bool = False
    history: list = field(default_factory=list)


def _to(batch, device):
    return tuple(t.to(device) for t in batch)


def fit(
    model: torch.nn.Module,
    train_loader,
    val_loader=None,
    *,
    max_epochs: int,
    accelerator: str = "cpu",
    monitor: Optional[str] = None,
    patience: int = 3,
    deterministic: bool = False,
) -> FitResult:
    """Train ``model`` (with ``training_step``, ``validation_step`` and
    ``configure_optimizers``) for up to ``max_epochs`` epochs (``-1``: no limit,
    until early stopping ends the fit; see :func:`check_epochs`).

    ``monitor`` names the epoch metric early stopping watches (``"val_loss"``,
    ``"train_loss"``; None turns it off). ``deterministic`` (a seeded fit) asks
    torch for deterministic algorithms (warning where none exists) and turns off
    the cuDNN autotuner for the fit, restoring both afterwards, and points cuBLAS
    at a deterministic workspace (see :func:`_deterministic_cublas`).
    """
    max_epochs = check_epochs(max_epochs)
    if max_epochs == -1 and monitor is None:
        raise ValueError("max_epochs=-1 (no limit) needs a monitor to stop the fit")
    device = _available_device(accelerator)
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_benchmark = torch.backends.cudnn.benchmark
    prev_grad = torch.is_grad_enabled()
    result = FitResult()
    failure = None
    try:
        if deterministic:
            if device.type == "cuda":  # the workspace setting is CUDA's only
                _deterministic_cublas()
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
        _train(model, train_loader, val_loader, device, max_epochs, monitor, patience,
               result)  # fmt: skip
    except BaseException as err:
        failure = err
        raise
    finally:
        try:
            try:
                model.cpu()
            except Exception as cleanup:
                if failure is None:
                    raise
                try:  # keep the original error, which is propagating, even
                    warnings.warn(  # when warnings are errors
                        f"moving the model back to the CPU failed ({cleanup!r}) "
                        f"while handling {type(failure).__name__}: {failure}",
                        RuntimeWarning,
                        stacklevel=external_stacklevel(),
                    )
                except Exception:  # noqa: BLE001
                    pass
        finally:
            torch.set_grad_enabled(prev_grad)
            if deterministic:
                torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
                torch.backends.cudnn.benchmark = prev_benchmark
    return result


def _train(model, train_loader, val_loader, device, max_epochs, monitor, patience,
           result):  # fmt: skip
    """The epochs of :func:`fit`, filling ``result``."""
    best = torch.tensor(torch.inf)
    wait = 0
    torch.set_grad_enabled(True)
    model.to(device)
    model.zero_grad()
    optimizer = model.configure_optimizers()
    epochs = itertools.count() if max_epochs == -1 else range(max_epochs)
    for epoch in epochs:
        model.train()
        train = _EpochMean()
        for batch_idx, batch in enumerate(train_loader):
            batch = _to(batch, device)
            loss, metrics = model.training_step(batch, batch_idx)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train.update(metrics, batch)
        epoch_metrics = train.compute()
        if val_loader is not None:
            model.zero_grad(set_to_none=True)  # no gradients held over validation
            model.eval()
            val = _EpochMean()
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    batch = _to(batch, device)
                    _, metrics = model.validation_step(batch, batch_idx)
                    val.update(metrics, batch)
            model.train()
            epoch_metrics.update(val.compute())
        result.metrics = {k: float(v) for k, v in epoch_metrics.items()}
        result.epochs = epoch + 1
        if monitor is None:
            continue
        if monitor not in epoch_metrics:
            raise RuntimeError(
                f"early stopping monitors {monitor!r}, which the model does "
                f"not report; it reports {sorted(epoch_metrics)}"
            )
        current = epoch_metrics[monitor].squeeze()
        result.history.append(float(current))
        if not torch.isfinite(current):
            result.stopped_early = True
        elif torch.lt(current, best.to(current.device)):
            best, wait = current, 0
        else:
            wait += 1
            result.stopped_early = wait >= patience
        if result.stopped_early:
            break
