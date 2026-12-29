# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The neural half of GRACE: the gated model, its training helpers and the
stability selector. Needs PyTorch.

Split from :mod:`causalts.grace.gated_discovery` so that REAP (``refine="shrink"``)
runs without torch. The names are re-exported there, the public import path.
"""

import inspect
import math
import warnings
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..utils._optional import require_torch

# Fail on import with what to install, not a bare ModuleNotFoundError.
require_torch("GRACE")

# fit_model and DataLoader are used through gated_discovery (see _facade), which
# binds them from here.
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402, F401

from ._train import fit as fit_model  # noqa: E402, F401
from ._train import seed_everything  # noqa: E402

EPS = 1e-6


def _detect_accelerator() -> str:
    """Detect best available accelerator: gpu (CUDA) > mps > cpu."""
    if torch.cuda.is_available():
        return "gpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _facade():
    """``causalts.grace.gated_discovery``, through which the training loops below
    look up their collaborators (model, fit_model, loaders, accelerator) at call
    time. Those names used to be defined there, so patching them on that module
    (``patch.object(gd, "fit_model", ...)``) must keep reaching these loops."""
    from . import gated_discovery

    return gated_discovery


def compute_lambda_cv(
    dataset: TensorDataset,
    num_vars: int,
    max_lag: int,
    skeleton: np.ndarray,
    model_kwargs: Optional[dict] = None,
    n_lambdas: int = 8,
    val_frac: float = 0.2,
    max_epochs: int = 100,
    warm_start_epochs: int = 75,
    patience: int = 15,
    batch_size: Optional[int] = None,
    model_seed: Optional[int] = None,
    device: Optional[str] = None,
    verbose: bool = True,
    pinned: Optional[np.ndarray] = None,
    ar_forbidden: Optional[np.ndarray] = None,
) -> float:
    """Select L0 penalty lambda via cross-validation on held-out prediction loss.

    Splits data temporally (last val_frac as validation), trains at each lambda
    in a grid, and returns the lambda that minimizes validation NLL.  Models are
    warm-started from the previous lambda (ascending order) for efficiency.
    ``pinned`` (boolean ``[cause, effect, lag]``) pins gates open in every model,
    as :meth:`GatedCausalDiscovery.set_pinned_mask` does in the final one;
    ``ar_forbidden`` drops forbidden own lags from every AR head
    (:meth:`GatedCausalDiscovery.set_ar_forbidden`).
    """
    if model_kwargs is None:
        model_kwargs = {}

    N = len(dataset)
    n_val = max(int(N * val_frac), 1)
    n_train = N - n_val
    gd = _facade()
    train_data = gd.TensorDataset(dataset.tensors[0][:n_train])
    val_data = gd.TensorDataset(dataset.tensors[0][n_train:])

    if batch_size is None:
        batch_size = max(32, min(n_train // 8, 256))

    train_loader = gd.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = gd.DataLoader(val_data, batch_size=batch_size, shuffle=False)
    steps_per_epoch = math.ceil(n_train / batch_size)

    lambda_grid = np.logspace(-2.5, -0.3, n_lambdas)

    accelerator = device if device and device != "auto" else gd._detect_accelerator()

    best_lambda = float(lambda_grid[len(lambda_grid) // 2])
    best_val_loss = float("inf")
    prev_model = None

    if verbose:
        print(
            f"  CV lambda selection: {n_lambdas} lambdas, "
            f"train={n_train} val={n_val}"
        )

    for lam in sorted(lambda_grid):
        if model_seed is not None:  # before the model, so its random init is seeded
            torch.manual_seed(model_seed)
        model = gd.GatedCausalDiscovery(
            num_vars=num_vars,
            max_lag=max_lag,
            lambda_l0=float(lam),
            normalize_l0=True,
            steps_per_epoch=steps_per_epoch,
            **model_kwargs,
        )
        model.init_from_skeleton(skeleton)
        model.set_skeleton_mask(skeleton)
        if pinned is not None:
            model.set_pinned_mask(pinned)
        if ar_forbidden is not None:
            model.set_ar_forbidden(ar_forbidden)

        if prev_model is not None:
            with torch.no_grad():
                if hasattr(model, "encoder"):
                    model.encoder.load_state_dict(prev_model.encoder.state_dict())
                else:
                    model.W.copy_(prev_model.W)
                    model.bias.copy_(prev_model.bias)
                model.decoders.load_state_dict(prev_model.decoders.state_dict())
                model.log_alpha.copy_(prev_model.log_alpha)
                if model.ar_path:  # the decoders were fitted next to a trained AR head
                    for name in ("ar_W1", "ar_b1", "ar_W2", "ar_lin", "ar_b2"):
                        getattr(model, name).copy_(getattr(prev_model, name))
            run_epochs = warm_start_epochs
        else:
            run_epochs = max_epochs

        if model_seed is not None:
            seed_everything(model_seed)

        fitted = gd.fit_model(
            model,
            train_loader,
            val_loader,
            max_epochs=run_epochs,
            accelerator=accelerator,
            monitor="val_loss",
            patience=patience,
            deterministic=model_seed is not None,
        )

        val_loss = fitted.metrics.get("val_loss", float("inf"))
        n_edges = int((model.get_gate_values() > 0.5).sum())

        if verbose:
            print(
                f"    lambda={lam:.4f}: val_loss={val_loss:.4f}, edges={n_edges}"
                + (" *" if val_loss < best_val_loss else "")
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lambda = float(lam)

        prev_model = model

    if verbose:
        print(f"  CV selected lambda={best_lambda:.4f} (val_loss={best_val_loss:.4f})")

    return best_lambda


def prepare_data(
    df: pd.DataFrame,
    max_lag: int,
    normalize: bool = True,
    device: Optional[torch.device] = None,
) -> TensorDataset:
    """Create windowed TensorDataset from a DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data with shape [T, num_vars].
    max_lag : int
        Maximum lag to include.
    normalize : bool
        Z-score per variable.
    device : torch.device, optional
        Torch device to place tensors on.

    Returns
    -------
    torch.utils.data.TensorDataset
        Dataset with tensors of shape [T - max_lag, num_vars, max_lag+1].
    """
    arr = df.values.astype(np.float32)
    if np.isnan(arr).any():
        raise ValueError(
            "NaN found in data passed to prepare_data(). "
            "Use impute='var_em' in run_cdnots_gated() to fill missing values "
            "before neural training."
        )
    if normalize:
        mu = arr.mean(0, keepdims=True)
        std = arr.std(0, keepdims=True) + 1e-8
        arr = (arr - mu) / std

    T, d = arr.shape
    tensor = torch.tensor(arr, dtype=torch.float32)
    # unfold: [T, d] -> [d, T] -> unfold(1, max_lag+1, 1) -> [d, T-max_lag, max_lag+1]
    windows = tensor.T.unfold(1, max_lag + 1, 1)  # [d, T-max_lag, max_lag+1]
    windows = windows.permute(1, 0, 2)  # [T-max_lag, d, max_lag+1]
    if device is not None:
        windows = windows.to(device)
    return TensorDataset(windows)


# ---------------------------------------------------------------------------
# Self-contained MLP decoder
# ---------------------------------------------------------------------------


class _MLPDecoder(nn.Module):
    """Simple MLP decoder producing (mu, sigma) for Gaussian output."""

    def __init__(self, in_features: int, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        dim = in_features
        for _ in range(num_layers):
            layers.extend([nn.Linear(dim, hidden_size), nn.SiLU()])
            dim = hidden_size
        layers.append(nn.Linear(dim, 2))  # 2 outputs: mu, raw_sigma
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                # Kaiming normal (fan-in) for SiLU hidden layers
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                nn.init.zeros_(m.bias)
        # Final layer: small Xavier for stable initial mu/sigma
        final = self.net[-1]
        nn.init.xavier_uniform_(final.weight, gain=0.1)
        nn.init.zeros_(final.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HParams(dict):
    """The constructor arguments of a :class:`GatedCausalDiscovery`: a dict whose
    keys also read as attributes (``model.hparams.lr``), like Lightning's
    ``AttributeDict``."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name) from None


class _NonlinearEncoder(nn.Module):
    """Shared MLP encoder conditioned on per-(cause, lag) embeddings.

    A single MLP shared across all (cause, lag) pairs, with a learned embedding
    per pair that lets the network learn different nonlinear transforms (linear,
    quadratic, sinusoidal) for different inputs while sharing weights.
    """

    def __init__(
        self,
        num_vars: int,
        max_lag_plus_1: int,
        hidden_size: int = 64,
        encoder_hidden: int = 32,
        embed_dim: int = 8,
    ):
        super().__init__()
        self.embed = nn.Embedding(num_vars * max_lag_plus_1, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(1 + embed_dim, encoder_hidden),
            nn.SiLU(),
            nn.Linear(encoder_hidden, hidden_size),
        )
        self.num_vars = num_vars
        self.Lp1 = max_lag_plus_1
        # Kaiming for hidden layer (SiLU), Xavier for output projection
        nn.init.kaiming_normal_(self.net[0].weight, nonlinearity="linear")
        nn.init.zeros_(self.net[0].bias)
        nn.init.xavier_uniform_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, d, Lp1 = x.shape
        idx = torch.arange(d * Lp1, device=x.device)
        emb = self.embed(idx).view(d, Lp1, -1)  # [cause, lag, embed_dim]
        x_in = x.unsqueeze(-1)  # [B, cause, lag, 1]
        emb_b = emb.unsqueeze(0).expand(B, -1, -1, -1)  # [B, cause, lag, embed_dim]
        inp = torch.cat([x_in, emb_b], dim=-1)  # [B, cause, lag, 1+embed_dim]
        return self.net(inp)  # [B, cause, lag, hidden_size]


# ---------------------------------------------------------------------------
# GatedCausalDiscovery
# ---------------------------------------------------------------------------


def _caller_outside_torch() -> int:
    """``stacklevel`` of the first frame outside causalts and torch: the user's
    ``load_state_dict`` call, however deeply torch recursed into submodules."""
    import os
    import sys

    skip = tuple(
        os.path.dirname(m.__file__) + os.sep for m in (sys.modules["causalts"], torch)
    )
    frame, level = sys._getframe(1), 1
    while frame is not None and frame.f_code.co_filename.startswith(skip):
        frame, level = frame.f_back, level + 1
    return level


class GatedCausalDiscovery(nn.Module):
    """Causal discovery with Hard Concrete gated inputs and L0 regularization.

    Architecture (per effect variable e)::

        gates[c,l,e] = HardConcrete(log_alpha[c,l,e])
        x_hat[e] = sum_{c,l} gates[c,l,e] * (W[c,l] * x[c,l] + bias[c,l])
        (mu, sigma) = decoder(x_hat[e])
        Loss = NLL + lambda_l0 * sum P(gate != 0)
               + lambda_lag_group * sum max(0, lags_per_pair - max_lags_per_pair)
    """

    def __init__(
        self,
        num_vars: int,
        max_lag: int,
        hidden_size: int = 64,
        decoder_hidden: int = 64,
        decoder_layers: int = 2,
        lambda_l0: float = 0.1,
        lambda_lag_group: float = 0.0,
        max_lags_per_pair: Union[int, np.ndarray] = 1,
        temperature: float = 2 / 3,
        stretch_gamma: float = -0.1,
        stretch_zeta: float = 1.1,
        include_instantaneous: bool = False,
        lr: float = 1e-3,
        wd: float = 1e-4,
        normalize_l0: bool = True,
        steps_per_epoch: int = 1,
        nonlinear_encoder: bool = False,
        encoder_hidden: int = 32,
        embed_dim: int = 8,
        basis_expansion: bool = True,
        noise_model: str = "gaussian",
        ar_path: bool = False,
        ar_hidden: Optional[int] = None,
        ar_exog_cols: int = 0,
        **kwargs,
    ):
        super().__init__()
        # Reject unknown keyword arguments, so a misspelled option (e.g.
        # ``lambda_override`` for ``lambda_l0``) cannot silently run the default.
        if kwargs:
            raise TypeError(
                "GatedCausalDiscovery got unexpected keyword argument(s): "
                + ", ".join(sorted(kwargs))
            )
        # ar_path: an ungated per-target head on the target's own lags carries the
        # autoregression, and self-loops leave the gated part (see run_cdnots_gated).
        if ar_path and max_lag < 1:
            raise ValueError("ar_path needs max_lag >= 1 (self-loops are lagged)")
        if ar_hidden is not None and not ar_path:
            raise ValueError("ar_hidden only applies with ar_path=True")
        # ar_exog_cols: trailing columns (C in the model) that get no AR head; a
        # deterministic C (e.g. a linear trend) is fitted exactly by one, and its
        # vanishing noise scale would then dominate the loss.
        if (
            isinstance(ar_exog_cols, (bool, np.bool_))
            or not isinstance(ar_exog_cols, (int, np.integer))
            or not 0 <= ar_exog_cols < num_vars
        ):
            raise ValueError(
                f"ar_exog_cols must be an integer in [0, num_vars), got {ar_exog_cols!r}"
            )
        if ar_exog_cols and not ar_path:
            raise ValueError("ar_exog_cols only applies with ar_path=True")
        # The arguments as passed (None when unset), so that
        # ``GatedCausalDiscovery(**model.hparams)`` rebuilds the model.
        passed = locals()
        self.hparams = HParams(
            (name, passed[name])
            for name in inspect.signature(GatedCausalDiscovery.__init__).parameters
            if name not in ("self", "kwargs")
        )
        ar_hidden = 16 if ar_hidden is None else ar_hidden
        from .gated_discovery import _check_ar_hidden

        _check_ar_hidden(ar_hidden)
        self.ar_path = bool(ar_path)
        if noise_model not in ("gaussian", "student_t"):
            raise ValueError(
                f"noise_model must be 'gaussian' or 'student_t', got {noise_model!r}"
            )
        self.noise_model = noise_model
        if noise_model == "student_t":
            # Per-variable degrees of freedom nu = 2 + softplus(raw), init nu ~ 10.
            self.nu_raw = nn.Parameter(
                torch.full((num_vars,), math.log(math.expm1(8.0)))
            )
        self.num_vars = num_vars
        self.max_lag = max_lag
        self.hidden_size = hidden_size
        self.lambda_l0 = lambda_l0
        self.lambda_lag_group = lambda_lag_group
        self.normalize_l0 = normalize_l0
        self._l0_scale = 1.0 / steps_per_epoch if normalize_l0 else 1.0
        self.nonlinear_encoder = nonlinear_encoder

        # max_lags_per_pair: scalar int or [cause, effect] array
        if isinstance(max_lags_per_pair, (int, float)):
            self._max_lags_scalar = float(max_lags_per_pair)
            self.register_buffer("_max_lags_tensor", None)
        else:
            self._max_lags_scalar = None
            self.register_buffer(
                "_max_lags_tensor",
                torch.tensor(max_lags_per_pair, dtype=torch.float32),
            )
        self.temperature = temperature
        self.stretch_gamma = stretch_gamma
        self.stretch_zeta = stretch_zeta
        self.include_instantaneous = include_instantaneous
        self.lr = lr
        self.wd = wd

        Lp1 = max_lag + 1  # number of lag slots (including lag 0)

        # Gate parameters — shape [cause, lag, effect] (internal: index -1 is lag 0)
        # Init at -0.5: gates start mostly closed (deterministic ~0.36),
        # edges must demonstrate predictive value to open past 0.5 threshold.
        self.log_alpha = nn.Parameter(torch.zeros(num_vars, Lp1, num_vars))
        nn.init.constant_(self.log_alpha, -0.5)

        # Encoder: nonlinear (shared MLP + embeddings) or linear (W * x + bias)
        # With basis_expansion: fixed [x, x², |x|] features before linear projection
        self.basis_expansion = basis_expansion and not nonlinear_encoder
        self.n_basis = 3 if self.basis_expansion else 1

        if nonlinear_encoder:
            self.encoder = _NonlinearEncoder(
                num_vars, Lp1, hidden_size, encoder_hidden, embed_dim
            )
        elif self.basis_expansion:
            # Kaiming-style init: std = sqrt(2 / fan_in) where fan_in = n_basis
            # (each hidden unit receives n_basis inputs from the basis expansion)
            fan_in = self.n_basis
            std = (2.0 / fan_in) ** 0.5
            self.W = nn.Parameter(
                torch.randn(num_vars, Lp1, self.n_basis * hidden_size) * std
            )
            self.bias = nn.Parameter(torch.zeros(num_vars, Lp1, hidden_size))
        else:
            # fan_in = 1 (single scalar input per cause-lag)
            self.W = nn.Parameter(torch.randn(num_vars, Lp1, hidden_size) * (2.0**0.5))
            self.bias = nn.Parameter(torch.zeros(num_vars, Lp1, hidden_size))

        # Decoder: independent MLP per effect variable
        self.decoders = nn.ModuleList(
            [
                _MLPDecoder(hidden_size, decoder_hidden, decoder_layers)
                for _ in range(num_vars)
            ]
        )

        if ar_path:
            L = max_lag
            self.ar_W1 = nn.Parameter(
                torch.randn(num_vars, 3 * L, int(ar_hidden)) * (2.0 / (3 * L)) ** 0.5
            )
            self.ar_b1 = nn.Parameter(torch.zeros(num_vars, int(ar_hidden)))
            self.ar_W2 = nn.Parameter(torch.zeros(num_vars, int(ar_hidden)))
            self.ar_lin = nn.Parameter(torch.zeros(num_vars, L))
            self.ar_b2 = nn.Parameter(torch.zeros(num_vars))
            targets = torch.ones(num_vars)
            targets[num_vars - int(ar_exog_cols) :] = 0.0
            # Derived from ar_exog_cols (saved in hparams), so not in the state dict.
            self.register_buffer("ar_targets", targets, persistent=False)

        # Build masks
        self._build_masks()

        # Optional skeleton mask (None = no mask)
        self._skeleton_mask: Optional[torch.Tensor] = None
        # Optional mask of gates pinned open (required edges; None = none)
        self._pinned_mask: Optional[torch.Tensor] = None
        # Optional [d, L] mask of the AR head's own-lag inputs (None = all used)
        self._ar_keep: Optional[torch.Tensor] = None

    def _build_masks(self):
        """Build mask for self-loops at lag 0 and optionally all instantaneous."""
        m, Lp1 = self.num_vars, self.max_lag + 1
        mask = torch.ones(m, Lp1, m, dtype=torch.bool)
        # Always mask self-loops at lag 0 (last lag index)
        for i in range(m):
            mask[i, -1, i] = False
        # Optionally mask all instantaneous edges
        if not self.include_instantaneous:
            mask[:, -1, :] = False
        if getattr(self, "ar_path", False):
            for i in range(m):
                mask[i, :, i] = False
        self.register_buffer("gate_mask", mask)

    # -- Hard Concrete sampling -------------------------------------------------

    def _sample_hard_concrete(self, log_alpha: torch.Tensor) -> torch.Tensor:
        """Sample from Hard Concrete distribution (training mode)."""
        u = torch.empty_like(log_alpha).uniform_(EPS, 1.0 - EPS)
        s = torch.sigmoid(
            (torch.log(u) - torch.log(1.0 - u) + log_alpha) / self.temperature
        )
        z_bar = s * (self.stretch_zeta - self.stretch_gamma) + self.stretch_gamma
        z = z_bar.clamp(0.0, 1.0)
        return z

    def _deterministic_gate(self, log_alpha: torch.Tensor) -> torch.Tensor:
        """Deterministic gate value (eval mode)."""
        s = torch.sigmoid(log_alpha)
        z_bar = s * (self.stretch_zeta - self.stretch_gamma) + self.stretch_gamma
        z = z_bar.clamp(0.0, 1.0)
        return z

    def _l0_penalty(self, log_alpha: torch.Tensor) -> torch.Tensor:
        """Differentiable L0 penalty: P(z != 0) = sigmoid(log_alpha - t*log(-gamma/zeta))."""
        return torch.sigmoid(
            log_alpha
            - self.temperature * np.log(-self.stretch_gamma / self.stretch_zeta)
        )

    # -- Forward ----------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape [batch, num_vars, max_lag+1].

        Returns
        -------
        mu : torch.Tensor
            Predicted means with shape [batch, num_vars].
        sigma : torch.Tensor
            Predicted standard deviations with shape
            [batch, num_vars].
        """
        B, m, Lp1 = x.shape

        # Apply mask to log_alpha
        log_alpha = self.log_alpha.clone()
        log_alpha[~self.gate_mask] = -1e10  # force masked gates to zero

        # Apply optional skeleton mask
        if self._skeleton_mask is not None:
            skel_mask = self._skeleton_mask.to(log_alpha.device)
            log_alpha[~skel_mask] = -1e10
        self._pin(log_alpha)

        # Compute gates
        if self.training:
            gates = self._sample_hard_concrete(log_alpha)  # [cause, lag, effect]
        else:
            gates = self._deterministic_gate(log_alpha)

        # Force masked positions to exactly zero
        gates = gates * self.gate_mask.float()
        if self._skeleton_mask is not None:
            gates = gates * self._skeleton_mask.float().to(gates.device)

        # Encode: x -> [batch, cause, lag, hidden]
        if self.nonlinear_encoder:
            encoded = self.encoder(x)
        elif self.basis_expansion:
            # Fixed basis: [x, x², |x|] -> linear projection
            x_basis = torch.stack([x, x**2, x.abs()], dim=-1)  # [B, d, L+1, 3]
            # W: [d, L+1, 3*H] -> [d, L+1, 3, H]
            W_reshaped = self.W.view(m, Lp1, self.n_basis, self.hidden_size)
            # x_basis: [B, d, L+1, 3] -> [B, d, L+1, 3, 1]
            # W_reshaped: [d, L+1, 3, H] -> [1, d, L+1, 3, H]
            encoded = (x_basis.unsqueeze(-1) * W_reshaped.unsqueeze(0)).sum(
                dim=-2
            ) + self.bias.unsqueeze(0)
            # encoded: [B, d, L+1, H]
        else:
            encoded = x.unsqueeze(-1) * self.W.unsqueeze(0) + self.bias.unsqueeze(0)

        # Apply gates and aggregate: sum over (cause, lag) per effect.
        # Done as a batched matmul over the flattened (cause, lag) axis instead
        # of a dense [B, cause, lag, effect, hidden] broadcast-then-sum: at
        # d=300 the dense form allocates ~17 GiB (B * d^2 * (L+1) * H) for a
        # tensor that is >99.5% masked out by the skeleton. matmul only ever
        # materializes O(B * d * (L+1) * H) intermediates.
        K = m * Lp1
        encoded_flat = encoded.reshape(B, K, self.hidden_size)  # [B, K, H]
        gates_flat = gates.reshape(K, m)  # [K, effect]
        x_hat = torch.matmul(encoded_flat.transpose(1, 2), gates_flat)  # [B, H, effect]
        x_hat = x_hat.transpose(1, 2)  # [B, effect, hidden]
        # x_hat: [B, effect, hidden]

        # Decode: per-effect independent decoders
        out_list = []
        for e in range(self.num_vars):
            out_list.append(self.decoders[e](x_hat[:, e, :]))  # [B, 2]
        out = torch.stack(out_list, dim=1)  # [B, num_vars, 2]
        mu = out[..., 0]  # [B, num_vars]
        sig = F.softplus(out[..., 1]) + EPS  # [B, num_vars]
        if self.ar_path:
            own = x[:, :, :-1]  # [B, d, L] own lags (lag 0 excluded)
            if self._ar_keep is not None:  # forbidden self-lags are no input
                own = own * self._ar_keep.to(own.device)
            feats = torch.cat([own, own**2, own.abs()], dim=-1)  # [B, d, 3L]
            h = F.silu(torch.einsum("bdk,dkh->bdh", feats, self.ar_W1) + self.ar_b1)
            ar = (h * self.ar_W2).sum(-1) + (own * self.ar_lin).sum(-1) + self.ar_b2
            mu = mu + ar * self.ar_targets

        return mu, sig

    # -- Loss -------------------------------------------------------------------

    def get_loss(
        self, mu: torch.Tensor, sigma: torch.Tensor, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, float]:
        """Gaussian NLL loss matching existing convention.

        Parameters
        ----------
        mu : torch.Tensor
            Predicted means with shape [batch, num_vars].
        sigma : torch.Tensor
            Predicted standard deviations with shape
            [batch, num_vars].
        obs : torch.Tensor
            Observations with shape [batch, num_vars, max_lag+1].
            Target is obs[..., -1].

        Returns
        -------
        nll : torch.Tensor
            Scalar tensor (includes L0 penalty during training).
        rmse : float
            Root mean squared error.
        """
        target = obs[..., -1]  # [B, num_vars] — current time step
        sq_err = (target - mu) ** 2
        log_sigma = torch.log(sigma)
        if self.noise_model == "student_t":
            # Student-t with scale sigma: a few extreme residuals cannot dominate
            # the fit the way they do under the Gaussian likelihood.
            nu = 2.0 + F.softplus(self.nu_raw)
            log_norm = (
                torch.lgamma((nu + 1) / 2)
                - torch.lgamma(nu / 2)
                - 0.5 * torch.log(nu * np.pi)
            )
            nll_terms = (
                log_sigma
                - log_norm
                + (nu + 1) / 2 * torch.log1p(sq_err / (nu * sigma**2))
            )
        else:
            nll_terms = sq_err / (2 * sigma**2) + log_sigma + 0.5 * np.log(2 * np.pi)
        nll = nll_terms.mean()

        rmse = sq_err.mean(dim=-1).sqrt().mean().item()

        if self.training:
            # L0 penalty
            log_alpha = self.log_alpha.clone()
            log_alpha[~self.gate_mask] = -1e10
            if self._skeleton_mask is not None:
                log_alpha[~self._skeleton_mask.to(log_alpha.device)] = -1e10
            self._pin(log_alpha)
            gate_probs = self._l0_penalty(log_alpha)  # P(gate != 0)
            gate_probs = gate_probs * self.gate_mask.float()

            nll = nll + self.lambda_l0 * self._l0_scale * gate_probs.sum()

            # Lag concentration penalty: discourage multiple lags per (cause, effect) pair
            # gate_probs: [cause, lag, effect]
            # Sum P(gate!=0) across lags for each (cause, effect) pair, then penalize
            # the excess above max_lags_per_pair using a soft hinge: max(0, sum - k)
            # Scales with lambda_l0 (tracks sparsity pressure across stability
            # selection sweep) but not with _l0_scale (structural, not per-step).
            if self.lambda_lag_group > 0:
                lags_per_pair = gate_probs.sum(dim=1)  # [cause, effect]
                if self._max_lags_tensor is not None:
                    max_lags = self._max_lags_tensor
                else:
                    max_lags = self._max_lags_scalar
                excess = F.relu(lags_per_pair - max_lags)
                nll = nll + self.lambda_l0 * self.lambda_lag_group * excess.sum()

        return nll, rmse

    # -- Training hooks (called by causalts.grace._train.fit) ---------------------

    def training_step(self, batch, batch_idx):
        """Training loss, and the metrics averaged over the epoch."""
        (x,) = batch
        mu, sig = self.forward(x)
        loss, rmse = self.get_loss(mu, sig, x)
        return loss, {"train_loss": loss, "train_rmse": rmse}

    def validation_step(self, batch, batch_idx):
        """Validation loss, and the metrics averaged over the epoch."""
        (x,) = batch
        mu, sig = self.forward(x)
        loss, rmse = self.get_loss(mu, sig, x)
        return loss, {"val_loss": loss, "val_rmse": rmse}

    def configure_optimizers(self):  # noqa: D102
        """Return Adam optimizer with configured lr and weight decay."""
        # Weight decay is a prior on network weights, not on the Student-t
        # degrees of freedom: decaying nu_raw would pull nu toward heavy tails.
        nu = [p for n, p in self.named_parameters() if n == "nu_raw"]
        rest = [p for n, p in self.named_parameters() if n != "nu_raw"]
        groups = [{"params": rest}]
        if nu:
            groups.append({"params": nu, "weight_decay": 0.0})
        return torch.optim.Adam(groups, lr=self.lr, weight_decay=self.wd)

    # -- Graph extraction -------------------------------------------------------

    def get_gate_values(self) -> np.ndarray:
        """Return deterministic gate values in internal shape [cause, lag, effect].

        Lag index -1 is lag 0 (current time).
        """
        self.eval()
        with torch.no_grad():
            log_alpha = self.log_alpha.clone()
            log_alpha[~self.gate_mask] = -1e10
            if self._skeleton_mask is not None:
                log_alpha[~self._skeleton_mask.to(log_alpha.device)] = -1e10
            self._pin(log_alpha)
            gates = self._deterministic_gate(log_alpha)
            gates = gates * self.gate_mask.float()
            if self._skeleton_mask is not None:
                gates = gates * self._skeleton_mask.float().to(gates.device)
        return gates.cpu().numpy()

    def get_estimated_graph(
        self, threshold: Union[float, str, None] = 0.5, absval: bool = True
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Return (G_bin, W) in [cause, effect, lag] with lag 0..max_lag.

        Same output format as existing models in attention_discovery.py.

        Parameters
        ----------
        threshold : float, ``'li'`` or None
            If None, G_bin is None. ``'li'`` keeps gates strictly above
            :func:`li_threshold` of the gate values (0.5 if it falls back).
        absval : bool
            Threshold on absolute value of W if True.

        Returns
        -------
        G_bin : numpy.ndarray or None
            Binary graph with shape [cause, effect, lag] as int8, or None.
        W : numpy.ndarray
            Deterministic gate values with shape [cause, effect, lag].
        """
        arr = self.get_gate_values()  # [cause, lag(L..0), effect]
        # Reverse lag axis (L..0) -> (0..L) then permute to [cause, effect, lag]
        W = np.transpose(arr[:, ::-1, :], (0, 2, 1)).copy()

        if threshold is None:
            return None, W

        comp = np.abs(W) if absval else W
        if threshold == "li":
            from .gated_discovery import li_threshold

            cut = li_threshold(comp)
            G_bin = (comp > (0.5 if cut is None else cut)).astype(np.int8)
        else:
            G_bin = (comp >= threshold).astype(np.int8)
        return G_bin, W

    # -- Skeleton initialization ------------------------------------------------

    def init_from_skeleton(
        self, skeleton: np.ndarray, pos_val: float = 0.5, neg_val: float = -2.0
    ):
        """Initialize log_alpha from a CI skeleton.

        Parameters
        ----------
        skeleton : numpy.ndarray
            Binary ``(d, d, max_lag + 1)`` array indexed ``[cause, effect, lag]``.
        pos_val : float
            log_alpha value for edges in the skeleton.
        neg_val : float
            log_alpha value for edges not in the skeleton.
        """
        # Convert from [cause, effect, lag(0..L)] to internal [cause, lag(L..0), effect]
        skel_internal = np.transpose(skeleton[:, :, ::-1], (0, 2, 1)).copy()
        skel_tensor = torch.tensor(skel_internal, dtype=torch.float32)
        with torch.no_grad():
            self.log_alpha.copy_(torch.where(skel_tensor > 0.5, pos_val, neg_val))

    def set_skeleton_mask(self, skeleton: np.ndarray):
        """Hard-mask non-skeleton edges — they cannot open during training.

        Parameters
        ----------
        skeleton : numpy.ndarray
            Binary ``(d, d, max_lag + 1)`` array indexed ``[cause, effect, lag]``.
        """
        # Convert to internal [cause, lag(L..0), effect]
        skel_internal = np.transpose(skeleton[:, :, ::-1], (0, 2, 1)).copy()
        self._skeleton_mask = torch.tensor(skel_internal > 0.5, dtype=torch.bool)

    def set_pinned_mask(self, pinned: Optional[np.ndarray]):
        """Pin gates open (gate value 1, no L0 gradient), e.g. for required edges.

        Parameters
        ----------
        pinned : numpy.ndarray or None
            Boolean ``(d, d, max_lag + 1)`` array indexed ``[cause, effect, lag]``;
            None clears the pins. A pinned gate outside the skeleton or the
            structural mask (lag-0 self-loops, and self-loops under ``ar_path``)
            stays closed.
        """
        if pinned is None:
            self._pinned_mask = None
            return
        internal = np.transpose(np.asarray(pinned)[:, :, ::-1], (0, 2, 1)).copy()
        self._pinned_mask = torch.tensor(internal > 0.5, dtype=torch.bool)

    def set_ar_forbidden(self, forbidden: Optional[np.ndarray]):
        """Drop forbidden own lags from the AR head's inputs (``ar_path``).

        Parameters
        ----------
        forbidden : numpy.ndarray or None
            Boolean ``(d, d, max_lag + 1)`` array indexed ``[cause, effect, lag]``;
            a diagonal cell ``forbidden[e, e, lag]`` (lag >= 1) removes
            ``x_e(t-lag)`` from target ``e``'s AR head, so the forbidden
            self-loop is not a model input. None uses every own lag.
        """
        if forbidden is None or not self.ar_path:
            self._ar_keep = None
            return
        diag = np.asarray(forbidden)[np.arange(self.num_vars), np.arange(self.num_vars)]
        # internal own-lag order is lag L..1 (x[:, :, :-1])
        keep = ~diag[:, 1:][:, ::-1].astype(bool)  # [d, L]
        self._ar_keep = None if keep.all() else torch.tensor(keep, dtype=torch.float32)

    # -- Runtime state (masks set after construction) ---------------------------

    #: Keys of :meth:`runtime_state`, each an attribute ``_<key>``.
    RUNTIME_STATE_KEYS = ("skeleton_mask", "pinned_mask", "ar_keep")

    def runtime_state(self) -> dict:
        """The masks set after construction, which change what the model computes
        but are not parameters: ``skeleton_mask`` and ``pinned_mask`` (boolean
        ``[cause, lag(L..0), effect]``, from :meth:`set_skeleton_mask` /
        :meth:`set_pinned_mask`) and ``ar_keep`` (float ``[target, lag(L..1)]``,
        from :meth:`set_ar_forbidden`); None when unset.

        They are also saved in :meth:`state_dict` (as its ``_extra_state``, a
        dict of tensors or None rather than a tensor) and restored by
        :meth:`load_state_dict`. A state dict saved without them (by
        the class before GRACE dropped Lightning) leaves the model's masks as they
        are, with a warning: restore them with :meth:`load_runtime_state`.
        """
        out = {}
        for key in self.RUNTIME_STATE_KEYS:
            value = getattr(self, "_" + key)
            out[key] = None if value is None else value.detach().cpu().clone()
        return out

    def load_runtime_state(self, state: dict) -> None:
        """Set the masks from a :meth:`runtime_state` dict. For a model saved by
        the class before GRACE dropped Lightning, the dict is
        ``{"skeleton_mask": old._skeleton_mask, "pinned_mask": old._pinned_mask,
        "ar_keep": old._ar_keep}``."""
        keys = set(self.RUNTIME_STATE_KEYS)
        if set(state) != keys:
            raise ValueError(
                f"runtime state needs exactly the keys {sorted(keys)}, "
                f"got {sorted(state)}"
            )
        m, Lp1 = self.num_vars, self.max_lag + 1
        shapes = {
            "skeleton_mask": ((m, Lp1, m), torch.bool),
            "pinned_mask": ((m, Lp1, m), torch.bool),
            "ar_keep": ((m, Lp1 - 1), torch.float32),
        }
        new = {}
        for key, (shape, dtype) in shapes.items():
            value = state[key]
            if value is not None:
                value = torch.as_tensor(value).detach().cpu().clone().to(dtype)
                if tuple(value.shape) != shape:
                    raise ValueError(
                        f"runtime state {key!r} has shape {tuple(value.shape)}, "
                        f"expected {shape}"
                    )
            new[key] = value
        if new["ar_keep"] is not None and not self.ar_path:
            raise ValueError("runtime state 'ar_keep' needs ar_path=True")
        for key, value in new.items():
            setattr(self, "_" + key, value)

    def get_extra_state(self):  # noqa: D102 - saved in state_dict()
        return {"runtime_state": self.runtime_state()}

    def set_extra_state(self, state):  # noqa: D102 - restored by load_state_dict()
        self.load_runtime_state(state["runtime_state"])

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, *args
    ):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, *args
        )
        # Keyed on the state dict, not missing_keys: torch only lists a missing
        # extra state when _load_from_state_dict gets strict=True (load_state_dict
        # always passes True, other callers need not).
        key = prefix + "_extra_state"
        if key not in state_dict:  # saved before the masks were part of the state
            if key in missing_keys:
                missing_keys.remove(key)
            warnings.warn(
                "the state dict holds no skeleton / pinned / AR masks (saved by the "
                "Lightning-based GatedCausalDiscovery?), so the model keeps the masks "
                "it has now; restore the saved model's masks with load_runtime_state",
                UserWarning,
                stacklevel=_caller_outside_torch(),
            )

    def _pin(self, log_alpha: torch.Tensor) -> None:
        """Open the pinned gates of ``log_alpha`` in place (after the masks)."""
        if self._pinned_mask is None:
            return
        pin = self._pinned_mask.to(log_alpha.device) & self.gate_mask
        if self._skeleton_mask is not None:
            pin = pin & self._skeleton_mask.to(log_alpha.device)
        log_alpha[pin] = 1e10


# ---------------------------------------------------------------------------
# StabilitySelector
# ---------------------------------------------------------------------------


class StabilitySelector:
    """Stability Selection over a grid of L0 penalty strengths.

    Runs GatedCausalDiscovery for each lambda and records which gates are active.
    Stability score = fraction of runs where each gate is active.
    """

    def __init__(
        self,
        num_vars: int,
        max_lag: int,
        lambda_grid: Optional[np.ndarray] = None,
        n_subsamples: int = 1,
        subsample_frac: float = 0.8,
        skeleton: Optional[np.ndarray] = None,
        use_skeleton_mask: bool = False,
        model_kwargs: Optional[dict] = None,
        normalize_l0: bool = True,
        warm_start: bool = True,
        warm_start_epochs: Optional[int] = 75,
        seed: Optional[int] = None,
    ):
        self.num_vars = num_vars
        self.max_lag = max_lag
        self.lambda_grid = (
            lambda_grid if lambda_grid is not None else np.logspace(-3, 0, 20)
        )
        self.n_subsamples = n_subsamples
        self.subsample_frac = subsample_frac
        self.skeleton = skeleton
        self.use_skeleton_mask = use_skeleton_mask
        self.model_kwargs = model_kwargs or {}
        self.normalize_l0 = normalize_l0
        self.warm_start = warm_start
        self.warm_start_epochs = warm_start_epochs
        self.seed = seed

        # Extract max_lags_per_pair for hard enforcement (pruning)
        # Default to 1 (single lag per pair) — matches real-world assumption
        mlpp = self.model_kwargs.get("max_lags_per_pair", 1)
        self.max_lags_per_pair = int(mlpp) if isinstance(mlpp, (int, float)) else mlpp

        # Results storage
        self._selections: List[np.ndarray] = (
            []
        )  # list of binary arrays [cause, lag, effect]
        # Last trained model, the warm start of the next run (earlier ones are
        # not kept: only their gate selections are needed).
        self._last_model: Optional[GatedCausalDiscovery] = None
        self._lambda_values: List[float] = []
        self._stability_scores: Optional[np.ndarray] = None

    def _prune_lags_per_pair(
        self, active: np.ndarray, values: np.ndarray
    ) -> np.ndarray:
        """Hard-enforce max_lags_per_pair by keeping top-K lags per (cause, effect).

        Parameters
        ----------
        active : numpy.ndarray
            Binary array with shape [cause, lag, effect] to prune
            in-place.
        values : numpy.ndarray
            Continuous values with shape [cause, lag, effect] used to
            rank lags.

        Returns
        -------
        numpy.ndarray
            The active array with excess lags zeroed out.
        """
        mlpp = self.max_lags_per_pair
        if mlpp is None:
            return active
        d, L, d2 = active.shape
        for i in range(d):
            for j in range(d2):
                lags_on = np.where(active[i, :, j] > 0)[0]
                if isinstance(mlpp, np.ndarray):
                    k = int(mlpp[i, j])
                else:
                    k = int(mlpp)
                if len(lags_on) > k:
                    # Keep top-K by value, zero rest
                    ranked = sorted(
                        lags_on,
                        key=lambda lag: values[i, lag, j],
                        reverse=True,
                    )
                    for lag_idx in ranked[k:]:
                        active[i, lag_idx, j] = 0
        return active

    def run(
        self,
        dataset: TensorDataset,
        max_epochs: int = 200,
        batch_size: int = 64,
        device: Optional[str] = None,
        patience: int = 20,
        verbose: bool = True,
        early_terminate_zero: int = 3,
    ):
        """Run full stability selection.

        Parameters
        ----------
        dataset : torch.utils.data.TensorDataset
            Dataset with shape [N, num_vars, max_lag+1].
        max_epochs : int
            Maximum training epochs per run.
        batch_size : int
            Training batch size.
        device : str or None
            Accelerator: 'cuda', 'cpu', 'mps', 'auto', or None for
            auto-detect.
        patience : int
            Early stopping patience.
        verbose : bool
            Print summary.
        early_terminate_zero : int
            Stop after this many consecutive lambdas with zero active
            edges (higher lambda only makes it sparser). Set 0 to
            disable.
        """
        gd = _facade()
        if device is None or device == "auto":
            accelerator = gd._detect_accelerator()
        else:
            accelerator = device

        self._selections = []
        self._last_model = None
        self._lambda_values = []

        if self.seed is not None:
            seed_everything(self.seed)

        full_data = dataset.tensors[0]
        N = full_data.shape[0]
        n_sub = max(int(N * self.subsample_frac), self.max_lag + 2)

        # Sort lambda grid ascending (low → high penalty)
        lambda_sorted = np.sort(self.lambda_grid)

        total_runs = len(lambda_sorted) * self.n_subsamples
        if verbose:
            print(
                f"Stability Selection: {len(lambda_sorted)} lambdas x "
                f"{self.n_subsamples} subsamples = {total_runs} max runs"
            )
            print(
                f"  accelerator={accelerator}, max_epochs={max_epochs}, "
                f"patience={patience}"
            )

        consecutive_zero = 0
        runs_done = 0

        for li, lam in enumerate(lambda_sorted):
            # Early termination: if last N consecutive lambdas gave zero edges, stop
            if early_terminate_zero > 0 and consecutive_zero >= early_terminate_zero:
                skipped = (len(lambda_sorted) - li) * self.n_subsamples
                if verbose:
                    print(
                        f"  Early stop: {consecutive_zero} consecutive lambdas "
                        f"with 0 edges. Skipping {skipped} remaining runs."
                    )
                break

            all_zero_this_lambda = True

            for si in range(self.n_subsamples):
                # Subsample
                if self.n_subsamples > 1 or self.subsample_frac < 1.0:
                    idx = torch.randperm(N)[:n_sub]
                    sub_data = gd.TensorDataset(full_data[idx])
                else:
                    sub_data = dataset

                loader = gd.DataLoader(sub_data, batch_size=batch_size, shuffle=True)

                # Compute steps per epoch for L0 normalization
                steps = math.ceil(len(sub_data) / batch_size)

                # Create model
                model = gd.GatedCausalDiscovery(
                    num_vars=self.num_vars,
                    max_lag=self.max_lag,
                    lambda_l0=float(lam),
                    normalize_l0=self.normalize_l0,
                    steps_per_epoch=steps,
                    **self.model_kwargs,
                )

                # Optionally initialize from skeleton
                if self.skeleton is not None:
                    model.init_from_skeleton(self.skeleton)
                    if self.use_skeleton_mask:
                        model.set_skeleton_mask(self.skeleton)

                # Warm-start: copy encoder + decoders + gates from previous model
                is_warm = False
                if self.warm_start and self._last_model is not None:
                    prev = self._last_model
                    with torch.no_grad():
                        if hasattr(model, "encoder"):
                            model.encoder.load_state_dict(prev.encoder.state_dict())
                        else:
                            model.W.copy_(prev.W)
                            model.bias.copy_(prev.bias)
                        model.decoders.load_state_dict(prev.decoders.state_dict())
                        model.log_alpha.copy_(prev.log_alpha)
                    is_warm = True

                # Determine epochs (reduced for warm-started runs)
                run_epochs = max_epochs
                if is_warm and self.warm_start_epochs is not None:
                    run_epochs = self.warm_start_epochs

                gd.fit_model(
                    model,
                    loader,
                    max_epochs=run_epochs,
                    accelerator=accelerator,
                    monitor="train_loss",
                    patience=patience,
                    deterministic=self.seed is not None,
                )

                # Record active gates
                gates = model.get_gate_values()  # [cause, lag, effect]
                active = (gates > 0.5).astype(np.int8)
                active = self._prune_lags_per_pair(active, gates)
                self._selections.append(active)
                self._lambda_values.append(float(lam))

                n_active = int(active.sum())
                if n_active > 0:
                    all_zero_this_lambda = False

                # Keep the model on CPU for the next warm start
                self._last_model = model.cpu()

                runs_done += 1
                if verbose:
                    print(
                        f"  [{runs_done}/{total_runs}] λ={lam:.4e}  "
                        f"active_edges={n_active}"
                    )

            if all_zero_this_lambda:
                consecutive_zero += 1
            else:
                consecutive_zero = 0

        # Compute stability scores with informative-run scoring:
        # only count runs where ≥1 edge is active.
        # This prevents high-λ runs with zero edges from diluting true edge scores.
        selections_arr = np.stack(
            self._selections, axis=0
        )  # [runs, cause, lag, effect]
        informative_mask = selections_arr.sum(axis=(1, 2, 3)) > 0
        self._n_informative = int(informative_mask.sum())
        if self._n_informative > 0:
            self._stability_scores = selections_arr[informative_mask].mean(axis=0)
        else:
            self._stability_scores = np.zeros_like(selections_arr[0])

        if verbose:
            print(
                f"\nStability selection complete ({runs_done} runs, "
                f"{self._n_informative} informative)."
            )

    def get_stability_scores(self) -> np.ndarray:
        """Return stability scores in [cause, effect, lag] with lag 0..max_lag."""
        assert self._stability_scores is not None, "Must call run() first"
        arr = self._stability_scores  # [cause, lag(L..0), effect]
        return np.transpose(arr[:, ::-1, :], (0, 2, 1)).copy()

    def get_graph(self, threshold: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
        """Return (G_bin, scores) in [cause, effect, lag] with lag 0..max_lag.

        Parameters
        ----------
        threshold : float
            Stability threshold (Meinshausen and Buhlmann recommend
            0.6-0.9).

        Returns
        -------
        G_bin : numpy.ndarray
            Binary graph with shape [cause, effect, lag] as int8.
        scores : numpy.ndarray
            Stability scores with shape [cause, effect, lag].
        """
        scores = self.get_stability_scores()
        G_bin = (scores >= threshold).astype(np.int8)

        # Post-hoc hard enforcement of max_lags_per_pair
        # scores/G_bin are [cause, effect, lag] — transpose to [cause, lag, effect]
        # for _prune_lags_per_pair, then transpose back
        if self.max_lags_per_pair is not None:
            G_t = np.transpose(G_bin, (0, 2, 1))  # [cause, lag, effect]
            s_t = np.transpose(scores, (0, 2, 1))  # [cause, lag, effect]
            G_t = self._prune_lags_per_pair(G_t, s_t)
            G_bin = np.transpose(G_t, (0, 2, 1)).copy()

        return G_bin, scores

    def expected_false_positives(self, threshold: float) -> float:
        """Upper bound on expected false positives (Meinshausen & Buhlmann 2010).

        Bound::

            E[FP] <= q^2 / ((2*pi_thr - 1) * |Lambda|)

        where ``q`` = average number of selected edges per informative run
        and ``Lambda`` = number of informative runs.

        Parameters
        ----------
        threshold : float
            Stability threshold used to compute the bound.

        Returns
        -------
        float
            Upper bound on expected number of false positives.
        """
        assert self._selections, "Must call run() first"
        # Use informative runs only (consistent with scoring)
        selections_arr = np.stack(self._selections, axis=0)
        informative_mask = selections_arr.sum(axis=(1, 2, 3)) > 0
        n_informative = int(informative_mask.sum())
        if n_informative == 0:
            return 0.0
        q = np.mean([s.sum() for s in np.array(self._selections)[informative_mask]])
        denom = (2 * threshold - 1) * n_informative
        if denom <= 0:
            return float("inf")
        return q**2 / denom

    def plot_stability_path(self, var_names: Optional[List[str]] = None):
        """Plot stability path: edge count vs lambda.

        Parameters
        ----------
        var_names : list of str or None
            Variable names for axis labels.

        Returns
        -------
        matplotlib.figure.Figure
            Figure with edge count and stability score plots.
        """
        import matplotlib.pyplot as plt

        from ..result import _resolve_var_names

        assert self._selections, "Must call run() first"

        # Group selections by lambda
        lam_to_counts: dict[float, list[int]] = {}
        for sel, lam in zip(self._selections, self._lambda_values):
            lam_to_counts.setdefault(lam, []).append(int(sel.sum()))

        lambdas_sorted = sorted(lam_to_counts.keys())
        mean_counts = [np.mean(lam_to_counts[l]) for l in lambdas_sorted]  # noqa: E741

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: edge count vs lambda
        ax = axes[0]
        ax.plot(lambdas_sorted, mean_counts, "o-", markersize=4)
        ax.set_xscale("log")
        ax.set_xlabel("L0 penalty (λ)")
        ax.set_ylabel("Number of active edges")
        ax.set_title("Edge Count vs L0 Penalty")
        ax.grid(True, alpha=0.3)

        # Right: stability scores heatmap
        ax = axes[1]
        scores = self.get_stability_scores()  # [cause, effect, lag]
        d, _, L = scores.shape
        # Flatten to [cause*lag, effect] for visualization
        scores_flat = scores.reshape(d, -1).T  # [effect*lag, cause]

        labels = _resolve_var_names(var_names, [f"X{i}" for i in range(d)])
        lag_labels = []
        for e in range(d):
            for lag in range(L):
                lag_labels.append(f"{labels[e]}_L{lag}")

        # Only show edges with score > 0
        nonzero_mask = scores_flat.max(axis=1) > 0
        if nonzero_mask.any():
            scores_show = scores_flat[nonzero_mask]
            labels_show = [
                lag_labels[i] for i in range(len(lag_labels)) if nonzero_mask[i]
            ]
            im = ax.imshow(scores_show, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
            ax.set_xticks(range(d))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_yticks(range(len(labels_show)))
            ax.set_yticklabels(labels_show, fontsize=7)
            plt.colorbar(im, ax=ax, label="Stability Score")
        ax.set_title("Stability Scores")
        ax.set_xlabel("Cause Variable")

        plt.tight_layout()
        return fig
