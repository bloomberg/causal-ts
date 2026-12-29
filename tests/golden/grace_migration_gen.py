# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regenerate ``tests/golden/grace_migration.pt``: what the CHANGELOG's migration
recipe reads from a ``GatedCausalDiscovery`` of the PyTorch Lightning version of
GRACE (its real ``hparams``, which leave out ``max_lags_per_pair``, the
``_max_lags_scalar`` / ``_max_lags_tensor`` attributes, the masks and the state
dict), with a fixed input and that model's training loss and outputs on it (see
``test_changelog_migration_recipe_on_a_lightning_model`` in
``tests/test_grace_lightning_golden.py``). One model has a scalar
``max_lags_per_pair`` other than the default 1, one an array; both have a
lag-group penalty, so a lost ``max_lags_per_pair`` changes the loss.

It needs a checkout from before GRACE dropped Lightning (causalts 0.29.0 or
earlier, e.g. ``git archive v0.29.0 causalts | tar -x -C /some/dir``) and pytorch-lightning installed::

    PYTHONPATH=/some/dir python -P tests/golden/grace_migration_gen.py

The first output line shows which ``causalts`` was imported (check it is the
old checkout) and the second the model's base class (Lightning's). Not
collected by pytest.
"""

import os

import numpy as np
import torch

import causalts
from causalts.grace.gated_discovery import GatedCausalDiscovery

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = {
    "scalar": dict(max_lags_per_pair=2),
    "array": dict(max_lags_per_pair=np.array([[1, 2, 1], [2, 1, 1], [1, 1, 2]])),
}


def train_loss_and_outputs(model, x):
    """The training-mode loss on ``x`` (its Hard-Concrete draw seeded), then the
    eval-mode outputs."""
    model.train()
    torch.manual_seed(1)
    with torch.no_grad():
        mu, sigma = model(x)
        loss = model.get_loss(mu, sigma, x)[0]
    model.eval()
    with torch.no_grad():
        mu, sigma = model(x)
    return loss, mu, sigma


if __name__ == "__main__":
    print(causalts.__file__)
    print(GatedCausalDiscovery.__mro__[1])
    out = {}
    for i, (name, extra) in enumerate(CONFIGS.items()):
        torch.manual_seed(i)
        model = GatedCausalDiscovery(
            num_vars=3, max_lag=2, hidden_size=4, decoder_hidden=4,
            lambda_lag_group=0.5, **extra,
        )  # fmt: skip
        with torch.no_grad():
            model.log_alpha.uniform_(0.5, 3.0)  # lags open: the penalty bites
        skeleton = np.ones((3, 3, 3))
        skeleton[0, 1, 2] = 0
        model.set_skeleton_mask(skeleton)
        x = torch.randn(16, 3, 3, generator=torch.Generator().manual_seed(i))
        loss, mu, sigma = train_loss_and_outputs(model, x)
        hparams = dict(model.hparams)
        assert "max_lags_per_pair" not in hparams
        out[name] = dict(
            hparams=hparams,
            max_lags_scalar=model._max_lags_scalar,
            max_lags_tensor=model._max_lags_tensor,
            skeleton_mask=model._skeleton_mask,
            pinned_mask=model._pinned_mask,
            ar_keep=model._ar_keep,
            state_dict={k: v.clone() for k, v in model.state_dict().items()},
            input=x,
            loss=loss,
            mu=mu,
            sigma=sigma,
        )
    torch.save(out, os.path.join(HERE, "grace_migration.pt"))
    print({k: sorted(v["hparams"]) for k, v in out.items()})
