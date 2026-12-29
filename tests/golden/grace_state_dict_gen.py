# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regenerate ``tests/golden/grace_state_dicts.pt``: ``GatedCausalDiscovery``
state dicts saved by the PyTorch Lightning version of GRACE, with the
constructor arguments, a fixed input and that model's outputs on it (see
``test_lightning_state_dicts_load_into_the_new_class`` in
``tests/test_grace_lightning_golden.py``). Three cases also set the masks
that live outside the state dict (skeleton, pinned edges, forbidden own lags),
stored as ``runtime_state``.

It needs a checkout from before GRACE dropped Lightning (causalts 0.29.0 or
earlier, e.g. ``git archive v0.29.0 causalts | tar -x -C /some/dir``) and pytorch-lightning installed::

    PYTHONPATH=/some/dir python -P tests/golden/grace_state_dict_gen.py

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
SMALL = dict(num_vars=3, max_lag=2, hidden_size=8, decoder_hidden=8)
CONFIGS = {
    "scalar_max_lags": dict(SMALL, max_lags_per_pair=1, lambda_lag_group=0.1),
    "array_max_lags": dict(
        SMALL, max_lags_per_pair=[[1, 2, 1], [2, 1, 1], [1, 1, 2]], lambda_lag_group=0.1
    ),
    "ar_path": dict(SMALL, ar_path=True, ar_hidden=4, ar_exog_cols=1),
    "student_t": dict(SMALL, noise_model="student_t"),
    "nonlinear_encoder": dict(SMALL, nonlinear_encoder=True, encoder_hidden=4),
    "skeleton_mask": dict(SMALL),
    "pinned": dict(SMALL),
    "ar_forbidden": dict(SMALL, ar_path=True, ar_hidden=4),
}
# Masks set after construction, [cause, effect, lag] (d=3, lags 0..2): a
# restrictive skeleton, pinned edges inside it and forbidden own lags.
SKELETON = [(0, 1, 1), (1, 2, 2), (2, 0, 1), (0, 2, 1), (1, 0, 2)]
PINNED = [(0, 1, 1), (0, 2, 1)]
FORBIDDEN = [(1, 1, 1), (2, 2, 2)]
MASKS = {
    "skeleton_mask": dict(skeleton=SKELETON),
    "pinned": dict(skeleton=SKELETON, pinned=PINNED),
    "ar_forbidden": dict(skeleton=SKELETON, pinned=PINNED, forbidden=FORBIDDEN),
}


def cells(edges, d=3, lags=3):
    a = np.zeros((d, d, lags), dtype=bool)
    for c, e, lag in edges:
        a[c, e, lag] = True
    return a


def build(kwargs):
    kw = dict(kwargs)
    if isinstance(kw.get("max_lags_per_pair"), list):
        kw["max_lags_per_pair"] = np.array(kw["max_lags_per_pair"])
    return GatedCausalDiscovery(**kw)


if __name__ == "__main__":
    print(causalts.__file__)
    print(GatedCausalDiscovery.__mro__[1])
    out = {}
    for i, (name, kwargs) in enumerate(CONFIGS.items()):
        torch.manual_seed(i)
        model = build(kwargs)
        with torch.no_grad():  # move every parameter off its initial value
            for p in model.parameters():  # (the AR head's weights included)
                p.add_(0.3 * torch.randn_like(p))
        masks = MASKS.get(name, {})
        if "skeleton" in masks:
            model.set_skeleton_mask(cells(masks["skeleton"]))
        if "pinned" in masks:
            model.set_pinned_mask(cells(masks["pinned"]))
        if "forbidden" in masks:
            model.set_ar_forbidden(cells(masks["forbidden"]))
        model.eval()
        x = torch.randn(5, kwargs["num_vars"], kwargs["max_lag"] + 1)
        with torch.no_grad():
            mu, sigma = model(x)
        out[name] = dict(
            kwargs=kwargs,
            state_dict={k: v.clone() for k, v in model.state_dict().items()},
            input=x,
            mu=mu,
            sigma=sigma,
            gates=torch.from_numpy(model.get_gate_values().copy()),
            masks=masks,
            # the old class's attributes, as the CHANGELOG's migration reads them
            runtime_state={
                "skeleton_mask": model._skeleton_mask,
                "pinned_mask": model._pinned_mask,
                "ar_keep": model._ar_keep,
            },
        )
    torch.save(out, os.path.join(HERE, "grace_state_dicts.pt"))
    print({k: len(v["state_dict"]) for k, v in out.items()})
