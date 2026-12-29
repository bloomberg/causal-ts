# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regenerate ``tests/golden/grace_lightning.json`` from the PyTorch Lightning
version of GRACE (see ``tests/test_grace_lightning_golden.py``).

It needs a checkout from before GRACE dropped Lightning (causalts 0.29.0 or
earlier, e.g. ``git archive v0.29.0 causalts | tar -x -C /some/dir``) and pytorch-lightning installed. Run it with ``python -P`` so the current
directory and an editable install cannot shadow ``PYTHONPATH``::

    PYTHONPATH=/some/dir python -P tests/golden/grace_lightning_gen.py

It records each fit through Lightning's ``Trainer`` and writes the JSON next to
this file. The first output line shows which ``causalts`` was imported: check it
is the old checkout. Not collected by pytest.
"""

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the tests directory

from pytorch_lightning.callbacks import Callback  # noqa: E402
from test_grace_lightning_golden import fit_record, run_sites  # noqa: E402

import causalts  # noqa: E402
import causalts.grace.gated_discovery as gd  # noqa: E402

print(causalts.__file__)
fits = []
Trainer = gd.Trainer  # absent after the change: this needs the old checkout


class History(Callback):
    """The monitored metric at each epoch end, where EarlyStopping reads it."""

    def __init__(self, monitor):
        self.monitor, self.values = monitor, []

    def on_train_epoch_end(self, trainer, pl_module):
        self.values.append(float(trainer.callback_metrics[self.monitor]))


class RecordingTrainer(Trainer):
    def __init__(self, *args, callbacks=(), **kwargs):
        (stop,) = [c for c in callbacks if isinstance(c, gd.EarlyStopping)]
        self._history = History(stop.monitor)
        super().__init__(*args, callbacks=[*callbacks, self._history], **kwargs)

    def fit(self, model, *args, **kwargs):
        out = super().fit(model, *args, **kwargs)
        rec = fit_record(
            self.current_epoch, self.callback_metrics, model, self._history.values
        )
        fits.append(rec)
        return out


gd.Trainer = RecordingTrainer
golden = run_sites(gd, fits)
with open(os.path.join(HERE, "grace_lightning.json"), "w") as fh:
    json.dump(golden, fh, indent=1)
    fh.write("\n")
for site, rec in golden.items():
    print(site, [f["epochs"] for f in rec["fits"]])
