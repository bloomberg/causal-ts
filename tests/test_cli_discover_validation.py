# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``discover`` checks its options before running."""

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from causalts.cli import main


@pytest.fixture
def csv(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 3))
    x[1:, 1] += 0.8 * x[:-1, 0]
    path = tmp_path / "d.csv"
    pd.DataFrame(x, columns=["a", "b", "c"]).to_csv(path, index=False)
    return path


def _discover(tmp_path, csv, *args):
    out = tmp_path / "out"
    res = CliRunner().invoke(
        main, ["-o", str(out), "discover", str(csv), "--max-lag", "1", *args]
    )
    return res, out


@pytest.mark.parametrize(
    "args, hint, match",
    [
        (["--validate", "--n-bootstrap", "0"], "--n-bootstrap", "positive integer"),
        (["--validate", "--window-frac", "0"], "--window-frac", "open interval"),
        (["--validate", "--window-frac", "1.5"], "--window-frac", "open interval"),
        (["--validate", "--window-frac", "nan"], "--window-frac", "open interval"),
        (["--validate", "--window-frac", "0.05"], "--window-frac", "minimum of 10"),
        (
            ["--algorithm", "cedar", "--target-var", "zz"],
            "--target-var",
            "'zz' is not a column",
        ),
    ],
)
def test_bad_option_is_a_usage_error_before_the_run(tmp_path, csv, args, hint, match):
    res, out = _discover(tmp_path, csv, *args)
    assert res.exit_code == 2, res.output
    assert hint in res.output and match in res.output
    # Nothing was run or written.
    assert not out.exists() or not any(out.iterdir())


def test_ground_truth_wrong_shape(tmp_path, csv):
    gt = tmp_path / "gt.npy"
    np.save(gt, np.zeros((3, 3)))
    res, out = _discover(tmp_path, csv, "--ground-truth", str(gt))
    assert res.exit_code == 2
    assert "--ground-truth" in res.output and "shape (3, 3)" in res.output
    assert not out.exists() or not any(out.iterdir())


def test_ground_truth_unreadable(tmp_path, csv):
    gt = tmp_path / "gt.npy"
    gt.write_text("not an array")
    res, _ = _discover(tmp_path, csv, "--ground-truth", str(gt))
    assert res.exit_code == 2
    assert "could not read" in res.output


def test_n_bootstrap_without_validate_is_still_ignored(tmp_path, csv):
    """Unchanged: --n-bootstrap and --window-frac only matter with --validate."""
    res, _ = _discover(tmp_path, csv, "--n-bootstrap", "0", "--window-frac", "2")
    assert res.exit_code == 0, res.output


def test_target_var_with_other_algorithm_warns_and_runs(tmp_path, csv):
    res, _ = _discover(tmp_path, csv, "--target-var", "zz")
    assert res.exit_code == 0, res.output
    assert "--target-var applies only to --algorithm cedar" in res.output


def test_ground_truth_npz_archive_is_named(tmp_path, csv):
    gt = tmp_path / "gt.npz"
    np.savez(gt, graph=np.zeros((3, 3, 2)))
    res, out = _discover(tmp_path, csv, "--ground-truth", str(gt))
    assert res.exit_code == 2
    assert ".npz archive" in res.output
    assert not out.exists() or not any(out.iterdir())


def test_ground_truth_valid_npy_still_scores(tmp_path, csv):
    gt = tmp_path / "gt.npy"
    g = np.zeros((3, 3, 2), dtype=int)
    g[0, 1, 1] = 1
    np.save(gt, g)
    res, out = _discover(tmp_path, csv, "--ground-truth", str(gt))
    assert res.exit_code == 0, res.output
    assert list(out.glob("*/metrics.json"))
