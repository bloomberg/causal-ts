# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for utility functions."""

import numpy as np
import pandas as pd
import pytest

from causalts.utils.helpers import evaluate_graph, pair_auroc, shd_2d, shd_3d
from causalts.utils.io import read_dataframe
from causalts.utils.linearity import check_linearity


def test_evaluate_graph_perfect_match():
    G = np.zeros((3, 3, 2), dtype=np.int8)
    G[0, 1, 1] = 1
    G[1, 2, 1] = 1
    metrics = evaluate_graph(G, G)
    assert metrics["F1"] == 1.0
    assert metrics["SHD"] == 0
    assert metrics["Precision"] == 1.0
    assert metrics["TPR"] == 1.0


def test_evaluate_graph_empty_vs_nonempty():
    G_true = np.zeros((3, 3, 2), dtype=np.int8)
    G_true[0, 1, 1] = 1
    G_est = np.zeros((3, 3, 2), dtype=np.int8)
    metrics = evaluate_graph(G_est, G_true)
    assert metrics["TPR"] == 0.0
    assert metrics["SHD"] > 0


def test_evaluate_graph_all_false_positives():
    G_true = np.zeros((3, 3, 2), dtype=np.int8)
    G_est = np.ones((3, 3, 2), dtype=np.int8)
    metrics = evaluate_graph(G_est, G_true)
    assert metrics["Precision"] < 0.5
    assert metrics["SHD"] > 0


_LEGACY_KEYS = (
    "TPR",
    "FPR",
    "Precision",
    "F1",
    "SHD",
    "SHD_pair",
    "F1_pair",
    "TPR_pair",
    "FPR_pair",
    "Precision_pair",
    "TP",
    "FP",
    "FN",
    "TN",
)


def _cases():
    """(name, G_est, G_true, exclude_self_loops) covering the interesting shapes."""
    d = 3
    perfect = np.zeros((d, d, 2), dtype=np.int8)
    perfect[0, 1, 1] = 1
    perfect[1, 2, 0] = 1

    empty = np.zeros((d, d, 2), dtype=np.int8)
    full = np.ones((d, d, 2), dtype=np.int8)

    selfloops = np.zeros((d, d, 2), dtype=np.int8)
    selfloops[0, 0, 1] = 1
    selfloops[0, 1, 0] = 1

    return [
        ("perfect", perfect, perfect, False),
        ("miss_all", empty, perfect, False),
        ("all_fp", full, empty, False),
        ("selfloops_kept", selfloops, perfect, False),
        ("selfloops_excluded", selfloops, perfect, True),
        ("no_lagged_slice", perfect[:, :, :1], perfect[:, :, :1], False),
    ]


def test_new_keys_do_not_disturb_existing_ones():
    """Additive only: every pre-existing key keeps its exact value."""
    for name, est, true, excl in _cases():
        m = evaluate_graph(est, true, exclude_self_loops=excl)
        # Recompute the legacy block the way it was computed before the
        # lag-resolved groups were added, and require an exact match.
        d = est.shape[0]
        mask = np.ones(est.shape, dtype=bool)
        for i in range(d):
            if excl:
                mask[i, i, :] = False
            else:
                mask[i, i, 0] = False
        e, t = est[mask].astype(bool), true[mask].astype(bool)
        tp = int(np.sum(e & t))
        fp = int(np.sum(e & ~t))
        fn = int(np.sum(~e & t))
        assert (m["TP"], m["FP"], m["FN"]) == (tp, fp, fn), name
        assert m["SHD"] == fp + fn, name
        for k in _LEGACY_KEYS:
            assert k in m, f"{name}: legacy key {k} disappeared"


def test_lag_groups_partition_the_pooled_counts():
    """lag0 + lagpos must sum to the pooled directed counts."""
    for name, est, true, excl in _cases():
        m = evaluate_graph(est, true, exclude_self_loops=excl)
        for c in ("TP", "FP", "FN"):
            assert m[f"{c}_lag0"] + m[f"{c}_lagpos"] == m[c], f"{name}: {c}"


def test_lag0_adjacency_hand_computed():
    """3-node graph small enough to verify by eye.

    Truth is X0 -> X1 at lag 0. The estimate returns it unoriented, as a
    symmetric pair -- the exact case an o-o rendering produces.
    """
    true = np.zeros((3, 3, 1), dtype=np.int8)
    true[0, 1, 0] = 1
    est = np.zeros((3, 3, 1), dtype=np.int8)
    est[0, 1, 0] = 1
    est[1, 0, 0] = 1

    m = evaluate_graph(est, true)

    # Directed: the mirrored cell is a false positive.
    assert (m["TP_lag0"], m["FP_lag0"], m["FN_lag0"]) == (1, 1, 0)
    # Adjacency: one pair, counted once, correct.
    assert (m["TP_lag0_adj"], m["FP_lag0_adj"], m["FN_lag0_adj"]) == (1, 0, 0)
    assert m["F1_lag0_adj"] == 1.0

    # Dropping the edge instead costs the same SHD but the opposite F1 error.
    dropped = np.zeros((3, 3, 1), dtype=np.int8)
    m2 = evaluate_graph(dropped, true)
    assert m["SHD_lag0"] == m2["SHD_lag0"] == 1
    assert m2["F1_lag0_adj"] == 0.0


def test_lagpos_is_zero_when_there_is_no_lagged_slice():
    g = np.zeros((3, 3, 1), dtype=np.int8)
    g[0, 1, 0] = 1
    m = evaluate_graph(g, g)
    assert m["TP_lagpos"] == m["FP_lagpos"] == m["FN_lagpos"] == 0
    assert m["SHD_lagpos"] == 0


def test_evaluate_graph_rejects_string_arrays():
    marks = np.full((3, 3, 2), "", dtype="<U3")
    marks[0, 1, 0] = "o-o"
    gt = np.zeros((3, 3, 2), dtype=np.int8)
    with pytest.raises(TypeError, match="to_binary"):
        evaluate_graph(marks, gt)


def test_pair_auroc_perfect_ranking():
    gt = np.zeros((3, 3, 2), dtype=np.int8)
    gt[0, 1, 1] = 1
    score = np.zeros((3, 3, 2))
    score[0, 1, :] = 0.9  # true edge: high score
    score[0, 2, :] = 0.1  # non-edge: low score
    score[1, 2, :] = 0.2
    auc = pair_auroc(score, gt)
    assert auc == 1.0


def test_pair_auroc_inverted_ranking():
    gt = np.zeros((3, 3, 2), dtype=np.int8)
    gt[0, 1, 1] = 1
    score = np.full((3, 3, 2), 0.9)
    score[0, 1, :] = 0.1  # true edge: lowest score of all pairs (inverted)
    auc = pair_auroc(score, gt)
    assert auc == 0.0


def test_pair_auroc_none_when_single_class():
    gt = np.zeros((3, 3, 2), dtype=np.int8)  # no true edges among off-diagonal pairs
    score = np.random.default_rng(0).random((3, 3, 2))
    assert pair_auroc(score, gt) is None


def test_pair_auroc_self_loops_included_and_nan_scores_zeroed():
    gt = np.zeros((2, 2, 2), dtype=np.int8)
    gt[0, 0, 1] = 1  # self-loop is the only true edge
    score = np.zeros((2, 2, 2))
    score[0, 0, 1] = 0.9
    score[1, 1, :] = np.nan  # treated as 0
    score[0, 1, 0] = 0.5
    # Excluding self-loops leaves no positive pair.
    assert pair_auroc(score, gt) is None
    # Including them: positive (0.9) outranks all three negatives (0.5, 0, 0).
    assert pair_auroc(score, gt, exclude_self_loops=False) == 1.0


@pytest.mark.parametrize(
    "value, dtype",
    [(0.7, np.float64), (256, np.int64), (-1, np.int64)],
    ids=["score in (0, 1)", "int8 wraparound", "negative mark"],
)
def test_evaluate_graph_rejects_non_binary_graphs(value, dtype):
    # Casting these to int8 would score 0.7 and 256 as "no edge".
    gt = np.zeros((2, 2, 2), dtype=int)
    gt[0, 1, 1] = 1
    est = np.zeros((2, 2, 2), dtype=dtype)
    est[0, 1, 1] = value
    with pytest.raises(ValueError, match="binary graph"):
        evaluate_graph(est, gt)
    with pytest.raises(ValueError, match="binary graph"):
        evaluate_graph(gt, est)


def test_evaluate_graph_shape_mismatch_raises_value_error():
    gt = np.zeros((2, 2, 2), dtype=int)
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_graph(np.zeros((3, 3, 2)), gt)


def test_evaluate_graph_accepts_bool_and_float_binary_graphs():
    gt = np.zeros((2, 2, 2), dtype=int)
    gt[0, 1, 1] = 1
    assert evaluate_graph(gt.astype(bool), gt)["TP"] == 1
    assert evaluate_graph(gt.astype(float), gt)["TP"] == 1


def test_check_linearity_on_linear_data():
    rng = np.random.default_rng(42)
    T = 300
    x = rng.standard_normal(T)
    y = 0.8 * x + 0.2 * rng.standard_normal(T)
    df = pd.DataFrame({"X": x, "Y": y})
    result = check_linearity(df, alpha=0.05)
    assert isinstance(result, dict)
    assert "fraction_nonlinear" in result
    assert result["fraction_nonlinear"] == 0.0


def test_check_linearity_on_nonlinear_data():
    rng = np.random.default_rng(42)
    T = 200
    x = rng.standard_normal(T)
    y = np.sin(3 * x) + 0.1 * rng.standard_normal(T)
    df = pd.DataFrame({"X": x, "Y": y})
    result = check_linearity(df, alpha=0.05)
    assert isinstance(result, dict)
    assert "fraction_nonlinear" in result
    assert result["fraction_nonlinear"] > 0


def test_shd_3d_single_counting_keeps_lagged_links_apart():
    """lagged slices were symmetrised and halved like lag 0."""
    true = np.zeros((2, 2, 2), dtype=int)
    true[0, 1, 1] = true[1, 0, 1] = true[0, 0, 1] = 1  # two cross links, a self-loop
    est = np.zeros_like(true)
    for double in (True, False):
        got = shd_3d(true, est, double_for_anticausal=double)
        assert got == 3 and type(got) is int
    # A mismatch counts once whatever the dtype (uint8 1 - 0 vs 0 - 1 wraps to 255).
    assert shd_3d(true.astype(np.uint8), est.astype(np.uint8)) == 3
    assert shd_3d(est.astype(np.uint8), true.astype(np.uint8)) == 3
    # Boolean graphs: numpy has no boolean subtract, so plain subtraction raises.
    for double in (True, False):
        assert shd_3d(true.astype(bool), est.astype(bool), double) == 3
    # One 2-D slice: X0<->X1 is one pair in single mode, two links in double mode.
    t2, e2 = true[:, :, 1].astype(bool), est[:, :, 1].astype(bool)
    assert shd_2d(t2, e2, True) == 3 and shd_2d(t2, e2, False) == 2
    # Shapes that cannot broadcast raise.
    with pytest.raises(ValueError):
        shd_3d(true, np.zeros((2, 2, 3), dtype=int))
    with pytest.raises(ValueError):
        shd_2d(t2, np.zeros((3, 3), dtype=bool))


def test_shd_3d_single_counting_merges_lag0_directions():
    true = np.zeros((3, 3, 2), dtype=int)
    true[0, 1, 0] = 1
    reversed_ = np.zeros_like(true)
    reversed_[1, 0, 0] = 1
    assert shd_3d(true, reversed_, double_for_anticausal=True) == 2
    assert shd_3d(true, reversed_, double_for_anticausal=False) == 1
    both = true.copy()
    both[1, 0, 0] = 1
    assert shd_3d(true, both, double_for_anticausal=False) == 1
    # A lag-0 self-loop has no mirror: it counts once, not half.
    loop = np.zeros((3, 3), dtype=int)
    loop[2, 2] = 1
    assert shd_2d(np.zeros((3, 3), dtype=int), loop, double_for_anticausal=False) == 1


def test_shd_3d_empty_lag_axis():
    empty = np.zeros((2, 2, 0), dtype=int)
    assert shd_3d(empty, empty, double_for_anticausal=False) == 0
    assert shd_3d(empty, empty, double_for_anticausal=True) == 0


def test_shd_rejects_broadcastable_but_unequal_shapes():
    with pytest.raises(ValueError, match=r"Shape mismatch: \(3, 3, 3\) vs \(3, 3, 1\)"):
        shd_3d(np.zeros((3, 3, 3), dtype=int), np.zeros((3, 3, 1), dtype=int))
    with pytest.raises(ValueError, match=r"Shape mismatch: \(3, 3, 1\) vs \(3, 3, 3\)"):
        shd_3d(np.zeros((3, 3, 1), dtype=int), np.zeros((3, 3, 3), dtype=int))
    with pytest.raises(ValueError, match=r"Shape mismatch: \(3, 3\) vs \(3, 1\)"):
        shd_2d(np.zeros((3, 3), dtype=int), np.zeros((3, 1), dtype=int))


@pytest.fixture
def labelled_csv(tmp_path):
    path = tmp_path / "labelled.csv"
    pd.DataFrame({"t": ["a", "b"], "0": [1.0, 2.0], "y": [3.0, 4.0]}).to_csv(
        path, index=False
    )
    return str(path)


def test_read_dataframe_index_col_by_name_or_position(labelled_csv):
    from causalts.utils.io import read_dataframe

    assert list(read_dataframe(labelled_csv).columns) == ["t", "0", "y"]
    by_name = read_dataframe(labelled_csv, index_col="t")
    assert list(by_name.columns) == ["0", "y"]
    assert list(by_name.index) == ["a", "b"]
    assert list(read_dataframe(labelled_csv, index_col=2).columns) == ["t", "0"]
    # A name is matched before a position: "0" is the column called "0".
    assert list(read_dataframe(labelled_csv, index_col="0").columns) == ["t", "y"]


@pytest.mark.parametrize("index_col", ["missing", 3, -1, "1.0"])
def test_read_dataframe_rejects_an_index_col_the_file_lacks(labelled_csv, index_col):
    from causalts.utils.io import IndexColumnError, read_dataframe

    with pytest.raises(IndexColumnError, match=r"the columns are \['t', '0', 'y'\]"):
        read_dataframe(labelled_csv, index_col=index_col)


def test_read_dataframe_index_col_on_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    from causalts.utils.io import read_dataframe

    path = tmp_path / "d.parquet"
    pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "x": [1.0, 2.0]}).to_parquet(
        path, index=False
    )
    df = read_dataframe(str(path), index_col="date")
    assert list(df.columns) == ["x"]
    assert list(df.index) == ["2024-01-01", "2024-01-02"]


@pytest.mark.parametrize(
    "suffix,kwargs",
    [
        (".csv.gz", {}),
        (".csv.bz2", {}),
        (".tsv", {"sep": "\t"}),
    ],
)
def test_read_dataframe_compressed_csv_and_tsv(tmp_path, suffix, kwargs):
    # Compressed CSVs and TSVs read like plain CSVs.
    df = pd.DataFrame(np.arange(6).reshape(3, 2), columns=["x", "y"])
    path = tmp_path / f"d{suffix}"
    df.to_csv(path, index=False, **kwargs)
    pd.testing.assert_frame_equal(read_dataframe(str(path)), df)


def test_read_dataframe_rejects_parquet_gz(tmp_path):
    # A compression suffix does not make .parquet.gz supported.
    df = pd.DataFrame(np.arange(6).reshape(3, 2), columns=["x", "y"])
    path = tmp_path / "d.parquet.gz"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unsupported file format"):
        read_dataframe(str(path))


def test_pair_auroc_shape_mismatch_gets_a_clear_error():
    gt = np.zeros((3, 3, 2), dtype=int)
    gt[0, 1, 1] = 1
    with pytest.raises(ValueError, match="same variables"):
        pair_auroc(np.zeros((4, 4, 2)), gt)
    with pytest.raises(ValueError, match="same variables"):
        pair_auroc(np.zeros((3, 3)), gt)
    # Different lag counts over the same variables still work, as before.
    assert pair_auroc(np.random.default_rng(0).random((3, 3, 4)), gt) is not None
