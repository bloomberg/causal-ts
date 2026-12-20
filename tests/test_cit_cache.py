# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The CI test cache reads back exactly the floats it wrote."""

import numpy as np

from causalts.ci_tests.cit_test import _read_cache_csv


def test_cache_csv_round_trips_floats_exactly(tmp_path):
    # pandas < 3 reads this one as 1.11295613162688e-48 by default.
    p = 1.1129561316268801e-48
    f = tmp_path / "c.csv"
    f.write_text(f"key,param_hash,pval,stats\nk,h,{p!r},0.5\nk2,h,nan,\n")
    df = _read_cache_csv(f)
    assert df["pval"][0] == p and df["stats"][0] == 0.5
    assert np.isnan(df["pval"][1]) and np.isnan(df["stats"][1])
