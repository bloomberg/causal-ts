# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared input validation for the imputers."""


def check_unique_columns(df, caller):
    """Reject a frame with repeated column labels.

    The imputers address columns by label (``df[col]``), so a repeated label
    selects a DataFrame instead of a Series and fails later with an unrelated
    error. The output is labelled by column too, so silently renaming the
    labels would change what the caller gets back. Fail early and name the
    repeated labels instead.
    """
    if df.columns.is_unique:
        return
    dup = sorted(df.columns[df.columns.duplicated()].unique().tolist(), key=str)
    raise ValueError(
        f"{caller}: duplicate column name(s) {dup}; rename them before imputing."
    )
