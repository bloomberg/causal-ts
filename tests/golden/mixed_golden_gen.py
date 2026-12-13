# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Print the ``GOLDEN`` table of ``tests/test_cmiknn_mixed_golden.py``.

Run from the repository root::

    python tests/golden/mixed_golden_gen.py          # NumPy backend (the table)
    python tests/golden/mixed_golden_gen.py torch    # torch on CPU, for reports

Regenerate only after an intended change to the mixed estimator; the fused MSinf
kernel must reproduce the table recorded before it exactly.

Not collected by pytest (the file name does not start with ``test_``).
"""

import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))

from tests.test_cmiknn_mixed_golden import CONFIGS, run_case  # noqa: E402


def main():
    backend = sys.argv[1] if len(sys.argv) > 1 else "numpy"
    warnings.simplefilter("ignore")
    print("GOLDEN = {")
    for config in CONFIGS:
        print(f"    {config!r}: [")
        for p, s in run_case(config, backend):
            print(f"        ({p!r}, {s!r}),")
        print("    ],")
    print("}")


if __name__ == "__main__":
    main()
