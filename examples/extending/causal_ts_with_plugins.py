# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``causal-ts`` command line with the example plugins registered.

Use it in place of ``causal-ts``::

    python examples/extending/causal_ts_with_plugins.py discover data.csv \\
        --algorithm cdnots --ci-test rank-parcorr --max-lag 3
"""

import os
import sys


def main(argv=None):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import my_algorithm  # noqa: F401  registers "past-ci"
    import my_ci_test  # noqa: F401  registers "rank-parcorr"

    # Import the CLI only now: it reads the CI-test and algorithm names once,
    # when it is first imported.
    from causalts.cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    main()
