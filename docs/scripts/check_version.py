# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fail if the version the docs show differs from the package version.

Usage (from the repository root)::

    python docs/scripts/check_version.py [--html docs/_build/html]

Compares ``release`` from ``docs/conf.py``, ``causalts.__version__`` imported
from the checkout and ``[project] version`` in ``pyproject.toml``. A stale
editable install (``pyproject.toml`` bumped without reinstalling) shows up
here as a mismatch. With ``--html`` it also checks that the built landing
page's footer shows that version.
"""

import argparse
import re
import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def pyproject_version(path=REPO_ROOT / "pyproject.toml"):
    """``version`` from the ``[project]`` table (no tomllib on Python 3.10)."""
    in_project = False
    for line in path.read_text(encoding="utf-8").splitlines():
        header = re.match(r"\s*\[([^\]]+)\]\s*$", line)
        if header:
            in_project = header.group(1).strip() == "project"
            continue
        m = re.match(r'\s*version\s*=\s*["\']([^"\']+)["\']', line)
        if in_project and m:
            return m.group(1)
    return None


def sphinx_release(conf=REPO_ROOT / "docs" / "conf.py"):
    return runpy.run_path(str(conf))["release"]


def package_version():
    sys.path.insert(0, str(REPO_ROOT))
    import causalts

    return causalts.__version__


def footer_version(html_dir):
    page = Path(html_dir) / "index.html"
    m = re.search(
        r'class="build-info">\s*Causal-TS\s+(\S+)', page.read_text(encoding="utf-8")
    )
    return m.group(1) if m else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--html", type=Path, help="built HTML directory")
    args = parser.parse_args(argv)

    found = {
        "docs/conf.py release": sphinx_release(),
        "causalts.__version__": package_version(),
        "pyproject.toml version": pyproject_version(),
    }
    if args.html:
        found["footer of index.html"] = footer_version(args.html)
    for name, value in found.items():
        print(f"{name:24s} {value}")
    if len(set(found.values())) != 1:
        print(
            "Version mismatch. Reinstall the package (pip install -e .) so "
            "its metadata matches pyproject.toml, then rebuild the docs.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
