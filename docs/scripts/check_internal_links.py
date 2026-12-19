# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check every internal link and anchor in the built HTML docs.

Usage (from the repository root, after building the HTML)::

    python docs/scripts/check_internal_links.py docs/_build/html

Sphinx's ``-W`` build already fails on unresolved roles and MyST links, but
raw HTML (the example gallery, the landing page) and ``#anchor`` fragments are
never checked. This walks every ``*.html`` page, follows each relative
``href``/``src`` and fails if the target file, or the ``id`` its fragment
names, does not exist. External URLs (anything with a scheme or ``//``) are
skipped; they are flaky in CI.
"""

import argparse
import posixpath
import sys
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

# Generated pages whose links are not ours to fix.
SKIP_PAGES = ("_static/", "_sources/", "_modules/", "genindex.html", "search.html")


class _Collector(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for key in ("id", "name"):
            if attrs.get(key) and (key == "id" or tag == "a"):
                self.ids.add(attrs[key])
        for key in ("href", "src"):
            if attrs.get(key) is not None:
                self.links.append((key, attrs[key], self.getpos()[0]))


def parse(page):
    collector = _Collector()
    collector.feed(page.read_text(encoding="utf-8", errors="replace"))
    return collector


def is_external(url):
    parts = urlsplit(url)
    return bool(parts.scheme or parts.netloc or url.startswith("//"))


def check(html_dir):
    html_dir = Path(html_dir).resolve()
    pages = sorted(html_dir.rglob("*.html"))
    parsed = {}

    def get(page):
        if page not in parsed:
            parsed[page] = parse(page)
        return parsed[page]

    problems = defaultdict(list)
    n_links = 0
    for page in pages:
        rel = page.relative_to(html_dir).as_posix()
        if rel.startswith(SKIP_PAGES):
            continue
        for _kind, url, line in get(page).links:
            if not url or is_external(url) or url.startswith(("mailto:", "data:")):
                continue
            n_links += 1
            parts = urlsplit(url)
            path, fragment = unquote(parts.path), unquote(parts.fragment)
            if path:
                target_rel = posixpath.normpath(
                    posixpath.join(posixpath.dirname(rel), path)
                )
                target = html_dir / target_rel
                if target.is_dir():
                    target = target / "index.html"
                if target_rel.startswith("..") or not target.exists():
                    problems[rel].append(f"line {line}: missing file {url}")
                    continue
            else:
                target = page
            if fragment and target.suffix == ".html":
                if fragment not in get(target).ids:
                    problems[rel].append(f"line {line}: missing anchor {url}")
    return n_links, problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("html_dir", type=Path)
    args = parser.parse_args(argv)
    n_links, problems = check(args.html_dir)
    n_bad = sum(len(v) for v in problems.values())
    for page, items in sorted(problems.items()):
        for item in items:
            print(f"{page}: {item}")
    print(f"Checked {n_links} internal links: {n_bad} broken.")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
