# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

sys.path.insert(0, os.path.abspath(".."))

project = "Causal-TS"
copyright = "2025-2026, Mohammad Fesanghary"
author = "Mohammad Fesanghary"
# Derive the version from the installed package so it never goes stale.
# NOTE: import the metadata helper under an alias — a bare ``version`` name
# would shadow Sphinx's own ``version`` config value with a function object
# and break the build (TypeError in inventory dump / smartquotes).
try:
    release = _pkg_version("causalts")
except PackageNotFoundError:
    release = "0.0.0"
version = release


def _git_short_sha():
    """Short SHA of the commit being built, or "" when it can't be found."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        # No git binary or not a checkout (e.g. an sdist): fall back to the
        # commit Read the Docs reports, if any.
        return os.environ.get("READTHEDOCS_GIT_COMMIT_HASH", "")[:7]


git_short_sha = _git_short_sha()
# Landing-page footer ("Last updated: {sub-ref}`today`"): month and year only.
today_fmt = "%B %Y"

extensions = [
    "myst_nb",
    "sphinx_design",
    "autoapi.extension",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx.ext.mathjax",
]

# MyST configuration
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "attrs_inline",
    "dollarmath",
    "amsmath",
]
myst_heading_anchors = 3

# myst-nb: don't execute notebooks on build
nb_execution_mode = "off"

# sphinx-autoapi
autoapi_dirs = ["../causalts"]
autoapi_root = "api/autoapi"
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]
autoapi_python_class_content = "both"
autoapi_member_order = "groupwise"
autoapi_add_toctree_entry = False
# Deprecated shim that re-defines CIT_Base; documenting it makes every
# ``CIT_Base`` type reference ambiguous.
# ``cedar/legacy.py`` keeps the deprecated SYPI entry point for backward
# compatibility only. Private modules (leading underscore) are left in the
# build on purpose; they are not listed in the navigation (no
# ``private-members`` option). Names a public module only re-exports (e.g.
# ``plot_graph``) are not indexed without AutoAPI's ``imported-members``.
autoapi_ignore = ["*migrations*", "*/ci_tests/cit_base.py", "*/cedar/legacy.py"]
# ``design.card_legacy``: the index cards use the ``^^^``/``+++`` separators,
# which sphinx-design >= 0.8 deprecates in favour of ``card-header`` /
# ``card-footer``. Those directives don't exist before 0.8, and 0.8 needs
# Python >= 3.11, so the legacy syntax keeps the docs buildable on 3.10.
suppress_warnings = ["autoapi.python_import_resolution", "design.card_legacy"]

# Napoleon (numpy-style docstrings)
napoleon_numpy_docstring = True
napoleon_google_docstring = False
# Render ``Attributes`` docstring sections as ``:ivar:`` fields instead of
# ``.. attribute::`` directives. AutoAPI already documents dataclass fields as
# attributes, so the directive form registered every field twice ("duplicate
# object description") and made cross-references to them ambiguous.
napoleon_use_ivar = True
# The curated docs/api/*.md pages render autodoc entries without re-registering
# them; the autoapi pages stay the canonical cross-reference targets.
autodoc_default_options = {"no-index": True}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

master_doc = "index"

# HTML output
html_theme = "pydata_sphinx_theme"
# Page titles read "<page heading> — Causal-TS documentation".
html_title = "Causal-TS documentation"
html_short_title = "Causal-TS"
# Canonical <link rel="canonical">: Read the Docs supplies the default version's
# URL; local builds fall back to latest.
html_baseurl = os.environ.get(
    "READTHEDOCS_CANONICAL_URL", "https://causal-ts.readthedocs.io/en/latest/"
)
html_static_path = ["_static"]
html_css_files = ["css/custom.css", "css/home.css"]
html_logo = "_static/img/cts_.png"
html_favicon = "_static/img/favicon_.png"
html_show_sourcelink = False

# The announcement banner is raw HTML injected verbatim into *every* page, so a
# relative href only resolves from the root document -- from examples/index.html
# the old ``getting_started/index.html`` pointed at examples/getting_started/...
# and 404'd. The link target is filled in per page from ``pathto`` in
# ``_localize_announcement`` below; this literal is the root-relative fallback
# for the (unused) case where no context is present.
ANNOUNCEMENT_TARGET = "tutorial"
ANNOUNCEMENT_LEAD = (
    "🚀 New in v0.29 — PyTorch is optional (NumPy backend for every CI test), "
    "<code>CausalKnowledge</code>, multiple imputation, an HTML report and an "
    "interactive graph viewer."
)
ANNOUNCEMENT_HTML = (
    ANNOUNCEMENT_LEAD + " <a href='{link}'>Start with the new tutorial →</a>"
)

html_theme_options = {
    "announcement": ANNOUNCEMENT_HTML.format(link=f"{ANNOUNCEMENT_TARGET}.html"),
    "logo": {
        "text": "Causal-TS",
        "image_light": "_static/img/cts_.png",
        "image_dark": "_static/img/cts_.png",
    },
    "navbar_start": ["navbar-logo", "version-switcher"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["navbar-icon-links", "theme-switcher"],
    "navbar_persistent": ["search-field"],
    "back_to_top_button": True,
    "check_switcher": False,
    "switcher": {
        "json_url": "_static/switcher.json",
        # Match on the Read the Docs version *slug*, not the package version.
        # RTD serves exactly two versions here — /en/stable/ (built from the
        # release tag) and /en/latest/ (built from main) — so those slugs are
        # what switcher.json enumerates. Matching on ``release`` instead made
        # both builds report "0.26.0", which collapsed the dropdown to a single
        # entry with no route back from stable to latest.
        "version_match": os.environ.get("READTHEDOCS_VERSION") or "stable",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/bloomberg/causal-ts",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/causalts",
            "icon": "fa-brands fa-python",
            "type": "fontawesome",
        },
    ],
    "external_links": [],
    "navigation_with_keys": True,
    "show_toc_level": 2,
    "show_nav_level": 2,
    "footer_start": ["copyright", "prev-next"],
    "footer_end": ["build-info", "sphinx-version", "theme-version"],
    "primary_sidebar_end": [],
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "use_edit_page_button": True,
    "pygments_light_style": "friendly",
    "pygments_dark_style": "monokai",
}

html_sidebars = {
    "index": [],
    "getting_started/index": [],
}

html_context = {
    "github_user": "bloomberg",
    "github_repo": "causal-ts",
    "github_version": "main",
    "doc_path": "docs",
    # Shown in the footer by _templates/build-info.html.
    "git_short_sha": git_short_sha,
}


def _localize_announcement(app, pagename, templatename, context, doctree):
    """Rewrite the announcement link relative to the page being rendered.

    ``theme_announcement`` is dropped into the template as-is on every page, so
    the href has to be resolved per page rather than written once in the theme
    options.  ``pathto`` is the same helper the theme uses for its own links.
    """
    pathto = context.get("pathto")
    if pathto is None:
        return
    if pagename == ANNOUNCEMENT_TARGET:
        # Already there -- ``pathto`` would render a dead "#" self-link.
        context["theme_announcement"] = ANNOUNCEMENT_LEAD
        return
    context["theme_announcement"] = ANNOUNCEMENT_HTML.format(
        link=pathto(ANNOUNCEMENT_TARGET)
    )


def setup(app):
    _sync_notebooks(app)
    _no_attribute_fallback_for_type_fields(app)
    app.connect("html-page-context", _localize_announcement)
    app.connect("html-page-context", _fix_edit_page_source)


def _no_attribute_fallback_for_type_fields(app):
    """Stop bare words in parameter types from fuzzy-matching class attributes.

    Napoleon turns ``x : ndarray, shape (d, d, max_lag+1)`` into a type field,
    and the Python domain makes a ``class`` cross-reference of every word in it.
    When no class matches, Sphinx falls back to ``data`` and then to *any*
    attribute with that name in the whole package (searchmode 1), so ``d``
    linked to an unrelated dataclass field, or warned "more than one target
    found" when several classes have a ``d`` field. A word in a type field names
    a type, so keep the class and module-level ``data`` (type alias) lookups and
    drop only the attribute fallback for these fuzzy type references. Explicit
    roles such as :attr:`Foo.d` are unaffected.
    """
    from sphinx.domains.python import PythonDomain

    class _PythonDomain(PythonDomain):
        def resolve_xref(self, env, fromdocname, builder, typ, target, node, cont):
            if typ == "class" and node.get("refspecific"):
                mod, cls = node.get("py:module"), node.get("py:class")
                if not (
                    self.find_obj(env, mod, cls, target, "class", 1)
                    or self.find_obj(env, mod, cls, target, "data", 1)
                ):
                    return None
            return super().resolve_xref(
                env, fromdocname, builder, typ, target, node, cont
            )

    app.add_domain(_PythonDomain, override=True)


def _fix_edit_page_source(app, pagename, templatename, context, doctree):
    """Point "Edit on GitHub" at the real notebook, not its build-time copy.

    ``examples/*.ipynb`` and ``tutorial.ipynb`` are synced into the source
    tree from the repo root (see ``_sync_notebooks`` below) and are
    gitignored there. The theme's default edit-page template joins
    ``doc_path`` (``"docs/"``) with the page name, which for these pages
    produces a nonexistent ``docs/examples/*.ipynb`` / ``docs/tutorial.ipynb``
    URL that 404s. Their real home is the repo root, so clear ``doc_path``
    for them; every other page keeps the default.
    """
    if context.get("page_source_suffix") != ".ipynb":
        return
    if pagename == "tutorial" or pagename.startswith("examples/"):
        context["doc_path"] = ""


#: Notebooks live in the repo-root ``examples/`` directory so that relative
#: links between them work when browsing on GitHub or opening them in Jupyter.
#: Sphinx has a single source root (``docs/``), so anything outside it has no
#: docname -- and a symlink is no help, because myst resolves a link target to
#: its real path before calling ``path2doc``. Linking to a symlinked sibling
#: therefore produced a dead link and an ``Unknown source document`` warning.
#:
#: Copying the notebooks into the source tree at build time puts real files at
#: ``docs/examples/``, which gives them docnames and makes the plain relative
#: links resolve. The copies are gitignored; ``examples/`` stays canonical.
_NOTEBOOK_COPIES = [
    ("examples", "examples"),  # examples/*.ipynb -> docs/examples/*.ipynb
]


def _sync_notebooks(app):
    import shutil
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    for src_rel, dst_rel in _NOTEBOOK_COPIES:
        src_dir = repo_root / src_rel
        dst_dir = Path(app.srcdir) / dst_rel
        if not src_dir.is_dir():
            continue
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(src_dir.glob("*.ipynb")):
            dst = dst_dir / src.name
            # Replace a stale symlink (or an out-of-date copy) with the real file.
            if dst.is_symlink():
                dst.unlink()
            if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
                # A notebook links docs images as ../docs/_static/... so they
                # show on GitHub and in Jupyter; from the copy in docs/examples/
                # the same image is ../_static/...
                text = src.read_text(encoding="utf-8")
                dst.write_text(
                    text.replace("../docs/_static/", "../_static/"), encoding="utf-8"
                )
                shutil.copystat(src, dst)

    # tutorial.ipynb sits at the repo root and is referenced as ../tutorial
    tut_src = repo_root / "tutorial.ipynb"
    tut_dst = Path(app.srcdir) / "tutorial.ipynb"
    if tut_src.is_file():
        if tut_dst.is_symlink():
            tut_dst.unlink()
        if not tut_dst.exists() or tut_src.stat().st_mtime > tut_dst.stat().st_mtime:
            shutil.copy2(tut_src, tut_dst)
