# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Every public example notebook opens in Google Colab.

Each one starts with an "Open In Colab" badge linking to its own path on the
public repository, and has a setup cell that, only inside Colab, installs
causal-ts from the GitHub main ZIP with the extras the notebook's code needs.
Static checks only: the notebooks are parsed as JSON, never executed.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

BADGE_IMG = "https://colab.research.google.com/assets/colab-badge.svg"
COLAB_URL = "https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/"
MAIN_ZIP = "https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"
SETUP_MARKER = "# Running in Google Colab?"

# Notebooks published on the public repository. A badge on any other notebook
# would link to a page that does not exist.
PUBLIC_NOTEBOOKS = [
    "causalts/synthetic_data/synthetic_data.ipynb",
    "examples/agentic_discovery.ipynb",
    "examples/api_reference.ipynb",
    "examples/background_knowledge.ipynb",
    "examples/baseline_comparison.ipynb",
    "examples/beginners_guide.ipynb",
    "examples/cdnots_or_cdnots_plus.ipynb",
    "examples/cedar_benchmark.ipynb",
    "examples/cedar_deep_dive.ipynb",
    "examples/cedar_lag_selection.ipynb",
    "examples/ci_backends.ipynb",
    "examples/ci_test_comparison.ipynb",
    "examples/ci_test_selection.ipynb",
    "examples/custom_algorithm.ipynb",
    "examples/custom_ci_test.ipynb",
    "examples/dowhy_latent_confounders.ipynb",
    "examples/effect_estimation.ipynb",
    "examples/elbe_river.ipynb",
    "examples/feature_selection.ipynb",
    "examples/forecasting.ipynb",
    "examples/grace_ablation.ipynb",
    "examples/grace_high_dim.ipynb",
    "examples/latent_confounder_detection.ipynb",
    "examples/lead_lag_profile.ipynb",
    "examples/missing_values.ipynb",
    "examples/mixed_data.ipynb",
    "examples/multi_c_nonstationarity.ipynb",
    "examples/pc_step_by_step.ipynb",
    "examples/plotting.ipynb",
    "examples/plotting_data.ipynb",
    "examples/plotting_evaluation.ipynb",
    "examples/plotting_interactive.ipynb",
    "examples/plotting_lags.ipynb",
    "examples/probabilistic_queries.ipynb",
    "examples/regime_discovery.ipynb",
    "examples/score_based_step_by_step.ipynb",
    "examples/subsampling.ipynb",
    "examples/tigramite_integration.ipynb",
    "examples/weather_benchmark.ipynb",
    "tutorial.ipynb",
]

# Code patterns that need an optional extra.
NEEDS_EXTRA = {
    "dowhy": re.compile(
        r"import dowhy|from dowhy|\.estimate_effect\(|\bfit_scm\(|\bcounterfactual\("
        r"|attribute_anomaly|arrow_strength|intrinsic_causal_influence"
        r"|parent_relevance|distribution_change|interventional_query"
        r"|observational_query|refute_effect|refute_structure|falsify_graph"
    ),
    # GRACE's neural gates need PyTorch: the ``torch`` extra (``grace`` is an alias)
    "torch": re.compile(r"run_grace\(|run_stability_selection\(|run_cdnots_gated\("),
    # causal-learn is optional: direct imports and the causalts paths that call
    # require_causallearn (ges_discovery's default engine="fast" with the BIC score
    # does not; any other score_func does)
    "causal-learn": re.compile(
        r"import causallearn|from causallearn|\bvarlingam_discovery\("
        r"|(?<!var_)\bgranger_discovery\(|to_causallearn|causal_learn_bridge"
        r"|draw_pydot_graph|engine\s*=\s*[\"']causal-learn"
        r"|score_func\s*=\s*[\"'](?!local_score_BIC[\"'])"
    ),
    "tigramite": re.compile(
        r"import tigramite|from tigramite|tigramite_discovery|TigramiteEffects"
        r"|pathwise_effects|run_pcmci|run_lpcmci|run_rpcmci|run_tigramite"
        r"|[\"']tigramite:"
    ),
}
KNOWN_EXTRAS = {
    "dowhy",
    "grace",
    "tigramite",
    "torch",
    "parquet",
    "utlvce",
    "causal-learn",
}
# Code patterns that need a package outside the extras, installed by name.
NEEDS_PKG = {
    "hmmlearn": re.compile(r"HMMRegimeDetector|import hmmlearn|from hmmlearn"),
    # no causalts dependency; a notebook's own example code may use it
    "statsmodels": re.compile(r"import statsmodels|from statsmodels"),
}

INSTALL_RE = re.compile(
    r'^    %pip install -q "causalts(?:\[(?P<extras>[\w,-]+)\])? @ (?P<url>\S+)"'
    r"(?P<pkgs>(?: [\w-]+)*)$",
    re.M,
)


def _load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _src(cell):
    return "".join(cell["source"])


def _badged_notebooks():
    """Every repo notebook (top level, examples/, causalts/) whose first cell is
    a Colab badge. Not a full tree walk: an in-tree venv/ or build/ would bring
    in third-party notebooks."""
    found = []
    paths = list(ROOT.glob("*.ipynb"))
    for top in ("examples", "causalts"):
        paths += (ROOT / top).rglob("*.ipynb")
    for path in sorted(paths):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(("docs/", ".")) or "/." in rel:
            continue
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        if cells and BADGE_IMG in _src(cells[0]):
            found.append(rel)
    return found


def test_public_notebooks_exist():
    missing = [rel for rel in PUBLIC_NOTEBOOKS if not (ROOT / rel).is_file()]
    assert not missing


def test_only_public_notebooks_have_a_badge():
    extra = sorted(set(_badged_notebooks()) - set(PUBLIC_NOTEBOOKS))
    assert not extra, f"badge on a notebook not on the public repository: {extra}"


@pytest.mark.parametrize("rel", PUBLIC_NOTEBOOKS)
def test_badge_points_at_own_path(rel):
    first = _load(rel)["cells"][0]
    assert first["cell_type"] == "markdown"
    assert _src(first).strip() == (f"[![Open In Colab]({BADGE_IMG})]({COLAB_URL}{rel})")


@pytest.mark.parametrize("rel", PUBLIC_NOTEBOOKS)
def test_setup_cell_installs_main_zip_with_needed_extras(rel):
    nb = _load(rel)
    cells = nb["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert code and _src(code[0]).startswith(
        SETUP_MARKER
    ), "the Colab setup cell must be the first code cell"
    setup = code[0]
    assert setup["outputs"] == [] and setup["execution_count"] is None
    if (nb["nbformat"], nb["nbformat_minor"]) >= (4, 5):
        assert setup.get("id")
    src = _src(setup)
    assert 'if "google.colab" in sys.modules:\n' in src
    m = INSTALL_RE.search(src)
    assert m, src
    assert m["url"] == MAIN_ZIP
    extras = set(m["extras"].split(",")) if m["extras"] else set()
    assert extras <= KNOWN_EXTRAS
    if "grace" in extras:  # an alias of the torch extra
        extras.add("torch")
    body = "\n".join(_src(c) for c in code[1:])
    needed = {name for name, pat in NEEDS_EXTRA.items() if pat.search(body)}
    assert needed <= extras, f"missing extras: {sorted(needed - extras)}"
    pkgs = set(m["pkgs"].split())
    needed_pkgs = {p for p, pat in NEEDS_PKG.items() if pat.search(body)}
    assert needed_pkgs <= pkgs, f"missing packages: {sorted(needed_pkgs - pkgs)}"
