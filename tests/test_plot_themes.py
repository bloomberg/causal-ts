# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Light/dark plotting themes."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import same_color, to_rgba  # noqa: E402

from causalts.plotting import get_theme, plot_theme, set_theme  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_theme():
    rc = dict(matplotlib.rcParams)
    yield
    set_theme("light")
    matplotlib.rcParams.update(rc)
    plt.close("all")


def test_default_theme_is_light_and_rc_untouched():
    assert get_theme().name == "light"
    assert get_theme()["foreground"] == "black"


def test_set_theme_switches_rc_and_table():
    set_theme("dark")
    assert get_theme().name == "dark"
    assert not same_color(matplotlib.rcParams["axes.facecolor"], "white")
    assert same_color(matplotlib.rcParams["text.color"], get_theme()["foreground"])
    set_theme("light")
    assert get_theme().name == "light"
    assert same_color(matplotlib.rcParams["axes.facecolor"], "white")
    assert same_color(matplotlib.rcParams["text.color"], "black")


def test_unknown_theme_raises():
    with pytest.raises(ValueError, match="unknown theme"):
        set_theme("solarized")
    with pytest.raises(ValueError, match="unknown theme"):
        with plot_theme("solarized"):
            pass
    assert get_theme().name == "light"


def test_plot_theme_restores_rc_and_table():
    before = matplotlib.rcParams["axes.facecolor"]
    with plot_theme("dark") as theme:
        assert theme is get_theme()
        assert get_theme().name == "dark"
        assert matplotlib.rcParams["axes.facecolor"] == theme.rc["axes.facecolor"]
    assert get_theme().name == "light"
    assert matplotlib.rcParams["axes.facecolor"] == before


def test_plot_theme_restores_on_error():
    before = dict(matplotlib.rcParams)
    with pytest.raises(RuntimeError):
        with plot_theme("dark"):
            raise RuntimeError("boom")
    assert get_theme().name == "light"
    assert dict(matplotlib.rcParams) == before


@pytest.mark.parametrize("on", [True, False])
def test_plot_theme_keeps_interactive_mode_set_inside(on):
    """Jupyter's inline backend turns interactive mode on with the first
    figure; when that figure is made inside the block, restoring the earlier
    value left every later cell's figures unshown."""
    matplotlib.interactive(not on)
    with plot_theme("dark"):
        matplotlib.interactive(on)
    assert matplotlib.is_interactive() is on
    assert get_theme().name == "light"


def test_plot_theme_nests_inside_set_theme():
    set_theme("dark")
    with plot_theme("light"):
        assert get_theme().name == "light"
    assert get_theme().name == "dark"
    assert same_color(matplotlib.rcParams["text.color"], get_theme()["foreground"])


def _graph():
    g = np.zeros((3, 3, 2), dtype=np.int8)
    g[0, 1, 1] = 1
    g[1, 2, 0] = 1
    return g


_POS = {"x": np.array([0.0, 1.0, 0.5]), "y": np.array([0.0, 0.0, 1.0])}


def _plot_graph_parts(**kw):
    from matplotlib.patches import Ellipse, FancyArrowPatch

    from causalts.plotting import plot_graph

    fig, ax = plot_graph(_graph(), var_names=["X", "Y", "Z"], node_pos=_POS, **kw)
    nodes = [p for p in ax.patches if isinstance(p, Ellipse)]
    arrows = [
        p
        for p in ax.patches
        if isinstance(p, FancyArrowPatch) and (p.get_alpha() is None or p.get_alpha())
    ]
    label = next(t for t in ax.texts if t.get_text() == "X")
    return fig, nodes, arrows, label


def test_light_default_keeps_the_old_colours():
    rc = dict(matplotlib.rcParams)
    fig, nodes, arrows, label = _plot_graph_parts()
    assert dict(matplotlib.rcParams) == rc  # no theme call: rcParams untouched
    assert same_color(fig.get_facecolor(), "white")
    assert all(same_color(n.get_facecolor(), "lightgrey") for n in nodes)
    assert arrows and all(same_color(a.get_facecolor(), "black") for a in arrows)
    assert same_color(label.get_color(), "black")


def test_dark_theme_changes_the_colours():
    with plot_theme("dark") as theme:
        fig, nodes, arrows, label = _plot_graph_parts()
    fg, bg = theme["foreground"], theme["background"]
    assert same_color(fig.get_facecolor(), bg)
    assert all(same_color(n.get_facecolor(), theme["node_face"]) for n in nodes)
    assert arrows and all(same_color(a.get_facecolor(), fg) for a in arrows)
    # dark node fill -> white label; a pale (colormap) fill would get black
    assert same_color(label.get_color(), "white")


def test_explicit_colour_beats_the_theme():
    with plot_theme("dark"):
        _, _, arrows, _ = _plot_graph_parts(edge_color="red")
    assert all(same_color(a.get_facecolor(), "red") for a in arrows)


def test_compare_graphs_latent_node_uses_background():
    from matplotlib.patches import Ellipse

    from causalts.plotting import compare_graphs

    g = _graph()
    for name in ("light", "dark"):
        with plot_theme(name) as theme:
            _, ax = compare_graphs(
                g, g, var_names=["X", "Y", "Z"], node_pos=_POS, latent_nodes=["Z"]
            )
        latent = [p for p in ax.patches if isinstance(p, Ellipse)][2]
        assert same_color(latent.get_facecolor(), theme["background"])
        assert same_color(latent.get_edgecolor(), theme["muted"])
        plt.close("all")


def test_corrplot_and_pairs_follow_the_theme():
    from causalts.plotting import corrplot, pairs_panel

    data = np.random.default_rng(0).standard_normal((40, 3))
    for name in ("light", "dark"):
        with plot_theme(name) as theme:
            fig, ax, _ = corrplot(data, method="number", diag="blank")
            _, axes, _ = pairs_panel(data)
        fg = theme["foreground"]
        assert same_color(ax.get_facecolor(), theme["background"])
        assert all(same_color(t.get_color(), fg) for t in ax.get_yticklabels())
        numbers = [t for t in ax.texts if t.get_text().strip("-").startswith("0.")]
        assert numbers
        for t in numbers:
            key = "neg_number" if t.get_text().startswith("-") else "pos_number"
            assert same_color(t.get_color(), theme[key])
        spine = axes[0, 1].spines["left"]
        assert same_color(spine.get_edgecolor(), fg)
        plt.close("all")
    # the light values are the historic ones
    assert to_rgba(get_theme()["pos_number"]) == to_rgba("#0072B2")


def test_pairs_none_still_means_no_border():
    from causalts.plotting import pairs_panel

    data = np.random.default_rng(0).standard_normal((30, 2))
    with plot_theme("dark"):
        _, axes, _ = pairs_panel(data, box_color=None)
    assert not any(s.get_visible() for s in axes[0, 1].spines.values())


def test_get_theme_by_name():
    assert get_theme("dark").name == "dark"
    assert get_theme().name == "light"  # asking does not activate it
    with pytest.raises(ValueError, match="unknown theme"):
        get_theme("solarized")


def test_derive_replaces_colours_and_rc_only():
    dark = get_theme("dark")
    navy = dark.derive(
        name="navy", colors={"background": "#0B1A2A"}, rc={"axes.facecolor": "#0B1A2A"}
    )
    assert navy.name == "navy"
    assert navy["background"] == "#0B1A2A"
    assert navy["foreground"] == dark["foreground"]
    assert navy.rc["axes.facecolor"] == "#0B1A2A"
    assert navy.rc["text.color"] == dark.rc["text.color"]
    assert dark["background"] != "#0B1A2A"  # the original is untouched
    assert dark.derive().name == "dark"


def test_derive_validates_keys():
    with pytest.raises(ValueError, match="unknown theme colour key"):
        get_theme("dark").derive(colors={"no_such_key": "red"})
    with pytest.raises(ValueError, match="not managed"):
        get_theme("dark").derive(rc={"font.size": 20})


def test_set_and_plot_theme_accept_a_theme_and_overrides():
    from causalts.plotting import compare_graphs

    custom = get_theme("dark").derive(name="custom", colors={"tp": "#123456"})
    set_theme(custom)
    assert get_theme() is custom
    set_theme("light", colors={"tp": "#654321"}, rc={"axes.facecolor": "#FAFAFA"})
    assert get_theme()["tp"] == "#654321"
    assert matplotlib.rcParams["axes.facecolor"] == "#FAFAFA"
    set_theme("light")
    g = _graph()
    with plot_theme(custom, colors={"fp": "#ABCDEF"}) as theme:
        assert theme["tp"] == "#123456" and theme["fp"] == "#ABCDEF"
        _, ax = compare_graphs(g, g, var_names=["X", "Y", "Z"], node_pos=_POS)
        legend = ax.get_legend()
        tp = next(h for h in legend.legend_handles if "TP" in h.get_label())
        assert same_color(tp.get_facecolor(), "#123456")
    assert get_theme().name == "light"
    assert same_color(matplotlib.rcParams["axes.facecolor"], "white")


def test_plot_theme_override_restores_on_error():
    before = dict(matplotlib.rcParams)
    with pytest.raises(RuntimeError):
        with plot_theme("dark", rc={"grid.color": "red"}):
            assert matplotlib.rcParams["grid.color"] == "red"
            raise RuntimeError("boom")
    assert get_theme().name == "light"
    assert dict(matplotlib.rcParams) == before


def test_overrides_are_validated_before_anything_changes():
    before = dict(matplotlib.rcParams)
    with pytest.raises(ValueError):
        set_theme("dark", colors={"nope": "red"})
    with pytest.raises(ValueError):
        with plot_theme("dark", rc={"lines.linewidth": 3}):
            pass
    assert get_theme().name == "light"
    assert dict(matplotlib.rcParams) == before


def test_dark_maps_have_a_dark_midpoint():
    from matplotlib import colormaps

    dark = get_theme("dark")
    cmap = dark["diverging_cmap"]
    cmap = colormaps[cmap] if isinstance(cmap, str) else cmap
    mid = to_rgba(cmap(0.5))
    assert sum(mid[:3]) / 3 < 0.2
    assert get_theme("light")["diverging_cmap"] == "RdBu_r"


def test_dark_text_contrast_rule():
    from causalts.plotting._theme import contrast_text, node_label_color

    with plot_theme("dark"):
        assert contrast_text("#00A67A") == "#111111"  # a luminance cut says white
        assert contrast_text("#666B71") == "#FFFFFF"
        assert node_label_color("lightgrey") == "#111111"
    assert node_label_color("lightgrey") is None  # light: rcParams text colour


def test_light_restores_the_users_own_rcparams(monkeypatch):
    # set_theme("light") puts back the user's style (matplotlibrc, plt.style),
    # not matplotlib's built-in defaults, and plot_theme("light") changes
    # nothing.
    import importlib

    theme_mod = importlib.import_module("causalts.plotting._theme")
    with matplotlib.rc_context({"axes.facecolor": "#123456", "grid.color": "#654321"}):
        monkeypatch.setattr(theme_mod, "_user_rc", None)
        with plot_theme("light"):
            assert matplotlib.rcParams["axes.facecolor"] == "#123456"
        set_theme("dark")
        assert matplotlib.rcParams["axes.facecolor"] != "#123456"
        set_theme("light")
        assert matplotlib.rcParams["axes.facecolor"] == "#123456"
        assert matplotlib.rcParams["grid.color"] == "#654321"


def test_bad_rc_value_changes_nothing():
    before = {k: matplotlib.rcParams[k] for k in get_theme("dark").rc}
    with pytest.raises(ValueError):
        set_theme("dark", rc={"grid.alpha": "not a number"})
    assert get_theme().name == "light"
    assert {k: matplotlib.rcParams[k] for k in before} == before


def test_style_changed_after_first_theme_call_is_kept(monkeypatch):
    # A style the user applies after an earlier set_theme survives a later
    # plot_theme("light") and a dark -> light round trip.
    import importlib

    theme_mod = importlib.import_module("causalts.plotting._theme")
    monkeypatch.setattr(theme_mod, "_user_rc", None)
    monkeypatch.setattr(theme_mod, "_applied", None)
    set_theme("dark")
    set_theme("light")
    matplotlib.rcParams["axes.facecolor"] = "#abcdef"  # e.g. plt.style.use(...)
    with plot_theme("light"):
        assert matplotlib.rcParams["axes.facecolor"] == "#abcdef"
    set_theme("dark")
    set_theme("light")
    assert matplotlib.rcParams["axes.facecolor"] == "#abcdef"


def test_dark_rim_only_on_colormapped_nodes():
    # With special_nodes no node is colormapped, so plain nodes get no rim.
    from matplotlib.patches import Ellipse

    from causalts.plotting import plot_graph

    graph = np.zeros((3, 3, 2), dtype=int)
    graph[0, 1, 1] = graph[1, 2, 1] = 1
    val = np.zeros((3, 3, 2))
    val[0, 1, 1], val[1, 2, 1] = 0.6, -0.4
    with plot_theme("dark"):
        fig, ax = plot_graph(
            graph,
            val_matrix=val,
            var_names=["A", "B", "C"],
            special_nodes={("A", 0): "red"},
        )
        rims = [p.get_linewidth() for p in ax.patches if isinstance(p, Ellipse)]
    assert rims and all(lw != 0.9 for lw in rims)


def test_dark_imputation_follows_custom_colours():
    import pandas as pd

    from causalts.plotting.imputation import plot_imputation

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=60)})
    df.iloc[20:30, 0] = np.nan
    copies = [df.fillna(float(k)) for k in range(3)]
    with plot_theme("dark", colors={"pos_number": "#ff00ff"}):
        fig, axes = plot_imputation(df, copies)
    lines = axes[0].get_lines()
    assert any(same_color(ln.get_color(), "#ff00ff") for ln in lines)


def test_style_after_plot_theme_only_session_is_kept(monkeypatch):
    # A session that has only used plot_theme: a style applied afterwards is
    # the user's own and survives set_theme("light") and plot_theme("light").
    import importlib

    theme_mod = importlib.import_module("causalts.plotting._theme")
    monkeypatch.setattr(theme_mod, "_user_rc", None)
    monkeypatch.setattr(theme_mod, "_applied", None)
    with plot_theme("dark"):
        pass
    matplotlib.rcParams["axes.facecolor"] = "#e5e5e5"  # e.g. plt.style.use("ggplot")
    with plot_theme("light"):
        assert matplotlib.rcParams["axes.facecolor"] == "#e5e5e5"
    set_theme("light")
    assert matplotlib.rcParams["axes.facecolor"] == "#e5e5e5"


def test_dark_fade_color_relabels_node_and_hides_under_strokes():
    from matplotlib.colors import to_rgba as _rgba

    from causalts.plotting import compare_graphs, plot_graph

    graph = np.zeros((3, 3, 2), dtype=int)
    graph[0, 1, 1] = graph[1, 2, 1] = 1
    with plot_theme("dark"):
        # compare_graphs: a node faded to light grey gets dark label text
        fig, ax = compare_graphs(
            graph,
            graph,
            var_names=["A", "B", "C"],
            highlight_nodes=["A"],
            fade_color="lightgrey",
        )
        label = next(t for t in ax.texts if t.get_text() == "C")
        assert sum(_rgba(label.get_color())[:3]) < 1.0
        plt.close(fig)
        # plot_graph: no visible under-stroke on a link faded with fade_color
        val = np.zeros((3, 3, 2))
        val[0, 1, 1], val[1, 2, 1] = 0.6, -0.4
        fig, ax = plot_graph(
            graph,
            val_matrix=val,
            var_names=["A", "B", "C"],
            highlight_nodes=["A"],
            fade_color="lightgrey",
        )
        unders = [
            p for p in ax.patches + ax.artists if getattr(p, "_causalts_under", False)
        ]
        assert unders and not all(p.get_visible() for p in unders)


def test_temporary_style_inside_plot_theme_does_not_stick(monkeypatch):
    # A style active only around a plot_theme block is not saved as the
    # user's own: set_theme("light") afterwards restores the real defaults.
    import importlib

    theme_mod = importlib.import_module("causalts.plotting._theme")
    monkeypatch.setattr(theme_mod, "_user_rc", None)
    monkeypatch.setattr(theme_mod, "_applied", None)
    base = matplotlib.rcParams["axes.facecolor"]
    set_theme("dark")
    with matplotlib.rc_context({"axes.facecolor": "#e5e5e5"}):
        with plot_theme("dark"):
            pass
    set_theme("light")
    assert matplotlib.rcParams["axes.facecolor"] == base


def test_theme_is_hashable():
    theme = get_theme()
    assert {theme: 1}[theme] == 1


def test_contrast_helpers_use_custom_corrplot_background():
    from causalts.plotting import corrplot
    from causalts.plotting._theme import glyph_text_effects, on_background

    with plot_theme("dark"):
        # dark grey text: faint on the dark theme background, fine on white
        assert on_background("#333333", background="white") == "#333333"
        assert on_background("#333333") != "#333333"
        (halo,) = glyph_text_effects(10, background="white")
        assert same_color(halo._gc["foreground"], "white")

        data = np.random.default_rng(0).normal(size=(80, 3))
        fig, ax, _ = corrplot(data, method="number", diag="blank", bg="white")
        texts = [t for t in ax.texts if t.get_text().strip()]
        assert texts
        for t in texts:
            # every number keeps 4.5:1 contrast against the white bg
            from causalts.plotting._theme import contrast_ratio

            assert contrast_ratio(to_rgba(t.get_color()), "white") >= 4.5


def test_scalar_fade_alpha_theme_override():
    from causalts.plotting import plot_graph
    from causalts.plotting._theme import fade_alphas

    with plot_theme("dark", colors={"fade_alpha": 0.3}):
        assert fade_alphas(None) == (0.3, 0.3, 0.3)
        graph = np.zeros((2, 2, 1), dtype="<U3")
        graph[0, 1, 0], graph[1, 0, 0] = "-->", "<--"
        plot_graph(graph, var_names=["A", "B"])


def test_light_coefficients_keep_rc_path_effects():
    from matplotlib import patheffects

    from causalts.plotting import corrplot

    stroke = [patheffects.withStroke(linewidth=3, foreground="w")]
    data = np.random.default_rng(0).normal(size=(60, 3))
    with matplotlib.rc_context({"path.effects": stroke}):
        fig, ax, _ = corrplot(data, method="circle", add_coef=True, scale_numbers=False)
    texts = [t for t in ax.texts if t.get_text().strip()]
    assert texts and all(t.get_path_effects() for t in texts)


def test_target_self_loops_with_tuple_muted_colour():
    from causalts.plotting import plot_graph

    graph = np.full((2, 2, 3), "", dtype="<U3")
    graph[0, 0, 1] = graph[0, 0, 2] = graph[1, 1, 1] = "-->"
    graph[0, 1, 1], graph[1, 0, 1] = "-->", "<--"
    val = np.where(graph != "", 0.4, 0.0)
    val[0, 0, 2] = 0.8
    attribute = np.full(graph.shape, "", dtype=object)
    attribute[0, 0, 2] = "spurious"
    muted = (0.6, 0.6, 0.6)
    with plot_theme("dark", colors={"muted": muted}):
        _, ax = plot_graph(
            graph=graph,
            val_matrix=val,
            show_self_loops=True,
            link_attribute=attribute,
            target_node=[0, 1],
        )
    colours = [p.get_edgecolor() for p in ax.patches]
    assert any(same_color(c[:3], muted) for c in colours)


def test_dark_overlay_and_pch_readable_on_custom_bg():
    from causalts.plotting import corrplot
    from causalts.plotting._theme import contrast_ratio

    data = np.random.default_rng(1).normal(size=(40, 4))
    with plot_theme("dark"):
        fig, ax, _ = corrplot(
            data,
            method="circle",
            add_coef=True,
            scale_numbers=False,
            insig="pch",
            sig_level=1e-9,
            bg="white",
        )
    texts = [t for t in ax.texts if t.get_text().strip()]
    assert texts
    for t in texts:
        assert contrast_ratio(to_rgba(t.get_color()), "white") >= 4.5


def test_invalid_rc_in_plot_theme_leaves_user_rc_alone(monkeypatch):
    import importlib

    theme_mod = importlib.import_module("causalts.plotting._theme")
    monkeypatch.setattr(theme_mod, "_user_rc", None)
    monkeypatch.setattr(theme_mod, "_applied", None)
    base = matplotlib.rcParams["axes.facecolor"]
    set_theme("dark")
    with matplotlib.rc_context({"axes.facecolor": "red"}):
        with pytest.raises(ValueError):
            with plot_theme("dark", rc={"grid.alpha": "bad"}):
                pass
    set_theme("light")
    assert matplotlib.rcParams["axes.facecolor"] == base


def test_derived_theme_saves_on_its_own_face():
    import io

    navy = get_theme("dark").derive(
        "navy", rc={"figure.facecolor": "#0B1A2A", "axes.facecolor": "#0B1A2A"}
    )
    with plot_theme(navy):
        fig, ax = plt.subplots(figsize=(1, 1))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=20)
    buf.seek(0)
    pixel = plt.imread(buf)[0, 0, :3]
    assert same_color(tuple(pixel), "#0B1A2A") or np.allclose(
        pixel, to_rgba("#0B1A2A")[:3], atol=2 / 255
    )


def test_fade_alpha_accepts_three_values():
    from causalts.plotting import plot_graph
    from causalts.plotting._theme import fade_alphas

    assert fade_alphas((0.1, 0.5, 0.6)) == (0.1, 0.5, 0.6)
    with pytest.raises(ValueError, match="fade_alpha"):
        fade_alphas((0.1, 0.5))
    graph = np.zeros((3, 3, 1), dtype="<U3")
    graph[0, 1, 0], graph[1, 0, 0] = "-->", "<--"
    plot_graph(
        graph,
        var_names=["A", "B", "C"],
        highlight_nodes=["A"],
        fade_alpha=(0.1, 0.5, 0.6),
    )


def test_fade_alpha_accepts_numpy_scalars():
    from causalts.plotting._theme import fade_alphas

    assert fade_alphas(np.float32(0.25)) == (0.25, 0.25, 0.25)
    assert fade_alphas(np.int64(1)) == (1, 1, 1)
