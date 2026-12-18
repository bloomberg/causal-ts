# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for delay plots (causalts.plotting.leadlagplot)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from causalts.plotting import (  # noqa: E402
    phase_links_from_lags,
    phase_links_from_table,
    plot_lag_path,
    plot_lag_probability,
    plot_phase_links,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_phase_links_from_lags_counts():
    # delay 2 everywhere: source phase s always lands in (s + 2) % 12
    links = phase_links_from_lags(np.full(120, 2), period=12, indexed_by="source")
    assert links.sum() == 118  # the last two sources would land beyond the series
    for s in range(12):
        assert links[s, (s + 2) % 12] == links[s].sum() >= 9


def test_phase_links_skip_undefined_and_respect_start():
    d = np.array([1, -1, np.nan, 0, 2, 1])
    links = phase_links_from_lags(d, period=4, start=1, indexed_by="source")
    # t=0 (k=1) and t=3 (k=0) count; t=1, t=2 undefined; t=4 (k=2) and t=5 (k=1) end
    # beyond the series
    assert links.sum() == 2
    assert links[1, 2] == 1 and links[0, 0] == 1


def test_phase_links_from_table_filters_by_pvalue():
    corr = np.zeros((12, 12))
    corr[0, 5] = -0.3
    corr[3, 2] = 0.5
    pval = np.ones((12, 12))
    pval[0, 5] = 0.001
    links = phase_links_from_table(corr, pval, alpha=0.01)
    assert links[0, 5] == pytest.approx(0.3)
    assert links.sum() == pytest.approx(0.3)


def test_plot_phase_links_returns_fig_ax_and_validates():
    links = phase_links_from_lags(np.full(120, 2))
    fig, ax = plot_phase_links(
        links, order=list(range(9, 12)) + list(range(9)), arrows=False
    )
    assert len(ax.lines) == 12
    assert [t.get_text() for t in ax.get_xticklabels()][0] == "Oct"
    with pytest.raises(ValueError, match="square"):
        plot_phase_links(np.ones((3, 4)))


def test_plot_lag_path_marks_true_and_blanks_undefined():
    path = np.array([-1, 1, 1, 2, 2, 3])
    fig, ax = plot_lag_path(path, true=np.array([1, 1, 1, 2, 2, 3]))
    assert len(ax.lines) == 2
    assert np.isnan(ax.lines[0].get_ydata()[0])
    assert ax.get_legend() is not None


def test_phase_links_effect_indexed_paths():
    # path[5] = 2: the effect observed at t=5 came from t=3 (phase 3 -> phase 1, period 4)
    path = np.full(8, -1.0)
    path[5] = 2
    eff = phase_links_from_lags(path, period=4)
    assert eff[3, 1] == 1 and eff.sum() == 1
    src = phase_links_from_lags(path, period=4, indexed_by="source")
    assert src[1, 3] == 1 and src.sum() == 1
    # an effect too early to have a source is skipped
    early = np.full(8, -1.0)
    early[1] = 3
    assert phase_links_from_lags(early, period=4).sum() == 0
    with pytest.raises(ValueError, match="indexed_by"):
        phase_links_from_lags(path, indexed_by="nope")


def test_plot_lag_probability_draws_and_validates():
    prob = np.full((50, 4), 0.25)
    fig, ax = plot_lag_probability(
        prob, [1, 2, 3, 4], path=np.full(50, 2), true=np.full(50, 3)
    )
    assert len(ax.images) == 1 and len(ax.lines) == 2
    with pytest.raises(ValueError, match="prob must have shape"):
        plot_lag_probability(prob, [1, 2, 3])


def test_plot_lag_probability_places_uneven_lags_at_their_values():
    prob = np.zeros((20, 3))
    prob[:, 1] = 1.0  # all weight on lag 2
    fig, ax = plot_lag_probability(prob, [1, 2, 10])
    assert not ax.images and len(ax.collections) == 1
    mesh = ax.collections[0]
    y_edges = np.unique(mesh.get_coordinates()[..., 1])
    np.testing.assert_allclose(y_edges, [0.5, 1.5, 6.0, 14.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        plot_lag_probability(prob, [3, 2, 1])


def _band_y_range(ax):
    # PolyCollection, not FillBetweenPolyCollection (Matplotlib >= 3.10 only)
    from matplotlib.collections import PolyCollection

    (band,) = [c for c in ax.collections if isinstance(c, PolyCollection)]
    y = band.get_paths()[0].vertices[:, 1]
    return y.min(), y.max()


def test_plot_lag_probability_uneven_lags_cell_and_band_contain_the_lag():
    # lag 5 among [0, 1, 2, 5, 10]
    lags = np.array([0, 1, 2, 5, 10])
    prob = np.zeros((6, len(lags)))
    prob[:, 3] = 1.0
    five = np.full(6, 5.0)
    fig, ax = plot_lag_probability(prob, lags, path=five, band=(five, five))
    (mesh,) = [c for c in ax.collections if c.get_array() is not None]
    y_edges = np.unique(mesh.get_coordinates()[..., 1])
    row = int(np.argmax(mesh.get_array().reshape(len(lags), -1)[:, 0]))
    assert y_edges[row] < 5 < y_edges[row + 1]
    assert ax.lines[0].get_ydata()[0] == 5.0
    # the band covers exactly the lag-5 row, not a fixed +-0.5
    np.testing.assert_allclose(_band_y_range(ax), (y_edges[row], y_edges[row + 1]))
    plt.close("all")


@pytest.mark.parametrize(
    "lags, expected",
    [([1, 2, 3, 4], (1.5, 3.5)), ([2, 4, 6, 8], (3.0, 7.0)), ([1, 2, 4, 8], (1.5, 6))],
)
def test_plot_lag_probability_band_spans_whole_rows(lags, expected):
    lo, hi = np.full(5, float(lags[1])), np.full(5, float(lags[2]))
    fig, ax = plot_lag_probability(np.full((5, 4), 0.25), lags, band=(lo, hi))
    np.testing.assert_allclose(_band_y_range(ax), expected)
    plt.close("all")


def test_ring_layout_draws_one_attached_arrow_per_link():
    from matplotlib.patches import Polygon

    links = np.zeros((7, 7))
    links[5, 0] = 0.6  # lag 2
    links[6, 0] = 0.5  # lag 1
    links[1, 1] = 0.3  # lag 0, radial
    fig, ax = plot_phase_links(
        links, labels=list("MTWTFSS"), layout="ring", scale="global"
    )
    heads = [p for p in ax.patches if isinstance(p, Polygon)]
    assert len(heads) == 3
    # each link is a shaft (Line2D) and an unstroked head (Polygon) that ends just
    # short of its target dot on the inner ring
    target = {0: np.pi / 2, 1: np.pi / 2 - 2 * np.pi / 7}
    for head, t in zip(heads, (1, 0, 0)):  # drawn weakest first
        pts = head.get_xy()
        dot = 0.58 * np.array([np.cos(target[t]), np.sin(target[t])])
        tip = np.hypot(*(pts - dot).T).min()
        assert 0.005 < tip < 0.1  # the head reaches the dot without covering it
    assert [t.get_text() for t in ax.texts][:7] == list("MTWTFSS")


def test_scale_and_cmap_options():
    links = np.zeros((4, 4))
    links[0, 1], links[0, 2], links[3, 3] = 0.2, 0.2, 0.8
    _, ax = plot_phase_links(links, scale="source", arrows=False)
    src = sorted(round(line.get_linewidth(), 3) for line in ax.lines)
    _, ax = plot_phase_links(links, scale="global", arrows=False)
    glob = sorted(round(line.get_linewidth(), 3) for line in ax.lines)
    assert src == [3.5, 3.5, 6.5]  # shares 0.5, 0.5, 1
    assert glob == [2.0, 2.0, 6.5]  # 0.25, 0.25, 1 of the strongest
    fig, ax = plot_phase_links(links, cmap="viridis", colorbar=True, layout="ring")
    assert len(fig.axes) == 2
    colours = {tuple(np.round(p.get_facecolor(), 3)) for p in ax.patches}
    assert len(colours) == 2  # colour follows the weight


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"layout": "circle"}, "layout"),
        ({"scale": "max"}, "scale"),
        ({"order": [0, 0, 1, 2]}, "permutation"),
        ({"order": [3, 2, 1, 0], "layout": "ring"}, "rotation"),
        ({"label_every": 0}, "label_every"),
        ({"links": -np.eye(4)}, "nonnegative"),
        ({"links": np.full((4, 4), np.nan)}, "nonnegative"),
        ({"label_every": 1.5}, "label_every"),
    ],
)
def test_plot_phase_links_rejects_bad_options(kw, msg):
    kw = dict(kw)
    links = kw.pop("links", np.eye(4))
    with pytest.raises(ValueError, match=msg):
        plot_phase_links(links, **kw)


def test_label_every_thins_long_cycles():
    _, ax = plot_phase_links(np.eye(24), layout="ring")
    phase_labels = [t for t in ax.texts if t.get_text().isdigit()]
    assert len(phase_labels) == 12  # every second of 24 phases


def test_rows_defaults_do_not_change_with_long_cycles_or_styles():
    import matplotlib as mpl

    with mpl.rc_context({"xtick.labelsize": 7, "ytick.labelsize": 7}):
        _, ax = plot_phase_links(np.eye(24))
        ticks = ax.get_xticklabels()
        assert len(ticks) == 24  # every phase labelled, as before
        assert ticks[0].get_fontsize() == 7  # the style's tick size is kept


def test_ring_heads_are_unstroked_and_meet_the_shaft():
    from matplotlib.patches import Polygon

    links = np.zeros((12, 12))
    links[0, 5] = 1.0
    _, ax = plot_phase_links(links, layout="ring")
    (head,) = [p for p in ax.patches if isinstance(p, Polygon)]
    assert head.get_linewidth() == 0  # a stroked head grows spikes at its corners
    shaft_end = np.array([ax.lines[-1].get_xdata()[-1], ax.lines[-1].get_ydata()[-1]])
    base_mid = head.get_xy()[1:3].mean(axis=0)
    assert np.hypot(*(shaft_end - base_mid)) < 1e-9


def _names(ax, colour):
    from matplotlib.colors import to_hex

    return [t for t in ax.texts if to_hex(t.get_color()) == colour]


def test_ring_labels_centre_curved_and_auto():
    links = np.eye(12)
    _, ax = plot_phase_links(links, layout="ring", source_label="X", target_label="Y")
    (src,) = _names(ax, "#bf616a")
    assert src.get_text() == "X" and src.get_position()[0] == 0  # short: centred
    assert src.get_fontsize() == pytest.approx(11 * 1.3)  # default name size
    _, ax = plot_phase_links(
        links, layout="ring", source_label="X", target_label="Y", ring_labels="curved"
    )
    assert (
        len(_names(ax, "#bf616a")) == 1 and _names(ax, "#bf616a")[0].get_rotation() == 0
    )
    long_name = "a long name for the effect variable"
    _, ax = plot_phase_links(
        links, layout="ring", source_label="X", target_label=long_name
    )
    chars = _names(ax, "#5e81ac")
    assert (
        "".join(t.get_text() for t in chars) == long_name
    )  # auto: one text per letter
    assert len({round(t.get_rotation()) for t in chars}) > 5  # letters follow the arc
    assert max(t.get_fontsize() for t in chars) < 11 * 1.3  # shrunk to fit the ring


def test_ring_label_weight_size_and_inner_radius():
    from matplotlib.patches import Polygon

    links = np.zeros((12, 12))
    links[0, 3] = 1.0
    _, ax = plot_phase_links(
        links,
        layout="ring",
        source_label="X",
        target_label="Y",
        ring_label_weight="bold",
        ring_label_size=20,
        inner_radius=0.4,
    )
    (src,) = _names(ax, "#bf616a")
    assert src.get_fontweight() == "bold" and src.get_fontsize() == 20
    (head,) = [p for p in ax.patches if isinstance(p, Polygon)]
    th = np.pi / 2 - 3 * 2 * np.pi / 12
    dot = 0.4 * np.array([np.cos(th), np.sin(th)])
    assert (
        np.hypot(*(head.get_xy()[:3] - dot).T).min() < 0.1
    )  # arrows reach the inner ring


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"inner_radius": 0.95}, "inner_radius"),
        ({"ring_labels": "inside"}, "ring_labels"),
    ],
)
def test_ring_options_are_validated(kw, msg):
    with pytest.raises(ValueError, match=msg):
        plot_phase_links(np.eye(12), layout="ring", **kw)


def test_colorbar_without_cmap_warns():
    with pytest.warns(UserWarning, match="without cmap"):
        plot_phase_links(np.eye(4), colorbar=True)


def test_short_links_on_a_tiny_axes_keep_a_shaft():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(figsize=(1.2, 1.0))
    links = np.zeros((12, 12))
    links[0, 0] = 1.0  # lag 0: the shortest link
    plot_phase_links(links, layout="ring", ax=ax)
    (head,) = [p for p in ax.patches if isinstance(p, Polygon)]
    assert np.all(np.isfinite(head.get_xy()))
    shaft = ax.lines[-1]
    assert np.ptp(shaft.get_ydata()) > 0.05  # a visible shaft remains


@pytest.mark.parametrize("names", [("X", "Y"), ("a long source name here", "Y")])
def test_ring_works_on_a_bare_figure_without_a_renderer(names):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5, 4))  # FigureCanvasBase: no get_renderer()
    ax = fig.subplots()
    plot_phase_links(
        np.eye(12), layout="ring", ax=ax, source_label=names[0], target_label=names[1]
    )
    assert len(ax.texts) > 12


def test_curved_target_name_moves_outside_when_the_inner_ring_is_small():
    links = np.eye(12)
    _, ax = plot_phase_links(
        links,
        layout="ring",
        source_label="X",
        target_label="a long target name",
        ring_labels="curved",
        inner_radius=0.15,
    )
    chars = _names(ax, "#5e81ac")
    radii = [np.hypot(*t.get_position()) for t in chars]
    ys = [t.get_position()[1] for t in chars]
    assert min(radii) > 1.0 and max(ys) < 0  # outside the rings, along the bottom
    xs = [t.get_position()[0] for t in chars]
    assert xs[0] < xs[-1]  # reads left to right
    assert all(
        abs(t.get_rotation() % 360) < 90 or abs(t.get_rotation() % 360) > 270
        for t in chars
    )


@pytest.mark.parametrize("mode", ["auto", "curved"])
def test_mathtext_names_are_not_split_into_letters(mode):
    _, ax = plot_phase_links(
        np.eye(12),
        layout="ring",
        source_label=r"$\Delta T$",
        target_label="Y",
        ring_labels=mode,
    )
    (src,) = _names(ax, "#bf616a")
    assert src.get_text() == r"$\Delta T$" and src.get_rotation() == 0


def test_spiral_resolution_follows_the_angle_not_the_period():
    links = np.zeros((365, 365))
    links[0, 364] = 1.0  # almost a full turn
    _, ax = plot_phase_links(links, layout="ring", label_every=30)
    assert len(ax.lines[-1].get_xdata()) < 400


def test_a_math_name_does_not_stop_a_long_plain_name_from_curving():
    long_name = "monthly all-India rainfall anomaly"
    _, ax = plot_phase_links(
        np.eye(12), layout="ring", source_label=r"$\Delta T$", target_label=long_name
    )
    assert "".join(t.get_text() for t in _names(ax, "#5e81ac")) == long_name
    (src,) = _names(ax, "#bf616a")
    assert src.get_text() == r"$\Delta T$"  # whole, on its arc
    assert src.get_position()[1] > 1.0


@pytest.mark.parametrize("layout", ["rows", "ring"])
def test_constrained_layout_figures_keep_their_engine(layout):
    import warnings

    import matplotlib.pyplot as plt
    from matplotlib.layout_engine import ConstrainedLayoutEngine

    fig, ax = plt.subplots(layout="constrained")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "layout has changed to tight"
        plot_phase_links(
            np.eye(12), ax=ax, layout=layout, cmap="viridis", colorbar=True
        )
    assert isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine)
    with plt.rc_context({"figure.constrained_layout.use": True}):
        fig, _ = plot_phase_links(
            np.eye(12), layout=layout, cmap="viridis", colorbar=True
        )
        fig.canvas.draw()


def test_rows_draw_arrows_by_default():
    from matplotlib.patches import FancyArrowPatch

    links = np.zeros((7, 7))
    links[5, 0], links[6, 0], links[1, 1] = 0.6, 0.5, 0.3
    fig, ax = plot_phase_links(links, labels=list("MTWTFSS"))
    arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
    assert len(arrows) == 3 and not ax.lines  # one arrow per link, no plain lines
    assert all(a.get_linewidth() == 0 for a in arrows)  # filled, unstroked heads
    fig.canvas.draw()
    dot = ax.transData.transform((0, 0))  # Monday on the bottom row, in pixels
    for a in arrows[1:]:  # the two weekend arrows end at Monday
        path = a.get_path()  # data coordinates
        pts = ax.transData.transform(path.vertices[path.codes != path.CLOSEPOLY])
        gap = np.hypot(*(pts - dot).T).min()
        assert 2.0 < gap < 15.0  # the head stops at the dot's edge, not its centre
    _, ax = plot_phase_links(links, arrows=False)
    assert len(ax.lines) == 3 and not ax.patches


def test_lag_plots_compose_in_a_constrained_layout_figure():
    fig, axes = plt.subplots(2, 1, layout="constrained")
    plot_lag_probability(np.full((50, 3), 1 / 3), [1, 2, 3], ax=axes[0])
    plot_lag_path(np.full(50, 2.0), ax=axes[1])
    assert fig.get_layout_engine().__class__.__name__ == "ConstrainedLayoutEngine"
    plt.close(fig)


def test_lag_probability_columns_line_up_with_post_steps():
    fig, ax = plot_lag_probability(np.full((4, 2), 0.5), [1, 2])
    assert ax.images[0].get_extent()[:2] == [0.0, 4.0]
    fig, ax = plot_lag_probability(np.full((4, 3), 1 / 3), [1, 2, 5])
    x_edges = np.unique(ax.collections[0].get_coordinates()[..., 0])
    np.testing.assert_allclose(x_edges, [0, 1, 2, 3, 4])
    plt.close("all")


def test_true_lag_may_be_a_number_or_one_value_per_step():
    prob = np.full((40, 3), 1 / 3)
    fig, ax = plot_lag_probability(prob, [1, 2, 3], true=2)
    np.testing.assert_array_equal(ax.lines[-1].get_ydata(), np.full(40, 2.0))
    fig, ax = plot_lag_path(np.full(40, 2.0), true=3)
    np.testing.assert_array_equal(ax.lines[-1].get_ydata(), np.full(40, 3.0))
    with pytest.raises(ValueError, match="one value per time step"):
        plot_lag_probability(prob, [1, 2, 3], true=np.ones(39))
    plt.close("all")


def test_profile_surface_accepts_a_constant_true_lag():
    from types import SimpleNamespace

    import pandas as pd

    from causalts.experimental.leadlag import lead_lag_profile

    rng = np.random.default_rng(12)
    x = rng.normal(size=500)
    y = 0.5 * rng.normal(size=500)
    y[2:] += x[:-2]
    g = np.zeros((2, 2, 4), dtype=int)
    g[0, 1, 2] = 1
    df = pd.DataFrame({"x": x, "y": y})
    res = SimpleNamespace(cg_tig=g, var_names=["x", "y"], c_node_names=[], _df=df)
    fig, ax = lead_lag_profile(res).plot_surface("x", "y", true=2)
    assert np.all(ax.lines[-1].get_ydata() == 2)
    plt.close(fig)


def test_plot_phase_links_scalar_links_is_value_error():
    """A 0-d ``links`` raised IndexError before the shape check."""
    with pytest.raises(ValueError, match="got 0 dimension"):
        plot_phase_links(3.0)


@pytest.mark.parametrize("layout", ["rows", "ring"])
def test_plot_phase_links_short_labels_is_value_error(layout):
    """Too few labels raised IndexError while drawing."""
    with pytest.raises(ValueError, match="labels has 2 entries"):
        plot_phase_links(np.ones((12, 12)), labels=["a", "b"], layout=layout)


def test_plot_phase_links_labels_for_shown_phases_suffice():
    """Unchanged: with label_every, labels only need to reach the shown phases."""
    plot_phase_links(np.ones((12, 12)), labels=list("abcdefg"), label_every=6)
