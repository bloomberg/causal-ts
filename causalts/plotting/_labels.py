# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Edge-label placement shared by the graph plots.

``place_along`` puts labels at points along a drawn curve, and
``declutter_labels`` moves overlapping labels apart: first along their own
edge, then sideways, so no two label boxes overlap.
"""

import numpy as np

# Arc-length offsets tried along the label's edge, nearest first.
_ALONG = (0.0, -0.1, 0.1, -0.2, 0.2, -0.28, 0.28)
# Sideways nudges, in label-box sizes, tried when sliding is not enough.
_NUDGES = [
    (dx, dy)
    for k in (1, 2, 3, 4, 6, 8)
    for dx, dy in ((0, k), (0, -k), (k, 0), (-k, 0), (k, k), (-k, k), (k, -k), (-k, -k))
]


def sample_path(path, n=40):
    """Points along an open (Bezier) *path*: *n* per segment, no closing chord."""
    points = []
    t = np.linspace(0.0, 1.0, n)
    for k, (curve, _) in enumerate(path.iter_bezier()):
        pts = curve(t if k == 0 else t[1:])  # BezierSegment is callable
        points.append(np.atleast_2d(pts))
    return np.vstack(points) if points else np.asarray(path.vertices, dtype=float)


def curve_point(curve, frac):
    """Point at arc-length fraction *frac* (0..1) of the polyline *curve*."""
    curve = np.asarray(curve, dtype=float)
    seg = np.hypot(*np.diff(curve, axis=0).T)
    total = seg.sum()
    if total == 0:
        return curve[0]
    s = np.clip(frac, 0.0, 1.0) * total
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    k = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
    t = (s - cum[k]) / seg[k] if seg[k] else 0.0
    return curve[k] + t * (curve[k + 1] - curve[k])


def curve_fraction(curve, point):
    """Arc-length fraction of the polyline vertex closest to *point*."""
    curve = np.asarray(curve, dtype=float)
    k = int(np.argmin(np.sum((curve - np.asarray(point)) ** 2, axis=1)))
    seg = np.hypot(*np.diff(curve, axis=0).T)
    total = seg.sum()
    return float(seg[:k].sum() / total) if total else 0.5


def place_along(centre_frac, n, spacing=0.2):
    """Arc-length fractions for *n* labels spread around *centre_frac*.

    The labels stay within 0.1..0.9 of the edge, each at its own spot: the
    spacing shrinks to fit, and the block shifts rather than clips.
    """
    lo, hi = 0.1, 0.9
    if n > 1:
        spacing = min(spacing, (hi - lo) / (n - 1))
    offsets = (np.arange(n) - (n - 1) / 2) * spacing
    shift = 0.0
    if centre_frac + offsets[0] < lo:
        shift = lo - (centre_frac + offsets[0])
    elif centre_frac + offsets[-1] > hi:
        shift = hi - (centre_frac + offsets[-1])
    return [float(centre_frac + o + shift) for o in offsets]


class LabelRecord:
    """A drawn label, the curve it may slide along and where it sits on it."""

    def __init__(self, text, curve=None, frac=None):
        self.text = text
        self.curve = None if curve is None else np.asarray(curve, dtype=float)
        self.frac = frac


def _overlap(a, b):
    """Overlap area of two boxes ``(x0, y0, x1, y1)``."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def declutter_labels(ax, records, obstacles=(), pad=2.0, obstacle_pad=3.0):
    """Move the labels in *records* so their boxes do not overlap.

    Labels are placed in order; each keeps its spot if it is free, else it
    slides along its edge (``record.curve``, in the text's coordinates),
    then is nudged sideways. *obstacles* are display-space boxes (e.g. the
    nodes and their names): a label moves off its edge rather than cover
    one, but never at the price of an overlap with another label. *pad* is
    the gap, in pixels, kept between labels, and *obstacle_pad* the gap
    kept around each obstacle. Positions are computed for the current
    figure size and limits.
    """
    if not records:
        return
    ax.apply_aspect()
    m = obstacle_pad
    obstacles = [(x0 - m, y0 - m, x1 + m, y1 + m) for x0, y0, x1, y1 in obstacles]
    placed = []
    for rec in records:
        txt = rec.text
        trans = txt.get_transform()
        box = txt.get_window_extent()
        half = np.array([box.width, box.height]) / 2 + pad / 2
        origin = np.asarray(txt.get_position(), dtype=float)

        anchors = [origin]
        if rec.curve is not None and len(rec.curve) > 1:
            frac = rec.frac if rec.frac is not None else 0.5
            anchors = [
                curve_point(rec.curve, frac + d)
                for d in _ALONG
                if 0.08 <= frac + d <= 0.92
            ] or [origin]
        anchors_px = [trans.transform(a) for a in anchors]
        size = 2 * half
        nudged = [
            p + np.multiply((dx, dy), size) for dx, dy in _NUDGES for p in anchors_px
        ]

        def cost(p):
            b = (p[0] - half[0], p[1] - half[1], p[0] + half[0], p[1] + half[1])
            labels = sum(_overlap(b, o) for o in placed)
            nodes = sum(_overlap(b, o) for o in obstacles)
            return labels, nodes, b

        # Clear of labels and nodes, on the edge before off it, nearest first.
        scored = {
            "on": [(p, *cost(p)) for p in anchors_px],
            "off": [(p, *cost(p)) for p in nudged],
        }
        best = None
        for group in ("on", "off"):
            free = [s for s in scored[group] if s[1] == 0 and s[2] == 0]
            if free:
                best = free[0]
                break
        if best is None:
            # No spot clear of both: keep labels apart, then cover the
            # least of the nodes.
            for group in ("on", "off"):
                free = [s for s in scored[group] if s[1] == 0]
                if free:
                    best = min(free, key=lambda s: s[2])
                    break
        if best is None:  # crowded beyond the nudges: least overlap wins
            best = min(scored["on"] + scored["off"], key=lambda s: (s[1], s[2]))
        p, b = best[0], best[3]
        placed.append(b)
        txt.set_position(trans.inverted().transform(p))
