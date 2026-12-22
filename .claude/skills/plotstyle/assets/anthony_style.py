"""Helpers for producing figures in Anthony Ciavarella's plotting style.

Usage
-----
    import sys; sys.path.insert(0, r"C:\\Users\\Work\\.claude\\skills\\plotstyle\\assets")
    import anthony_style as aps
    aps.use_style()
    fig, ax = plt.subplots(figsize=aps.figsize(1))
    ...
    aps.add_icon(ax, "quantum")       # ONLY if Anthony explicitly asks for icons
    aps.save(fig, "meson_number_ibm.pdf")

Everything here is a thin layer over plain matplotlib; the measured rcParams
live in anthony.mplstyle next to this file.
"""
from __future__ import annotations

import os

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STYLE = os.path.join(HERE, "anthony.mplstyle")

# Named CSS colors, in the order they are used in the papers.
COLORS = ["darkcyan", "purple", "darkorange", "green", "blue", "black"]
# Marker order used when several data series share a plot (2411.05915 truncation figures).
MARKERS = ["o", "^", "D", "s", "v", "p"]

# Roles that recur across papers.
EXACT = "purple"        # exact / classical / MPS reference curve (solid line)
HARDWARE = "darkcyan"   # quantum-hardware data (markers with error bars)
SINGLE = "darkcyan"     # the color for a plot with a single series
REFERENCE = "black"     # exact diagonalization or extrapolated points when they are not the main series

_FIGSIZES = {1: (6, 4), 2: (12, 5), 3: (14, 5)}


def use_style() -> None:
    """Activate the style (call once, before creating figures)."""
    plt.style.use(STYLE)


def figsize(panels: int = 1) -> tuple[float, float]:
    """Canvas size in inches.

    1 -> (6, 4): single figure, included at width=8.6cm (two-column revtex) or 0.5\\linewidth.
    2 -> (12, 5): two side-by-side panels via plt.subplots(1, 2), included at \\linewidth.
    3 -> (14, 5): wide two/three-panel row, included at \\linewidth.
    """
    return _FIGSIZES.get(panels, (6 * panels * 0.8, 5))


def style_cycle(n: int):
    """Yield (color, marker) pairs for n data series."""
    for i in range(n):
        yield COLORS[i % len(COLORS)], MARKERS[i % len(MARKERS)]


def add_icon(ax, kind: str = "quantum", loc: str | tuple = "upper right", size: float = 0.17):
    """Only call this when Anthony explicitly asks for icons.

    Place the IQuS-style 'Q' (quantum hardware) or 'C' (classical simulation) icon in the axes.

    kind: "quantum"/"q" for results from quantum hardware, "classical"/"c" for classical
          simulations (MPS, exact diagonalization).
    loc:  "upper right", "upper left", "upper center", "corner" (straddling the top-right corner,
          for heatmaps), or an (x, y) lower-left corner in axes fraction.
    size: icon height as a fraction of the axes height (about 0.6 in on a 6x4 figure).
    """
    k = kind.lower()[0]
    fname = {"q": "icon_quantum.png", "c": "icon_classical.png"}[k]
    img = mpimg.imread(os.path.join(HERE, fname))
    h_px, w_px = img.shape[:2]
    # convert icon aspect into axes-fraction width using the axes' physical aspect
    fig = ax.figure
    bbox = ax.get_position()
    ax_w_in = bbox.width * fig.get_figwidth()
    ax_h_in = bbox.height * fig.get_figheight()
    w = size * (w_px / h_px) * ax_h_in / ax_w_in
    pad = 0.02
    if isinstance(loc, tuple):
        x, y = loc
    elif loc == "corner":
        # straddles the top-right corner of the axes (used on space-time heatmaps)
        x, y = 1 - 0.6 * w, 1 - 0.4 * size
    else:
        y = 1 - size - pad
        x = {"upper right": 1 - w - pad, "upper left": pad, "upper center": 0.5 - w / 2}[loc]
    iax = ax.inset_axes([x, y, w, size])
    iax.set_zorder(10)
    iax.imshow(img, interpolation="bilinear")
    iax.set_aspect("equal")
    iax.axis("off")
    return iax


def hardware_vs_classical(ax, t, classical, t_hw, hw, hw_err=None, *,
                          classical_label="Classical", hw_label="ibm_torino",
                          classical_color=EXACT, hw_color=HARDWARE, icon=False):
    """Standard comparison: classical result as a solid line, hardware as markers with error bars.
    icon=True adds the Q icon; leave it False unless Anthony explicitly asks for icons."""
    ax.plot(t, classical, color=classical_color, label=classical_label)
    ax.errorbar(t_hw, hw, yerr=hw_err, color=hw_color, marker="D", ls="none", label=hw_label)
    ax.legend()
    if icon:
        add_icon(ax, "quantum", loc="upper center")
    return ax


def spacetime_heatmap(ax, data, *, x=None, t=None, vmin=0.0, vmax=1.0, colorbar=True, cax=None):
    """Space-time evolution of a local observable: x on the horizontal axis, t increasing downward,
    rainbow colormap, colorbar on the right (2411.05915 string-breaking figures)."""
    data = np.asarray(data)
    nt, nx = data.shape
    x0, x1 = (x[0], x[-1]) if x is not None else (0, nx - 1)
    t0, t1 = (t[0], t[-1]) if t is not None else (0, nt - 1)
    im = ax.imshow(data, cmap="rainbow", vmin=vmin, vmax=vmax, aspect="auto",
                   extent=[x0 - 0.5, x1 + 0.5, t1 + 0.5, t0 - 0.5], interpolation="nearest")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    if colorbar:
        ax.figure.colorbar(im, ax=ax if cax is None else None, cax=cax)
    return im


def save(fig, path: str, **kw) -> None:
    """Save as vector PDF with a tight bounding box (the way every figure in the papers is stored)."""
    kw.setdefault("bbox_inches", "tight")
    fig.savefig(path, **kw)
