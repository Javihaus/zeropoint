"""Draw assets/how-it-works.png: why ZeroPoint can answer none and softmax cannot.

    python assets/brand/how_it_works.py

Each option is a well in an energy landscape; the flat ground between them is
energy zero, the level that stands for none of these. A text that fits no
option rests on the ground, at the zero point. The probabilities in the bars
are the ones the README states for this message.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zp_style as zp
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "how-it-works.png")


def main() -> None:
    zp.use()
    fig = plt.figure(figsize=(16, 9.33), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.33)
    ax.axis("off")

    # -- the question
    ax.text(8, 8.72, "Which team should handle this message?", ha="center", va="center",
            fontsize=15, color=zp.GRAPHITE)
    ax.text(8, 8.12, "“Can I change my delivery address?”", ha="center", va="center",
            fontsize=25, fontweight=500, color=zp.INK)

    # -- the landscape: two wells, flat ground at zero in between
    G = 5.0  # ground level, energy zero
    x = np.linspace(0.6, 15.4, 900)
    wells = [(3.25, 1.65, 0.62), (12.75, 1.65, 0.62)]  # centre, depth, width
    y = G - sum(a * np.exp(-((x - c) ** 2) / (2 * s**2)) for c, a, s in wells)
    ax.fill_between(x, y, 2.7, color=zp.IVORY, zorder=1, lw=0)
    ax.plot(x, y, color=zp.INK, lw=2.2, zorder=3, solid_capstyle="round")
    ax.text(15.35, G + 0.22, "energy landscape", ha="right", va="bottom", fontsize=13,
            color=zp.GRAPHITE)

    # -- the option labels, joined to what they stand for
    def tag(cx, text, fill, edge, tcolor):
        w = 0.16 * len(text) + 0.9
        lw = 2.2 if edge == zp.SIGNAL else 1.4
        ax.add_patch(FancyBboxPatch((cx - w / 2, 6.55), w, 0.62,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=fill, ec=edge, lw=lw, zorder=4))
        ax.text(cx, 6.86, text, ha="center", va="center", fontsize=16, fontweight=500,
                color=tcolor, zorder=5)

    tag(3.25, "Billing", zp.PAPER, zp.INK, zp.INK)
    tag(12.75, "Technical", zp.PAPER, zp.INK, zp.INK)
    tag(8.0, "None of these", zp.PAPER, zp.SIGNAL, zp.SIGNAL_DEEP)
    for cx, y1 in ((3.25, G - 1.62), (12.75, G - 1.62)):
        ax.plot([cx, cx], [6.5, y1 + 0.12], color=zp.STONE_DARK, lw=1.1, ls=(0, (2, 3)), zorder=2)

    # -- depth and width of a well
    c, a, s = wells[0]
    ax.annotate("", (1.35, G - a), (1.35, G), arrowprops={"arrowstyle": "<->", "color": zp.GRAPHITE,
                "lw": 1.1, "shrinkA": 0, "shrinkB": 0})
    ax.plot([1.2, c - 0.2], [G - a, G - a], color=zp.STONE_DARK, lw=0.9, ls=(0, (2, 3)))
    ax.text(1.12, G - a / 2, "$A_y$", ha="right", va="center", fontsize=19, color=zp.INK)
    half = s * np.sqrt(2 * np.log(2))
    ax.annotate("", (c - half - 0.05, G - a / 2), (c + half + 0.05, G - a / 2),
                arrowprops={"arrowstyle": "<->", "color": zp.GRAPHITE, "lw": 1.1, "shrinkA": 0, "shrinkB": 0})
    ax.text(c, G - a / 2 + 0.2, "$s_y$", ha="center", va="bottom", fontsize=19, color=zp.INK)

    # -- the text rests on the ground: the real sphere, and the zero point under it
    R = 0.62
    sphere = Image.open(os.path.join(HERE, "..", "zeropoint-logo.png")).convert("RGBA")
    sphere = sphere.crop((160, 128, 864, 832))  # the sphere alone, without its shadow
    ax.imshow(np.asarray(sphere), extent=(8 - R, 8 + R, G + 0.03, G + 0.03 + 2 * R), zorder=6,
              interpolation="lanczos")
    ax.add_patch(Ellipse((8.0, G), 0.26, 0.11, color=zp.SIGNAL, zorder=7))
    ax.plot([8, 8], [G + 2 * R + 0.1, 6.5], color=zp.SIGNAL_DEEP, lw=1.1, ls=(0, (2, 3)), zorder=2)
    ax.text(8.0, G - 0.32, "E = 0", ha="center", va="top", fontsize=16, fontweight=500,
            color=zp.SIGNAL_DEEP, zorder=7)
    ax.text(8 + R + 0.16, G + R + 0.05, "$z$", ha="left", va="center", fontsize=19, color=zp.INK)

    # -- what each method answers
    X0, X1 = 3.0, 15.4
    W = X1 - X0

    def bar(yb, parts):
        x0 = X0
        for frac, colour, label in parts:
            w = W * frac
            ax.add_patch(Rectangle((x0, yb), w, 0.44, fc=colour, ec="none", zorder=3))
            if label:
                ax.text(x0 + 0.2, yb + 0.22, label, ha="left", va="center", fontsize=13.5,
                        family=zp.MONO, color=zp.INK, zorder=4)
            x0 += w

    ax.text(0.6, 1.62, "ZeroPoint", ha="left", va="center", fontsize=17, fontweight=600)
    bar(1.37, [(0.025, zp.STONE, ""), (0.015, zp.SAND, ""), (0.96, zp.SIGNAL, "none 0.96")])
    ax.text(0.6, 0.82, "Softmax", ha="left", va="center", fontsize=17, fontweight=500,
            color=zp.GRAPHITE)
    bar(0.57, [(0.55, zp.STONE, "billing 0.55"), (0.45, zp.SAND, "technical 0.45")])

    fig.savefig(OUT, dpi=150, facecolor=zp.PAPER)
    print("wrote", os.path.relpath(OUT))


if __name__ == "__main__":
    main()
