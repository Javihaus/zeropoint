"""The ZeroPoint identity for figures drawn with Matplotlib.

Every chart and diagram of the project imports this module, so a figure
cannot pick its own colours or fonts. The values are the tokens of DESIGN.md.

    import sys; sys.path.insert(0, "assets/brand")
    import zp_style as zp
    zp.use()
"""

from __future__ import annotations

import os

import matplotlib
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))

# -- colour tokens (DESIGN.md) ------------------------------------------------
INK = "#1C1C1E"  # text, ZeroPoint in charts, outlines
GRAPHITE = "#6B6964"  # secondary text, captions, ticks: 5.5:1 on paper
STONE_DARK = "#8E8A83"  # axes and rules that carry meaning
STONE = "#B9B5AD"  # the other systems in a chart
SAND = "#D8D4CC"  # fills, hairlines, the lighter series
IVORY = "#F0EEE9"  # raised surfaces, shaded regions
PAPER = "#FFFFFF"  # background
SIGNAL = "#FF5A1F"  # the zero point, and the answer none: fills and marks only
SIGNAL_DEEP = "#C43D0B"  # the same signal as text or a thin line: 5.2:1 on paper

# Ink on a signal fill reads at 5.5:1; white on it does not (3.1:1).
ON_SIGNAL = INK


def use() -> None:
    """Load the brand fonts and the chart defaults."""
    for f in os.listdir(os.path.join(HERE, "fonts")):
        if f.endswith(".ttf"):
            fm.fontManager.addfont(os.path.join(HERE, "fonts", f))
    matplotlib.rcParams.update(
        {
            "font.family": "Jost",
            "font.size": 13,
            "text.color": INK,
            "axes.labelcolor": GRAPHITE,
            "axes.edgecolor": STONE_DARK,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": SAND,
            "grid.linewidth": 0.8,
            "xtick.color": GRAPHITE,
            "ytick.color": GRAPHITE,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.prop_cycle": matplotlib.cycler(color=[INK, STONE, SAND, GRAPHITE]),
        }
    )


MONO = "IBM Plex Mono"
