"""Export the ZeroPoint mark to every PNG the project uses.

    pip install cairosvg
    python assets/brand/mark.py

The mark is drawn by hand and its masters are the two SVG files next to this
script: zeropoint-mark.svg, with six rings, and zeropoint-mark-small.svg, with
two thicker rings, for 48 px and below. They are never redrawn or edited by
code; this script only rasterises them.
"""

from __future__ import annotations

import os
import shutil

import cairosvg

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..")
DOCS = os.path.join(ASSETS, "..", "docs", "assets")
FULL = os.path.join(HERE, "zeropoint-mark.svg")
SMALL = os.path.join(HERE, "zeropoint-mark-small.svg")


def main() -> None:
    for master, width, out in (
        (FULL, 1024, os.path.join(HERE, "zeropoint-mark.png")),
        (FULL, 256, os.path.join(HERE, "zeropoint-mark-256.png")),
        (SMALL, 256, os.path.join(DOCS, "logo.png")),  # shown at about 28 px in the docs header
        (SMALL, 180, os.path.join(DOCS, "favicon.png")),
    ):
        cairosvg.svg2png(url=master, write_to=out, output_width=width)
    shutil.copyfile(SMALL, os.path.join(ASSETS, "favicon.svg"))
    print("exported the mark")


if __name__ == "__main__":
    main()
