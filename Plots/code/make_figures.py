"""Step 2 of 2. Draw the two charts of the README and BENCHMARK.md from Plots/data/benchmark_points.csv.

    python Plots/code/make_figures.py                   # writes Plots/figures/accuracy-chart.png and silent-mistakes-chart.png
    python Plots/code/make_figures.py --publish-assets  # also copies both to assets/, where the README reads them

The only input is the CSV. Nothing is random, nothing is typed in by hand: every number on a chart comes from a
row of the CSV, and the positions of the labels are fixed in LABELS below. Same CSV, same library versions
(Plots/requirements.txt), same pixels.

What the charts show
  x   median time per decision, log scale
  y   right decision, none included (accuracy chart), or silent mistakes: an option picked with probability 0.9
      or more on the cases with no right option (silent-mistakes chart)
  Marker shape tells where the system ran: circle on a 2-core CPU, square on a GPU, diamond through a hosted API
  (network included). ZeroPoint is the only orange mark. Every point has its own label, so no point is anonymous.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

PLOTS = Path(__file__).resolve().parents[1]
REPO = PLOTS.parent
DATA = PLOTS / "data" / "benchmark_points.csv"
FIGURES = PLOTS / "figures"
ASSETS = REPO / "assets"

# The identity of the project (colours and fonts) lives in one place: assets/brand/zp_style.py.
sys.path.insert(0, str(REPO / "assets" / "brand"))
import zp_style as zp  # noqa: E402

W, H, DPI = 2400, 1500, 200  # pixels of the PNG: 12 x 7.5 inches at 200 dpi
AX = (250, 345, 2020, 860)  # left, bottom, width, height of the plot area, in pixels
XLIM = (10, 20000)
XTICKS = [10, 30, 100, 300, 1000, 3000, 10000]
XTICKLABELS = ["10 ms", "30 ms", "100 ms", "300 ms", "1 s", "3 s", "10 s"]
MARKERS = {"CPU": "o", "GPU": "s", "API": "D"}
SIZES = {"CPU": 125, "GPU": 105, "API": 95}  # marker area in points^2; a diamond looks larger, so it is smaller
HARDWARE_TEXT = {"CPU": "2-core CPU", "GPU": "NVIDIA L4 GPU", "API": "Hosted API, network included"}

pt = lambda px: px * 72 / DPI  # pixels of the PNG -> points


def setup_style() -> None:
    """Seaborn theme first, then the project identity on top of it (the order matters: set_theme resets rcParams)."""
    sns.set_theme(style="white", context="notebook")
    zp.use()
    try:  # fail loudly: a silent fallback to another font would change every pixel
        for family in ("Jost", zp.MONO):
            fm.findfont(family, fallback_to_default=False)
    except ValueError as e:
        raise SystemExit(f"Brand font missing ({e}). The fonts are in assets/brand/fonts.") from e
    plt.rcParams.update({"axes.grid": False, "savefig.dpi": DPI, "figure.dpi": DPI})


# -- labels ---------------------------------------------------------------------------------------------------------
# One entry per point. Offsets are in pixels of the PNG, from the point.
#   side    where the text block sits against the point: above, below, right or left
#   dx, dy  extra shift of the block
#   r       distance from the centre of the mark to the text
# Entries with "tag" are the small one-line labels of the crowded groups (Claude and GPT), joined to their mark by a
# thin line: text position (dx, dy) from the mark and the alignment.
LABELS = {
    "accuracy": {
        "zeropoint": dict(side="below", color=zp.SIGNAL_DEEP),
        "strands_none": dict(side="above"),
        "strands_none@cpu": dict(side="above", dx=50),
        "clef_flash_none": dict(side="below"),
        "laya_none": dict(side="below"),
        "llm_jev-1_14_0": dict(side="right", dx=22, dy=-38),
        "nli": dict(side="right"),
        "semantic_router": dict(side="right"),
        "llm_claude-haiku-5-5": dict(tag=(0, 62, "center")),
        "llm_claude-sonnet-5-5": dict(tag=(-30, 70, "right")),
        "llm_claude-opus-5-5": dict(tag=(26, 70, "left")),
        "llm_gpt-6-luna": dict(tag=(-30, -70, "right")),
        "llm_gpt-6_1-terra": dict(tag=(-5, -92, "center")),
        "llm_gpt-6_1-sol": dict(tag=(30, -70, "left")),
    },
    "silent": {
        "zeropoint": dict(side="above", color=zp.SIGNAL_DEEP),
        "strands_none": dict(side="below"),
        "strands_none@cpu": dict(side="above", dx=30),
        "clef_flash_none": dict(side="right"),
        "laya_none": dict(side="right"),
        "llm_jev-1_14_0": dict(side="above"),
        "nli": dict(side="below"),
        "llm_claude-haiku-5-5": dict(tag=(0, -55, "center")),
        "llm_claude-sonnet-5-5": dict(tag=(-10, -55, "center")),
        "llm_claude-opus-5-5": dict(tag=(22, -55, "left")),
        "llm_gpt-6-luna": dict(tag=(-45, 5, "right")),
        "llm_gpt-6_1-terra": dict(tag=(-30, 40, "right")),
        "llm_gpt-6_1-sol": dict(tag=(30, 45, "left")),
    },
}
# Heading of a group of points: its name and range, where it sits against the group, and an extra shift.
GROUPS = {
    "accuracy": {
        "Claude": dict(name="Claude 5.5 · API", side="above", dx=0, dy=60),
        "GPT": dict(name="GPT-6 and 6.1 · API", side="below", dx=110, dy=-95),
    },
    "silent": {
        "Claude": dict(name="Claude 5.5 · API", side="below", dx=0, dy=-75),
        "GPT": dict(name="GPT-6 and 6.1 · API", side="right", dx=20, dy=0),
    },
}

pct = lambda v: f"{v:.1f}%"
secs = lambda ms: f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:,.0f} ms"


def _text_block(ax, x, y, name, sub, side, color, r=19, dx=0, dy=0):
    """The name of a system in Jost and its two numbers in Plex Mono, put at its mark."""
    kw = dict(textcoords="offset pixels", zorder=6, annotation_clip=False)
    if side == "above":
        ha, xo, yn, ys, vn, vs = "center", dx, r + 50 + dy, r + 8 + dy, "bottom", "bottom"
    elif side == "below":
        ha, xo, yn, ys, vn, vs = "center", dx, -(r + 8) + dy, -(r + 52) + dy, "top", "top"
    elif side == "right":
        ha, xo, yn, ys, vn, vs = "left", r + 14 + dx, 3 + dy, -3 + dy, "bottom", "top"
    else:
        ha, xo, yn, ys, vn, vs = "right", -(r + 14) + dx, 3 + dy, -3 + dy, "bottom", "top"
    ax.annotate(name, (x, y), (xo, yn), fontsize=pt(40), color=color, weight="semibold", ha=ha, va=vn, **kw)
    ax.annotate(sub, (x, y), (xo, ys), fontsize=pt(33), color=color, family=zp.MONO, ha=ha, va=vs, **kw)


def _tag(ax, x, y, text, dx, dy, ha):
    ax.annotate(
        text, (x, y), (dx, dy), textcoords="offset pixels", fontsize=pt(33), color=zp.GRAPHITE, family=zp.MONO,
        ha=ha, va="center", zorder=6, annotation_clip=False,
        arrowprops=dict(arrowstyle="-", color=zp.STONE_DARK, lw=pt(2), shrinkA=2, shrinkB=11),
    )


def draw(metric: str, df: pd.DataFrame, out: Path) -> None:
    silent = metric == "silent"
    col = "silent_pct" if silent else "right_pct"
    d = df.dropna(subset=[col]).copy()  # Semantic Router has no probabilities: not in the silent-mistakes chart
    d["is_zp"] = d["family"].eq("ZeroPoint")

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes([AX[0] / W, AX[1] / H, AX[2] / W, AX[3] / H])
    ylim = (-10, 32.5) if silent else (10, 72)
    yticks = [0, 10, 20, 30] if silent else [10, 20, 30, 40, 50, 60, 70]

    # Grid, axes and ticks.
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*ylim)
    ax.set_xticks(XTICKS, XTICKLABELS)
    ax.set_yticks(yticks, [f"{t}%" for t in yticks])
    ax.minorticks_off()
    ax.grid(axis="y", color=zp.SAND, lw=pt(2), zorder=0.5)
    sns.despine(ax=ax)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(zp.STONE_DARK)
        ax.spines[s].set_linewidth(pt(4))
    ax.tick_params(colors=zp.GRAPHITE, labelsize=pt(38), length=0, pad=pt(20))
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_family(zp.MONO)
    ax.set_xlabel("Median time per decision", fontsize=pt(44), color=zp.GRAPHITE, weight="medium", labelpad=pt(26))
    ax.set_ylabel("Silent mistakes" if silent else "Right decision", fontsize=pt(44), color=zp.GRAPHITE,
                  weight="medium", labelpad=pt(28))

    # The same Strands Decider model on a GPU and on a CPU: a thin dashed line says it is one system.
    sd = d[d["family"].eq("Strands Decider")]
    sns.lineplot(data=sd, x="ms_median", y=col, color=zp.STONE_DARK, lw=pt(3), ls=(0, (4, 3)), errorbar=None,
                 sort=False, ax=ax, zorder=2)

    # The points. Hue: ZeroPoint against the rest. Marker: where it ran.
    sns.scatterplot(
        data=d, x="ms_median", y=col, hue="is_zp", palette={True: zp.SIGNAL, False: zp.STONE},
        style="hardware", markers=MARKERS, size="hardware", sizes=SIZES, edgecolor=zp.GRAPHITE, linewidth=pt(3),
        legend=False, clip_on=False, ax=ax, zorder=4,
    )
    z = d[d["is_zp"]]  # the orange mark gets the black outline of the identity
    sns.scatterplot(data=z, x="ms_median", y=col, marker="o", s=SIZES["CPU"], facecolor=zp.SIGNAL,
                    edgecolor=zp.INK, linewidth=pt(3), legend=False, clip_on=False, ax=ax, zorder=5)

    # Labels.
    spec = LABELS[metric]
    for _, r in d.iterrows():
        lab = spec[r["system_id"]]
        x, y = r["ms_median"], r[col]
        if "tag" in lab:
            dx, dy, ha = lab["tag"]
            _tag(ax, x, y, r["model"], dx, dy, ha)
            continue
        sub = f"{pct(y)} · {secs(x)}" + (" on a CPU" if r["system_id"] == "strands_none@cpu" else "")
        r_px = 34 if r["hardware"] == "GPU" else 19
        _text_block(ax, x, y, r["system"], sub, lab["side"], lab.get("color", zp.GRAPHITE), r_px,
                    lab.get("dx", 0), lab.get("dy", 0))
    for family, g in GROUPS[metric].items():
        m = d[d["family"].eq(family)]
        gx = (m["ms_median"].min() * m["ms_median"].max()) ** 0.5  # middle of the group on a log axis
        gy = m[col].max() if g["side"] == "above" else m[col].min() if g["side"] == "below" else m[col].mean()
        x_text = m["ms_median"].max() if g["side"] == "right" else gx
        rng = (f"{pct(m[col].min())}–{pct(m[col].max())} · "
               f"{secs(m['ms_median'].min())}–{secs(m['ms_median'].max())}")
        _text_block(ax, x_text, gy, g["name"], rng, g["side"], zp.GRAPHITE, 19, g["dx"], g["dy"])

    # Title, subtitle, legend of the markers and notes.
    if silent:
        title = "Few confident mistakes, in 42 ms on a CPU"
        sub = ("How often a system picks an option with at least 90% confidence when none is right, "
               "and how long it takes  ·  900 new cases")
        note = ("Each label: silent mistakes, and median time per decision. API systems were called from Google Colab, "
                "network included;\nthe rest ran on a 2-core CPU, or on the GPU where marked. "
                "Semantic Router gives no probabilities: not shown.")
    else:
        title = "As often right as the best systems, in 42 ms on a CPU"
        sub = "How often the answer is right, none included, and how long it takes  ·  900 new cases"
        note = ("Each label: right decision, none included, and median time per decision. API systems were called from "
                "Google Colab, network included;\nthe rest ran on a 2-core CPU, or on the GPU where marked. "
                "Half of the cases have no right option: a random guess, with none as one more option, is right in about 13%.")
    fig.text(AX[0] / W, 1 - 52 / H, title, fontsize=pt(66), color=zp.INK, weight="semibold", va="top")
    fig.text(AX[0] / W, 1 - 142 / H, sub, fontsize=pt(36), color=zp.GRAPHITE, va="top")
    fig.text(AX[0] / W, 26 / H, note, fontsize=pt(28), color=zp.GRAPHITE, va="bottom", linespacing=1.45)

    handles = [Line2D([], [], ls="", marker=MARKERS[k], markersize=pt(30) * (SIZES[k] / SIZES["CPU"]) ** 0.5,
                      markerfacecolor=zp.STONE, markeredgecolor=zp.GRAPHITE, markeredgewidth=pt(3))
               for k in MARKERS]
    leg = fig.legend(handles, [HARDWARE_TEXT[k] for k in MARKERS], loc="upper right", ncols=3, frameon=False,
                     bbox_to_anchor=((AX[0] + AX[2]) / W, 1 - 186 / H), prop=dict(size=pt(34)),
                     handletextpad=0.4, columnspacing=1.6, borderaxespad=0)
    for t in leg.get_texts():
        t.set_color(zp.GRAPHITE)

    out.parent.mkdir(parents=True, exist_ok=True)
    # metadata Software=None: matplotlib would otherwise write its version into the file.
    fig.savefig(out, dpi=DPI, facecolor=zp.PAPER, metadata={"Software": None})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--publish-assets", action="store_true", help="also copy the two PNGs to assets/ (the README reads them there)")
    args = ap.parse_args()

    setup_style()
    df = pd.read_csv(DATA, dtype={"model": "string"}, keep_default_na=True).fillna({"model": ""})
    outputs = {"accuracy": FIGURES / "accuracy-chart.png", "silent": FIGURES / "silent-mistakes-chart.png"}
    for metric, path in outputs.items():
        draw(metric, df, path)
        print(f"wrote {path.relative_to(REPO)}")
        if args.publish_assets:
            shutil.copyfile(path, ASSETS / path.name)
            print(f"copied to assets/{path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
