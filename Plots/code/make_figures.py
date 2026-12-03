"""Step 2 of 2. Draw the two charts of the README and BENCHMARK.md from Plots/data/benchmark_points.csv.

    python Plots/code/make_figures.py                   # writes Plots/figures/accuracy-chart.png and silent-mistakes-chart.png
    python Plots/code/make_figures.py --publish-assets  # also copies both to assets/, where the README reads them

The only input is the CSV. Nothing is random and nothing is typed in by hand: every number on a chart is a row of the
CSV, and the position of every label is fixed in LABELS below. Same CSV and same library versions
(Plots/requirements.txt) give the same pixels.

The charts use seaborn's own look: the whitegrid theme, a seaborn colour palette, and the legend seaborn builds from
the data. Only ZeroPoint is set apart, in orange.

  x       median time per decision, log scale
  y       right decision, none included (accuracy chart), or silent mistakes: an option picked with probability 0.9
          or more on the cases with no right option (silent-mistakes chart)
  colour  the system
  marker  where it ran: circle on a 2-core CPU, square on a GPU, diamond through a hosted API (network included)
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

PLOTS = Path(__file__).resolve().parents[1]
REPO = PLOTS.parent
DATA = PLOTS / "data" / "benchmark_points.csv"
FIGURES = PLOTS / "figures"
ASSETS = REPO / "assets"

FIGSIZE = (13, 7.5)  # inches; at 200 dpi the PNG is 2600 x 1500 pixels
DPI = 200
ORANGE = "#FF5A1F"  # ZeroPoint, the colour of the project mark

# Order of the systems in the legend, and their colours: seaborn's "deep" palette without its orange, which is ZeroPoint's.
SYSTEMS = ["ZeroPoint", "Claude", "GPT", "Jev", "Strands Decider", "Clef-flash", "Laya", "Zero-shot NLI", "Semantic Router"]
_DEEP = sns.color_palette("deep")
PALETTE = dict(zip(SYSTEMS, [ORANGE] + [_DEEP[i] for i in (0, 2, 3, 4, 5, 6, 7, 9)]))
HARDWARE = {"CPU": "CPU, 2 cores", "GPU": "GPU, NVIDIA L4", "API": "Hosted API"}
MARKERS = {"CPU, 2 cores": "o", "GPU, NVIDIA L4": "s", "Hosted API": "D"}

XLIM = (10, 20000)
XTICKS = [10, 30, 100, 300, 1000, 3000, 10000]
XTICKLABELS = ["10 ms", "30 ms", "100 ms", "300 ms", "1 s", "3 s", "10 s"]

# -- labels ---------------------------------------------------------------------------------------------------------
# One entry per point: where its text sits against the mark ("above", "below", "left" or "right"), and an extra shift
# in points. An entry with "tag" is a short label joined to its mark by a thin line: (dx, dy, alignment) in points.
LABELS = {
    "accuracy": {
        "zeropoint": dict(pos="below", dy=-4),
        "strands_none": dict(pos="above"),
        "strands_none@cpu": dict(pos="above"),
        "clef_flash_none": dict(pos="below"),
        "laya_none": dict(pos="below"),
        "llm_jev-1_14_0": dict(pos="right", dy=-12),
        "nli": dict(pos="right"),
        "semantic_router": dict(pos="right"),
        "llm_claude-haiku-5-5": dict(tag=(0, 24, "center")),
        "llm_claude-sonnet-5-5": dict(tag=(-18, 34, "right")),
        "llm_claude-opus-5-5": dict(tag=(14, 34, "left")),
        "llm_gpt-6-luna": dict(tag=(-18, -30, "right")),
        "llm_gpt-6_1-terra": dict(tag=(0, -42, "center")),
        "llm_gpt-6_1-sol": dict(tag=(18, -30, "left")),
    },
    "silent": {
        "zeropoint": dict(pos="above", dy=2),
        "strands_none": dict(pos="below"),
        "strands_none@cpu": dict(pos="above"),
        "clef_flash_none": dict(pos="right"),
        "laya_none": dict(pos="right"),
        "llm_jev-1_14_0": dict(pos="above"),
        "nli": dict(pos="below"),
        "llm_claude-haiku-5-5": dict(tag=(0, -44, "center")),
        "llm_claude-sonnet-5-5": dict(tag=(-4, -44, "center")),
        "llm_claude-opus-5-5": dict(tag=(14, -44, "left")),
        "llm_gpt-6-luna": dict(tag=(-20, 6, "right")),
        "llm_gpt-6_1-terra": dict(tag=(-16, 22, "right")),
        "llm_gpt-6_1-sol": dict(tag=(16, 20, "left")),
    },
}

_POS = {  # offset in points, horizontal and vertical alignment
    "above": (0, 9, "center", "bottom"),
    "below": (0, -9, "center", "top"),
    "right": (9, 0, "left", "center"),
    "left": (-9, 0, "right", "center"),
}

pct = lambda v: f"{v:.1f}%"
secs = lambda ms: f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:,.0f} ms"


def setup_style() -> None:
    """The seaborn theme, and nothing on top of it but the figure size and the dpi."""
    sns.set_theme(context="notebook", style="whitegrid", font_scale=1.15)
    plt.rcParams.update({"figure.dpi": DPI, "savefig.dpi": DPI, "axes.titlelocation": "left"})


def _label(ax, row, spec, y_col, text_color):
    x, y = row["ms_median"], row[y_col]
    if "tag" in spec:
        dx, dy, ha = spec["tag"]
        ax.annotate(
            f"{row['model']} {pct(y)}", (x, y), (dx, dy), textcoords="offset points", ha=ha, va="center",
            fontsize=10.5, color="0.25", annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color="0.55", lw=0.8, shrinkA=1, shrinkB=6),
        )
        return
    dx, dy, ha, va = _POS[spec["pos"]]
    on_cpu = row["system_id"] == "strands_none@cpu"
    if row["family"] == "ZeroPoint":
        text, weight, size = f"ZeroPoint 2.0\n{pct(y)} · {secs(x)}", "bold", 12.5
    else:
        values = f"{pct(y)} · {secs(x)}" + (" on a CPU" if on_cpu else "")
        text, weight, size = f"{row['system']}\n{values}", "normal", 10.5
    ax.annotate(
        text, (x, y), (dx + spec.get("dx", 0), dy + spec.get("dy", 0)), textcoords="offset points", ha=ha, va=va,
        fontsize=size, fontweight=weight, color=text_color, linespacing=1.25, annotation_clip=False,
    )


def draw(metric: str, df: pd.DataFrame, out: Path) -> None:
    silent = metric == "silent"
    y_col = "silent_pct" if silent else "right_pct"
    d = df.dropna(subset=[y_col]).copy()  # Semantic Router gives no probabilities: not in the silent-mistakes chart
    d["System"] = pd.Categorical(d["family"], categories=SYSTEMS, ordered=True)
    d["Where it ran"] = pd.Categorical(d["hardware"].map(HARDWARE), categories=list(HARDWARE.values()), ordered=True)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # The same Strands Decider model on a GPU and on a CPU: a dashed line says it is one system.
    sd = d[d["family"].eq("Strands Decider")]
    sns.lineplot(data=sd, x="ms_median", y=y_col, color=PALETTE["Strands Decider"], lw=1.4, ls="--", alpha=0.7,
                 errorbar=None, sort=False, ax=ax, zorder=1)

    # Every point: colour is the system, marker is where it ran. The legend is seaborn's own.
    sns.scatterplot(
        data=d, x="ms_median", y=y_col, hue="System", hue_order=[k for k in SYSTEMS if k in set(d["family"])],
        palette=PALETTE,
        style="Where it ran", style_order=list(HARDWARE.values()), markers=MARKERS,
        s=150, edgecolor="white", linewidth=1.2, clip_on=False, ax=ax, zorder=3,
    )
    zp = d[d["family"].eq("ZeroPoint")]  # ZeroPoint is set apart: larger, with a dark outline
    sns.scatterplot(data=zp, x="ms_median", y=y_col, color=ORANGE, marker="o", s=300, edgecolor="0.15",
                    linewidth=1.8, legend=False, clip_on=False, ax=ax, zorder=5)

    for _, row in d.iterrows():
        color = "#C43D0B" if row["family"] == "ZeroPoint" else "0.3"
        _label(ax, row, LABELS[metric][row["system_id"]], y_col, color)

    # Axes.
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_xticks(XTICKS, XTICKLABELS)
    ax.minorticks_off()
    if silent:
        ax.set_ylim(-4.5, 30.5)
        ax.set_yticks([0, 5, 10, 15, 20, 25, 30])
    else:
        ax.set_ylim(10, 68)
        ax.set_yticks([10, 20, 30, 40, 50, 60])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xlabel("Median time per decision (log scale)")
    ax.set_ylabel("Silent mistakes" if silent else "Right decision")
    sns.despine(ax=ax)

    if silent:
        title = "Few confident mistakes, in 42 ms on a CPU"
        sub = ("How often a system picks an option with at least 90% confidence when none is right, "
               "and how long it takes. 900 new cases.")
        note = ("Each label: silent mistakes and median time per decision. API systems were called from Google Colab, "
                "network included. Semantic Router gives no probabilities: not shown.")
    else:
        title = "As often right as the best systems, in 42 ms on a CPU"
        sub = "How often the answer is right, none included, and how long it takes. 900 new cases."
        note = ("Each label: right decision and median time per decision. API systems were called from Google Colab, "
                "network included. Half of the cases have no right option:\na random guess, with none as one more "
                "option, is right in about 13%.")
    ax.set_title(title, fontsize=19, fontweight="bold", pad=34)
    ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=11.5, color="0.35", va="bottom")
    fig.text(0.075, 0.015, note, fontsize=9.5, color="0.35", va="bottom", linespacing=1.4)

    sns.move_legend(ax, "center left", bbox_to_anchor=(1.02, 0.5), frameon=False, labelspacing=0.55)
    fig.subplots_adjust(left=0.075, right=0.80, top=0.86, bottom=0.17)

    out.parent.mkdir(parents=True, exist_ok=True)
    # metadata Software=None: matplotlib would otherwise write its version into the file.
    fig.savefig(out, dpi=DPI, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def load() -> pd.DataFrame:
    return pd.read_csv(DATA, dtype={"model": "string"}, keep_default_na=True).fillna({"model": ""})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--publish-assets", action="store_true",
                    help="also copy the two PNGs to assets/ (the README reads them there)")
    args = ap.parse_args(argv)

    setup_style()
    df = load()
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
