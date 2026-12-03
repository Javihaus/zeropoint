"""The two charts of the README and BENCHMARK.md: right decision against latency, and silent mistakes against latency.

Replaced by Plots/ (seaborn, reproducible to the last byte): see Plots/README.md. Running this script overwrites the
two charts in assets/ with the previous design; use `python Plots/code/make_figures.py --publish-assets` instead.

    python charts.py                     # reads results/summary.json, writes ../../assets/accuracy-chart.png
                                         # and ../../assets/silent-mistakes-chart.png

Drawn in the ZeroPoint identity (DESIGN.md, assets/brand/zp_style.py): 2400 x 1500 px, Jost and IBM Plex Mono; white
background, ZeroPoint in the signal, the other systems in stone and graphite, each named at its own point. A system
that ran on a GPU sits in a pale grey box. Every value comes from results/summary.json, written by report.py;
nothing is typed in by hand.

  x       median time per decision (log scale). The hosted systems are called from Google Colab, network included.
          Strands Decider is shown twice: on a GPU, in a box, and on a 2-core CPU (cpu_latency.py).
  y       right decision, none included, or silent mistakes: an option picked with probability 0.9 or more on the
          cases with no right option. Semantic Router gives similarities, not probabilities: not in the second chart.
"""

import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "assets", "brand"))
import zp_style as zp

zp.use()

DPI = 120
px = lambda v: v * 72 / DPI  # size in pixels -> points
W, H = 2400, 1500
AX = (250, 345, 2020, 860)  # left, bottom, width, height of the plot, in pixels
XLIM = (10, 20000)
DOT = px(30) ** 2
BOX = 34  # half the side of the grey box around a GPU point, in pixels

pct = lambda v: f"{100 * v:.1f}%"
secs = lambda ms: f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:,.0f} ms"


def draw(kind, S, out_path):
    C = S["llm_comparison"]["systems"]
    cpu = S["cpu_latency"]["strands_none"]["median"]
    silent = kind == "silent"
    ylim = (-6.8, 32.5) if silent else (10, 72)
    yticks = [0, 10, 20, 30] if silent else [10, 20, 30, 40, 50, 60, 70]
    val = (lambda r: 100 * r["silent"]) if silent else (lambda r: 100 * r["right"])

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes([AX[0] / W, AX[1] / H, AX[2] / W, AX[3] / H])
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=zp.SAND, lw=px(2), zorder=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(zp.STONE_DARK)
        ax.spines[s].set_linewidth(px(4))
    ax.set_xticks([10, 30, 100, 300, 1000, 3000, 10000])
    ax.set_xticklabels(["10 ms", "30 ms", "100 ms", "300 ms", "1 s", "3 s", "10 s"])
    ax.minorticks_off()
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t}%" for t in yticks])
    ax.tick_params(colors=zp.GRAPHITE, labelsize=px(38), length=0, pad=px(20))
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_family(zp.MONO)
    ax.set_xlabel("Median time per decision", fontsize=px(44), color=zp.GRAPHITE, weight="medium", labelpad=px(26))
    ax.set_ylabel("Silent mistakes" if silent else "Right decision", fontsize=px(44), color=zp.GRAPHITE,
                  weight="medium", labelpad=px(28))

    if silent:
        title = "Few confident mistakes, in 42 ms on a CPU"
        sub = ("How often a system picks an option with at least 90% confidence when none is right, "
               "and how long it takes  ·  900 new cases")
        note = ("Grey box: run on an NVIDIA L4 GPU. API systems: called from Google Colab, network included; the rest "
                "on a 2-core CPU.\nEach label: right decision, none included, and median time. Semantic Router gives "
                "no probabilities: not shown.")
    else:
        title = "As often right as the best systems, in 42 ms on a CPU"
        sub = "How often the answer is right, none included, and how long it takes  ·  900 new cases"
        note = ("Grey box: run on an NVIDIA L4 GPU. API systems: called from Google Colab, network included; the rest "
                "on a 2-core CPU.\nHalf of the cases have no right option: a random guess, with none as one more "
                "option, is right in about 13%.")
    fig.text(AX[0] / W, 1 - 52 / H, title, fontsize=px(66), color=zp.INK, weight="semibold", va="top")
    fig.text(AX[0] / W, 1 - 142 / H, sub, fontsize=px(36), color=zp.GRAPHITE, va="top")
    fig.text(AX[0] / W, 26 / H, note, fontsize=px(28), color=zp.GRAPHITE, va="bottom", linespacing=1.45)

    ppd = AX[2] / math.log10(XLIM[1] / XLIM[0])  # pixels per decade
    ppu = AX[3] / (ylim[1] - ylim[0])

    def dot(x, y, kind_="other", gpu=False):
        face, edge = (zp.SIGNAL, zp.INK) if kind_ == "zp" else (zp.STONE, zp.GRAPHITE)
        if gpu:  # a pale grey, transparent box: this one ran on a GPU
            hw = BOX / ppd
            ax.add_patch(Rectangle((x / 10 ** hw, y - BOX / ppu), x * 10 ** hw - x / 10 ** hw, 2 * BOX / ppu,
                                   facecolor=zp.SAND, alpha=0.55, edgecolor="none", zorder=1))
        ax.scatter([x], [y], s=DOT, facecolor=face, edgecolor=edge, lw=px(3), zorder=4)

    def label(x, y, name, subtext, side, color=zp.GRAPHITE, r=19, dx=0):
        """Name in Jost and numbers in Plex Mono, put directly at the mark; offsets are in pixels."""
        n, m = px(40), px(33)
        kw = dict(textcoords="offset pixels", zorder=5, annotation_clip=False)
        if side == "above":
            ha, xo, yn, ys, vn, vs = "center", dx, r + 50, r + 8, "bottom", "bottom"
        elif side == "below":
            ha, xo, yn, ys, vn, vs = "center", dx, -(r + 8), -(r + 52), "top", "top"
        elif side == "right":
            ha, xo, yn, ys, vn, vs = "left", r + 14 + dx, 3, -3, "bottom", "top"
        else:  # "left"
            ha, xo, yn, ys, vn, vs = "right", -(r + 14) + dx, 3, -3, "bottom", "top"
        ax.annotate(name, (x, y), (xo, yn), fontsize=n, color=color, weight="semibold", ha=ha, va=vn, **kw)
        ax.annotate(subtext, (x, y), (xo, ys), fontsize=m, color=color, family=zp.MONO, ha=ha, va=vs, **kw)

    z = C["zeropoint"]
    st = C["strands_none"]
    cf = C["clef_flash_none"]
    la = C["laya_none"]
    jv = C["llm_jev-1_14_0"]
    nl = C["nli"]
    sr = C["semantic_router"]
    claude = [C[s] for s in C if s.startswith("llm_claude")]
    gpt = [C[s] for s in C if s.startswith("llm_gpt")]

    dot(z["ms_median"], val(z), "zp")
    dot(st["ms_median"], val(st), gpu=True)
    dot(cpu, val(st))
    dot(cf["ms_median"], val(cf), gpu=True)
    dot(la["ms_median"], val(la))
    dot(jv["ms_median"], val(jv))
    dot(nl["ms_median"], val(nl))
    if not silent:
        dot(sr["ms_median"], val(sr))
    for r in claude + gpt:
        dot(r["ms_median"], val(r))

    both = lambda r: f"{pct(r['right'])} · {secs(r['ms_median'])}"
    rng = lambda m: (f"{pct(min(r['right'] for r in m))}–{pct(max(r['right'] for r in m))} · "
                     f"{secs(min(r['ms_median'] for r in m))}–{secs(max(r['ms_median'] for r in m))}")
    gx = lambda m: (min(r["ms_median"] for r in m) * max(r["ms_median"] for r in m)) ** 0.5

    if silent:
        label(z["ms_median"], val(z), "ZeroPoint 2.0", both(z), "above", zp.SIGNAL_DEEP)
        label(st["ms_median"], val(st), "Strands Decider 2B", both(st), "below", r=BOX)
        label(cpu, val(st), "Strands Decider 2B", f"{pct(st['right'])} · {secs(cpu)} on a CPU", "below", dx=45)
        label(cf["ms_median"], val(cf), "Clef-flash 9B", both(cf), "right", r=BOX)
        label(la["ms_median"], val(la), "Laya", both(la), "right")
        label(jv["ms_median"], val(jv), "Jev 1.14.0 · API", both(jv), "above")
        label(nl["ms_median"], val(nl), "Zero-shot NLI", both(nl), "left")
        label(gx(claude), min(val(r) for r in claude), "Claude 5.5 · API", rng(claude), "below", r=19, dx=-70)
        label(max(r["ms_median"] for r in gpt) * 1.0, sum(val(r) for r in gpt) / 3, "GPT-6 and 6.1 · API", rng(gpt),
              "right", dx=12)
    else:
        label(z["ms_median"], val(z), "ZeroPoint 2.0", both(z), "below", zp.SIGNAL_DEEP)
        label(st["ms_median"], val(st), "Strands Decider 2B", both(st), "above", r=BOX)
        label(cpu, val(st), "Strands Decider 2B", f"{pct(st['right'])} · {secs(cpu)} on a CPU", "above", dx=45)
        label(cf["ms_median"], val(cf), "Clef-flash 9B", both(cf), "below", r=BOX)
        label(la["ms_median"], val(la), "Laya", both(la), "below")
        label(jv["ms_median"], val(jv), "Jev 1.14.0 · API", both(jv), "right", dx=22)
        label(nl["ms_median"], val(nl), "Zero-shot NLI", both(nl), "right")
        label(sr["ms_median"], val(sr), "Semantic Router", both(sr), "right")
        label(gx(claude), max(val(r) for r in claude), "Claude 5.5 · API", rng(claude), "above", dx=-70)
        label(gx(gpt), min(val(r) for r in gpt), "GPT-6 and 6.1 · API", rng(gpt), "below")

    fig.savefig(out_path, dpi=DPI, facecolor=zp.PAPER)
    plt.close(fig)


def main(summary_path=os.path.join(HERE, "results", "summary.json"),
         assets=os.path.join(HERE, "..", "..", "assets")):
    with open(summary_path, encoding="utf-8") as f:
        S = json.load(f)
    draw("accuracy", S, os.path.join(assets, "accuracy-chart.png"))
    draw("silent", S, os.path.join(assets, "silent-mistakes-chart.png"))


if __name__ == "__main__":
    main()
