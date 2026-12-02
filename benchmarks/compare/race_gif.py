"""A real-time race: the time each system takes to decide one case, drawn as a stopwatch and five bars.

    python race_gif.py                   # reads results/summary.json, writes ../../assets/zeropoint-race.gif

Drawn in the ZeroPoint identity (DESIGN.md): white background, ZeroPoint in the signal, the other systems in
stone, Jost for names and IBM Plex Mono for the numbers. The times are the medians on the 900 cases in
results/summary.json, written by report.py; nothing is typed in by hand. The clock runs at the speed of the
bars: one second of the GIF is one second of the measurement.
"""

import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "assets", "brand"))
import zp_style as zp

FONTS = os.path.join(HERE, "..", "..", "assets", "brand", "fonts")
font = lambda name, size: ImageFont.truetype(os.path.join(FONTS, name), size)

SYSTEMS = [  # key in summary.json, name shown, tag shown
    ("zeropoint", "ZeroPoint 2.0", "2-core CPU"),
    ("llm_jev-1_14_0", "Jev 1.14.0", "API"),
    ("llm_claude-sonnet-5-5", "Claude Sonnet 5.5", "API"),
    ("llm_gpt-6-luna", "GPT-6 Luna", "API"),
    ("nli", "Zero-shot NLI", "2-core CPU"),
]

W, H = 1100, 505
X0, TRACK_W = 300, 560
TOP, ROW = 150, 58
STEP = 0.04  # seconds per frame


def main(summary_path=os.path.join(HERE, "results", "summary.json"),
         out_path=os.path.join(HERE, "..", "..", "assets", "zeropoint-race.gif")):
    with open(summary_path, encoding="utf-8") as f:
        C = json.load(f)["llm_comparison"]["systems"]
    med = {k: C[k]["ms_median"] / 1000 for k, _, _ in SYSTEMS}
    t_max = max(med.values())
    pxs = TRACK_W / (t_max * 1.02)

    f_title = font("Jost-Medium.ttf", 26)
    f_name = font("Jost-SemiBold.ttf", 25)
    f_tag = font("Jost-Regular.ttf", 17)
    f_num = font("IBMPlexMono-Medium.ttf", 24)
    f_clock = font("IBMPlexMono-Medium.ttf", 64)
    f_small = font("Jost-Regular.ttf", 17)

    def fmt(t):
        return f"{t * 1000:.0f} ms" if t < 1 else f"{t:.1f} s"

    def frame(t):
        im = Image.new("RGB", (W, H), zp.PAPER)
        d = ImageDraw.Draw(im)
        d.text((40, 34), "Time to decide one case", font=f_title, fill=zp.GRAPHITE)
        clock = f"{min(t, t_max):.2f} s"
        d.text((W - 40 - d.textlength(clock, font=f_clock), 18), clock, font=f_clock, fill=zp.INK)
        for i, (k, name, tag) in enumerate(SYSTEMS):
            y = TOP + i * ROW
            ours = k == "zeropoint"
            d.text((40, y + 2), name, font=f_name, fill=zp.SIGNAL_DEEP if ours else zp.INK)
            d.text((40, y + 31), tag, font=f_tag, fill=zp.GRAPHITE)
            d.rectangle([X0, y + 8, X0 + TRACK_W, y + 38], fill=zp.IVORY)
            done = t >= med[k]
            w = pxs * (med[k] if done else t)
            if w > 0:
                d.rectangle([X0, y + 8, X0 + max(w, 3), y + 38], fill=zp.SIGNAL if ours else zp.STONE)
            if done:
                d.text((X0 + max(w, 3) + 14, y + 6), fmt(med[k]), font=f_num, fill=zp.SIGNAL_DEEP if ours else zp.INK)
        d.text((40, H - 38), "Median per decision on 900 cases. Local systems on a 2-core CPU; Jev, Claude and GPT "
               "through their APIs, network included.", font=f_small, fill=zp.GRAPHITE)
        return im

    ts = [i * STEP for i in range(int((t_max + 0.15) / STEP) + 1)]
    imgs = [frame(t) for t in ts]
    durs = [int(STEP * 1000)] * len(imgs)
    imgs.append(frame(t_max + 1))
    durs.append(4500)
    pal = [im.quantize(colors=24, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    pal[0].save(out_path, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True, disposal=1)
    imgs[-1].save("/tmp/race_last.png")
    imgs[len(imgs) // 3].save("/tmp/race_mid.png")


if __name__ == "__main__":
    main()
