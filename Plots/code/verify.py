"""Check that the charts in Plots/figures are exactly what the data and the code give.

    python Plots/code/verify.py

Three checks, in this order:
  1. data      Plots/data/*.csv and source.json are what benchmarks/compare/results/summary.json gives
               (the same test as `extract_data.py --check`).
  2. source    benchmarks/compare/results/summary.json has the sha256 written in Plots/data/source.json.
  3. figures   the two charts are drawn again, into a temporary folder, from the CSV alone, and compared with the
               files in Plots/figures byte by byte (sha256, listed in Plots/figures/SHA256SUMS).

The bytes of a PNG hold on the library versions of Plots/requirements.txt and on the platform they were made on
(Linux x86-64). If the sha256 differs, for instance on another operating system, this script also counts the pixels
that differ, so a rendering difference of one anti-aliased edge can be told from a different chart.

    python Plots/code/verify.py --update    # rewrite SHA256SUMS after a change to the data or to the drawing code
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PLOTS = Path(__file__).resolve().parents[1]
REPO = PLOTS.parent
FIGURES = PLOTS / "figures"
SUMS = FIGURES / "SHA256SUMS"
NAMES = ["accuracy-chart.png", "silent-mistakes-chart.png"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sums() -> dict[str, str]:
    out = {}
    for line in SUMS.read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        out[name] = digest
    return out


def render_to(folder: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_figures as mf  # imported here: the data checks need no plotting library

    import pandas as pd

    mf.setup_style()
    df = pd.read_csv(mf.DATA, dtype={"model": "string"}, keep_default_na=True).fillna({"model": ""})
    mf.draw("accuracy", df, folder / NAMES[0])
    mf.draw("silent", df, folder / NAMES[1])


def pixel_difference(a: Path, b: Path) -> str:
    import matplotlib.image as mpimg
    import numpy as np

    x, y = mpimg.imread(a), mpimg.imread(b)
    if x.shape != y.shape:
        return f"different size: {x.shape} against {y.shape}"
    n = int(np.any(x != y, axis=-1).sum())
    return f"{n} of {x.shape[0] * x.shape[1]} pixels differ ({100 * n / (x.shape[0] * x.shape[1]):.4f}%)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true", help="rewrite Plots/figures/SHA256SUMS from the charts drawn now")
    args = ap.parse_args()
    ok = True

    r = subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("extract_data.py")), "--check"])
    ok &= r.returncode == 0

    src = json.loads((PLOTS / "data" / "source.json").read_text(encoding="utf-8"))
    have = sha256(REPO / src["summary"])
    if have == src["sha256"]:
        print(f"source OK: {src['summary']} has sha256 {have[:12]}…")
    else:
        print(f"SOURCE CHANGED: {src['summary']} is {have[:12]}…, the table was made from {src['sha256'][:12]}…")
        ok = False

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        render_to(tmp)
        if args.update:
            SUMS.write_text("".join(f"{sha256(tmp / n)}  {n}\n" for n in NAMES), encoding="utf-8")
            for n in NAMES:
                (FIGURES / n).write_bytes((tmp / n).read_bytes())
            print(f"wrote {SUMS.relative_to(REPO)} and the two charts")
            return 0 if ok else 1
        want = read_sums()
        for n in NAMES:
            new = sha256(tmp / n)
            disk = sha256(FIGURES / n)
            if new == want[n] == disk:
                print(f"figure OK: {n}  sha256 {new[:12]}…  (drawn again, identical to the file)")
            else:
                ok = False
                print(f"FIGURE DIFFERS: {n}")
                print(f"  listed {want[n][:12]}…  on disk {disk[:12]}…  drawn now {new[:12]}…")
                print(f"  drawn now against the file on disk: {pixel_difference(tmp / n, FIGURES / n)}")
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
