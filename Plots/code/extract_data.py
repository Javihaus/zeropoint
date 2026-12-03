"""Step 1 of 2. Turn the benchmark summary into the table the two charts are drawn from.

    python Plots/code/extract_data.py            # writes Plots/data/benchmark_points.csv and Plots/data/source.json
    python Plots/code/extract_data.py --check    # fails if the files on disk differ from what the summary gives

Input   benchmarks/compare/results/summary.json   (written by benchmarks/compare/report.py)
Output  Plots/data/benchmark_points.csv           one row per point of the charts, nothing typed in by hand
        Plots/data/source.json                    sha256 of the summary the table was made from

Only the standard library is used, so this step needs no installation. The output does not depend on the machine:
fixed row order, fixed rounding, "\n" line endings.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

PLOTS = Path(__file__).resolve().parents[1]
REPO = PLOTS.parent
SUMMARY = REPO / "benchmarks" / "compare" / "results" / "summary.json"
OUT_CSV = PLOTS / "data" / "benchmark_points.csv"
OUT_SRC = PLOTS / "data" / "source.json"

COLUMNS = ["system_id", "system", "family", "model", "hardware", "ms_median", "right_pct", "silent_pct", "cases"]

# (id in summary.json, system, family, model, hardware). Order is the order of the rows.
# Hardware as in the notes of the original charts: Strands Decider and Clef-flash ran on an NVIDIA L4 GPU, the API
# systems were called from Google Colab (network included), the rest ran on a 2-core CPU.
POINTS = [
    ("zeropoint", "ZeroPoint 2.0", "ZeroPoint", "", "CPU"),
    ("strands_none", "Strands Decider 2B", "Strands Decider", "", "GPU"),
    ("strands_none@cpu", "Strands Decider 2B", "Strands Decider", "", "CPU"),
    ("clef_flash_none", "Clef-flash 9B", "Clef-flash", "", "GPU"),
    ("laya_none", "Laya", "Laya", "", "CPU"),
    ("llm_jev-1_14_0", "Jev 1.14.0", "Jev", "", "API"),
    ("nli", "Zero-shot NLI", "Zero-shot NLI", "", "CPU"),
    ("semantic_router", "Semantic Router", "Semantic Router", "", "CPU"),
    ("llm_claude-haiku-5-5", "Claude Haiku 5.5", "Claude", "Haiku", "API"),
    ("llm_claude-sonnet-5-5", "Claude Sonnet 5.5", "Claude", "Sonnet", "API"),
    ("llm_claude-opus-5-5", "Claude Opus 5.5", "Claude", "Opus", "API"),
    ("llm_gpt-6-luna", "GPT-6 Luna", "GPT", "Luna", "API"),
    ("llm_gpt-6_1-sol", "GPT-6.1 Sol", "GPT", "Sol", "API"),
    ("llm_gpt-6_1-terra", "GPT-6.1 Terra", "GPT", "Terra", "API"),
]


def build_rows(summary: dict) -> list[dict]:
    systems = summary["llm_comparison"]["systems"]
    cpu_ms = summary["cpu_latency"]["strands_none"]["median"]
    rows = []
    for sid, name, family, model, hw in POINTS:
        if sid == "strands_none@cpu":
            # The same model on a CPU: same decisions as on the GPU, so the same accuracy; only the time changes
            # (benchmarks/compare/cpu_latency.py). The original charts draw it the same way.
            r = dict(systems["strands_none"], ms_median=cpu_ms)
        else:
            r = systems[sid]
        silent = r["silent"]
        rows.append(
            {
                "system_id": sid,
                "system": name,
                "family": family,
                "model": model,
                "hardware": hw,
                "ms_median": f"{r['ms_median']:.6f}",
                "right_pct": f"{100 * r['right']:.6f}",
                # Semantic Router gives similarities, not probabilities: no silent mistakes to count. Left empty.
                "silent_pct": "" if silent is None else f"{100 * silent:.6f}",
                "cases": r["cases"],
            }
        )
    return rows


def render_csv(rows: list[dict]) -> str:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def render_source(summary_bytes: bytes) -> str:
    src = {
        "summary": SUMMARY.relative_to(REPO).as_posix(),
        "sha256": hashlib.sha256(summary_bytes).hexdigest(),
    }
    return json.dumps(src, indent=2) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    args = ap.parse_args(argv)

    raw = SUMMARY.read_bytes()
    summary = json.loads(raw)
    want = {OUT_CSV: render_csv(build_rows(summary)), OUT_SRC: render_source(raw)}

    if args.check:
        bad = [p for p, text in want.items() if not p.exists() or p.read_bytes() != text.encode("utf-8")]
        for p in bad:
            print(f"DIFFERS  {p.relative_to(REPO)}")
        if not bad:
            print("data OK: the files on disk are exactly what summary.json gives")
        return 1 if bad else 0

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    for p, text in want.items():
        p.write_bytes(text.encode("utf-8"))
        print(f"wrote {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
