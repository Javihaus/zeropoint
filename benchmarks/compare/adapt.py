"""Measure `fit` on the two support-ticket tests: the model before and after learning 300 labelled tickets.

    python adapt.py            # writes results/adaptation.json; needs  pip install "zeropoint[fit]" datasets

The 300 tickets come from the pool that data.tickets() keeps apart from the test tickets. `fit` runs with its
defaults (200 steps, the first 8 encoder layers frozen, seed 0, 2 threads). Both models are then scored on the
600 cases of tickets_made and of tickets_far:
  right queue   on the cases with a right queue, the highest-scored option is the right queue
  confident     on the cases with no right option, an option is picked with probability 0.9 or more
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import data as bdata  # noqa: E402

from zeropoint import ZeroPoint  # noqa: E402

N = 300
THREADS = 2


def score(zp, items):
    right = []
    confident = []
    for it in items:
        d = zp.decide(it["text"], it["options"])
        if it["gold"] is not None:
            right.append(max(d.probabilities, key=d.probabilities.get) == it["gold"])
        else:
            confident.append(d.choice is not None and d.probabilities[d.choice] >= 0.9)
    return {"right_queue": sum(right) / len(right), "confident_when_none": sum(confident) / len(confident),
            "cases_with_right_queue": len(right), "cases_without": len(confident)}


def main():
    pool, _ = bdata.tickets()
    texts, labels = [t for t, _ in pool[:N]], [q for _, q in pool[:N]]
    tests = {}
    for name in ("tickets_made", "tickets_far"):
        with open(os.path.join(HERE, "tests", f"{name}.json"), encoding="utf-8") as source:
            tests[name] = json.load(source)
    held = {it["text"] for items in tests.values() for it in items}
    assert not held & set(texts), "a training ticket is also a test ticket"
    zp = ZeroPoint(threads=THREADS)
    out = {"examples": N, "labels": sorted(set(labels)), "zeropoint": zp.__class__.__module__}
    out["before"] = {t: score(zp, items) for t, items in tests.items()}
    t0 = time.time()
    mine, report = zp.fit(texts, labels, threads=THREADS)
    out["fit_minutes"] = (time.time() - t0) / 60
    out["fit_report"] = {k: report[k] for k in ("before", "after") if k in report}
    out["after"] = {t: score(mine, items) for t, items in tests.items()}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "adaptation.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
