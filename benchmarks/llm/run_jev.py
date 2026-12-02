"""Run Jev (TypeSafe AI) as a decision engine on the comparison tests, and save its decisions in the same format as
benchmarks/llm/run_llm.py, so benchmarks/compare/report.py scores it next to the hosted LLMs and the other systems.

    pip install <the TypeSafe SDK>      # the package that provides `typesafe_sdk`
    export TYPESAFE_API_KEY=...
    python benchmarks/llm/run_jev.py                    # model "jev-latest": the run is saved under the version it resolves to
    python benchmarks/llm/run_jev.py --model jev-1.14.0 --tests tickets_made

How Jev is asked (written once below, the same for every case):
  * The text goes in `state`, labelled as in run_llm.py ("Ticket:" or "Utterance:"). One question of type Choice,
    with the same question as the LLMs get, one criterion per option (the option itself as its description) and one
    more, "none of these", so that Jev can answer none: the same extra option the LLMs, Strands Decider and Clef-flash get.
  * No examples. One call per case, one case at a time.
  * Unlike the LLMs, Jev returns a probability for every option. They are saved as they are: "silent mistakes" use
    the probability Jev returns for its choice, not a confidence it states about itself.

What is measured per case: the decision, the probabilities, the time from sending the request to receiving the answer
(it includes the network, from wherever this runs) and the tokens the API reports.

By default Jev reads the three tests in LLM_TESTS (benchmarks/compare/run.py), on the same fixed 300-case sample of
each as the LLMs: 900 calls. Results are written as they come, so an interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE = os.path.join(HERE, "..", "compare")
sys.path.insert(0, COMPARE)
from run import LLM_TESTS, asks, load, sample  # noqa: E402  (same tests and sample as every other system)

NONE = "none of these"
NONE_CRITERION = "None of the options fits the text."
QUESTION_NAME = "decision"


def instructions(question: str) -> str:
    return f'{question} If no option fits, choose "{NONE}".'


class Jev:
    def __init__(self, model: str):
        import typesafe_sdk
        from typesafe_sdk import Choice, TypeSafeClient
        key = os.environ.get("TYPESAFE_API_KEY", "").strip()
        if not key:
            sys.exit("Set TYPESAFE_API_KEY.")
        self.sdk, self.Choice = typesafe_sdk, Choice
        self.client = TypeSafeClient(api_key=key, model=model)
        self.models_seen: set[str] = set()

    def __call__(self, text: str, options: list[str], test: str):
        key, question = asks(test)
        r = self.client.system_one(
            state=f"{key.capitalize()}:\n{text}",
            questions={QUESTION_NAME: self.Choice(
                instructions=instructions(question),
                criteria={**{o: o for o in options}, NONE: NONE_CRITERION})})
        self.models_seen.add(str(r.model))
        return r.answers[QUESTION_NAME], r.usage.input_tokens, r.usage.output_tokens, str(r.model)


def row(answer, options: list[str]) -> dict:
    """The answer in the format report.py reads. Jev gives a probability for every option and for none: they are kept."""
    choice = answer.choice
    probs = dict(getattr(answer, "probabilities", None) or {})
    if probs:
        p = {o: float(probs.get(o, 0.0)) for o in options}
        p_none = float(probs.get(NONE, max(0.0, 1.0 - sum(p.values()))))
    else:                                         # no probabilities in the answer: the confidence it gives for its choice
        try:
            conf = min(1.0, max(0.0, float(answer.confidence)))
        except (TypeError, ValueError, AttributeError):
            conf = 0.0
        p = {o: (conf if o == choice else 0.0) for o in options}
        p_none = conf if choice == NONE else 1.0 - conf
    if choice not in options:                     # "none of these"; anything else is counted as no option, and marked
        return {"p": p, "p_none": p_none, "choice": None, "invalid": choice != NONE}
    return {"p": p, "p_none": p_none, "choice": choice}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="jev-latest")
    ap.add_argument("--tests", nargs="*", default=LLM_TESTS)
    ap.add_argument("--all-cases", action="store_true", help="every case instead of the 300-case sample")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases of each test (a quick check)")
    args = ap.parse_args()

    decide = Jev(args.model)
    # One call to learn which version the model name resolves to: results are saved under that version.
    probe_items = load(args.tests[0])
    probe_case = probe_items[sample(probe_items)[0]]
    for _ in range(3):                  # three calls before the timed ones, so that one-off set-up is not counted
        resolved = decide(probe_case["text"], probe_case["options"], args.tests[0])[3]
    print(f"{args.model} -> {resolved}", flush=True)

    name = "llm_" + resolved.replace("/", "_").replace(".", "_")
    out = os.path.join(COMPARE, "out", name)
    os.makedirs(out, exist_ok=True)
    label = resolved.replace("jev-", "Jev ", 1) if resolved.startswith("jev-") else resolved
    with open(os.path.join(out, "system.json"), "w") as f:
        json.dump({"name": label, "probabilities": True, "reads_options_together": "yes", "paired": True}, f, indent=1)

    def write_environment():
        with open(os.path.join(out, "environment.json"), "w") as f:
            json.dump({"provider": "typesafe", "model": resolved, "model_requested": args.model,
                       "models_seen": sorted(decide.models_seen),
                       "sdk": getattr(decide.sdk, "__version__", None), "python": platform.python_version(),
                       "prompt": {"state": "<Ticket|Utterance>:\\n<text>", "instructions": instructions("<question>"),
                                  "criteria": "one per option (the option as its description) plus the none criterion",
                                  "none": NONE, "none_criterion": NONE_CRITERION},
                       "mode": {"question_type": "Choice", "probabilities": "returned by the API"}}, f, indent=1)
    write_environment()

    for test in args.tests:
        items = load(test)
        idx = list(range(len(items))) if args.all_cases else sample(items)
        if args.limit:
            idx = idx[:args.limit]
        path = os.path.join(out, f"{test}.jsonl")
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                done = {json.loads(line)["i"] for line in f if line.strip()}
        with open(path, "a") as f:
            for n, i in enumerate(idx):
                if i in done:
                    continue
                it = items[i]
                for attempt in range(5):
                    try:
                        t0 = time.perf_counter()
                        answer, tin, tout, _ = decide(it["text"], it["options"], test)
                        ms = (time.perf_counter() - t0) * 1000
                        break
                    except Exception as e:      # rate limits and transient errors: wait and retry
                        status = getattr(e, "status_code", None)
                        if status in (400, 401, 402, 403, 404):   # bad key, no credits, unknown model: retrying cannot help
                            sys.exit(f"jev {resolved}: {e}")
                        if attempt == 4:
                            raise
                        print(f"  retry after error: {e}", flush=True)
                        time.sleep(5 * 2 ** attempt)
                r = row(answer, list(it["options"]))
                r.update({"i": i, "ms": ms, "tokens_in": tin, "tokens_out": tout,
                          "stated": {"choice": answer.choice, "confidence": getattr(answer, "confidence", None)}})
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if n % 50 == 0:
                    print(f"{resolved} {test} {n}/{len(idx)}", flush=True)
        with open(path) as f:           # the .json that report.py reads: one row per case, the first
            rows = list({r["i"]: r for r in reversed([json.loads(line) for line in f if line.strip()])}.values())
            rows = [r for r in rows if r["i"] in set(idx)]
        with open(os.path.join(out, f"{test}.json"), "w", encoding="utf-8") as f:
            json.dump(sorted(rows, key=lambda x: x["i"]), f, ensure_ascii=False)
        print(f"{resolved} {test}: {len(rows)} cases", flush=True)
        write_environment()
    if len(decide.models_seen) > 1:
        print("WARNING: the model name resolved to more than one version during the run:", sorted(decide.models_seen))


if __name__ == "__main__":
    main()
