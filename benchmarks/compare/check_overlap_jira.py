"""Check that no test text is in the Jira issues ZeroPoint 2.0 was trained on.

    python check_overlap_jira.py JIRA_SAMPLE.jsonl.gz

JIRA_SAMPLE is the component sample of The Public Jira Dataset described in training/zp2/README (one JSON object per
line with repo, key, summary, desc, component). The 3,000 issues of the training are listed in
training/zp2/jira_keys_2.0.0.txt. A test text counts as found when, after lower-casing and collapsing spaces, it is
the same as the text of an issue (its summary, or its summary and the first 250 characters of its description, the
text the training used), or when it shares a run of 8 words with one. Writes tests/overlap_jira.json.
"""
import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = os.path.join(HERE, "..", "..", "training", "zp2", "jira_keys_2.0.0.txt")
TESTS = ["bench2000", "snips", "atis", "mtop_es", "hwu64", "clinc_real_indomain", "tickets_made", "tickets_far"]


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def shingles(t, k=8):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def main(path):
    with open(KEYS, encoding="utf-8") as f:
        keys = {line.split()[1] for line in f if line.strip()}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    trained = [r for r in rows if r["key"] in keys]
    assert len(trained) == len(keys), f"{len(keys) - len(trained)} of the training issues are not in {path}"
    same, grams = set(), set()
    for r in trained:
        text = (r["summary"] or "") + ". " + (r["desc"] or "").replace("\n", " ")[:250]
        same |= {norm(text), norm(r["summary"] or "")}
        grams |= shingles(text)
    out = {"jira_issues_trained_on": len(trained)}
    for t in TESTS:
        with open(os.path.join(HERE, "tests", f"{t}.json"), encoding="utf-8") as f:
            items = json.load(f)
        out[t] = {"test_rows": len(items),
                  "same_text": sum(norm(i["text"]) in same for i in items),
                  "shares_8_words": sum(bool(shingles(i["text"]) & grams) for i in items)}
    with open(os.path.join(HERE, "tests", "overlap_jira.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
