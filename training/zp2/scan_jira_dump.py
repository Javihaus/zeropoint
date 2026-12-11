"""Read The Public Jira Dataset (the MongoDB dump) and keep the issues that have components.

    unzip -p "2025-06-23 ThePublicJiraDataset.zip" | python scan_jira_dump.py CAP START END TAG

The dump is a mongodump archive: a stream of BSON documents, one per issue, collection after collection. The script
reads it from standard input without unpacking it (it is 5.8 GB compressed). From the START-th to the END-th issue it
counts, per collection, how many issues have components and a description, and it writes the first CAP issues with
components of each collection to sample_TAG.jsonl (one JSON object per line: repo, key, summary, the first 500
characters of the description, components, type, created). The counts go to stats_TAG.json.

The 2.0 training took the issues that have exactly one component from five collections (Jira, MongoDB, RedHat, Qt and
Apache), drawn at random from the output of this script. The draw was not saved with a seed, so `jira_keys_2.0.0.txt`
lists the exact 3,000 issues the released model saw. Needs `pip install pymongo` (it provides `bson`).

The Public Jira Dataset is published under CC BY 4.0 (https://zenodo.org/records/15719919).
"""
import collections
import json
import struct
import sys
import time

import bson

f = sys.stdin.buffer


def rd(n):
    b = f.read(n)
    while len(b) < n:
        x = f.read(n - len(b))
        if not x:
            return None
        b += x
    return b


rd(4)
cur = None
tot = collections.Counter()
wc = collections.Counter()
wd = collections.Counter()
kept = collections.Counter()
comps = collections.defaultdict(collections.Counter)
CAP, START, END, TAG = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
seen = 0
t0 = time.time()
n = 0


def dump():
    with open(f"stats_{TAG}.json", "w") as g:
        json.dump({"tot": tot, "with_components": wc, "with_description": wd, "kept": kept,
                   "n_components": {k: len(v) for k, v in comps.items()},
                   "top_components": {k: v.most_common(15) for k, v in comps.items()}}, g)


with open(f"sample_{TAG}.jsonl", "w", encoding="utf-8") as out:
    while True:
        h = rd(4)
        if h is None:
            break
        L = struct.unpack("<i", h)[0]
        if L == -1:
            continue
        body = rd(L - 4)
        if body is None:
            break
        if L > 1500 and seen < START:
            seen += 1
            continue
        d = bson.decode(h + body)
        if "db" in d and "collection" in d and ("EOF" in d or "CRC" in d or "metadata" in d):
            cur = d["collection"]
            continue
        fl = d.get("fields")
        if not fl:
            continue
        seen += 1
        if seen <= START:
            continue
        if seen > END:
            break
        tot[cur] += 1
        n += 1
        cs = [c.get("name") for c in (fl.get("components") or []) if isinstance(c, dict)]
        desc = fl.get("description") or ""
        if desc:
            wd[cur] += 1
        if cs:
            wc[cur] += 1
            for c in cs:
                comps[cur][c] += 1
            if kept[cur] < CAP:
                kept[cur] += 1
                out.write(json.dumps({"repo": cur, "key": d.get("key"), "summary": fl.get("summary"), "desc": desc[:500],
                                      "components": cs, "type": (fl.get("issuetype") or {}).get("name"),
                                      "created": fl.get("created")}, ensure_ascii=False) + "\n")
        if n % 100000 == 0:
            print(n, round(time.time() - t0), "s", flush=True)
            dump()
            out.flush()
    dump()
print("DONE", n, flush=True)
