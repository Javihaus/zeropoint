"""ZeroPoint 2.0: keep training the released 1.1 model on real component queues from Jira (CC BY 4.0) mixed with a share of the original data, and measure it on the three tests of the README comparison."""
import os, json, gzip, random, collections, time
from pathlib import Path
import numpy as np
import fit_gpu as F

TESTS = ["bench2000", "tickets_made", "tickets_far"]

def sample(items, n=300, seed=13):
    if len(items) <= n: return list(range(len(items)))
    r = random.Random(seed)
    pos = [i for i, it in enumerate(items) if it["gold"] is not None]
    neg = [i for i, it in enumerate(items) if it["gold"] is None]
    k = min(n // 2, len(neg))
    return sorted(r.sample(pos, n - k) + r.sample(neg, k))

def make_training(data_dir, base, n_total, jira_share, seed):
    """Returns (texts, labels, candidate options per text, how many come from each source). Never touches the test tickets."""
    rnd = random.Random(seed)
    def ok(t):
        try: base._check(t, ["x"]); return True
        except Exception: return False
    items = collections.defaultdict(list)
    with gzip.open(os.path.join(data_dir, "jira_componentes_muestra.jsonl.gz"), "rt", encoding="utf-8") as source:
        for l in source:
            d = json.loads(l)
            if d["repo"] in ("Jira", "MongoDB", "RedHat", "Qt", "Apache"):
                t = (d["summary"] or "") + ". " + (d["desc"] or "").replace("\n", " ")[:250]
                items[(d["repo"], d["key"].split("-")[0])].append((t, d["component"]))
    pool_rows = []; pools = {}
    for g, v in items.items():
        c = collections.Counter(x for _, x in v); good = [x for x in c if c[x] >= 30]
        if len(good) < 6: continue
        pools[g] = good
        pool_rows += [(g, t, x) for t, x in v if x in good]
    rnd.shuffle(pool_rows)
    n_j = int(n_total * jira_share); seen = set(); tr = []; cand = {}
    for g, t, c in pool_rows:
        if t in seen or not ok(t): continue
        seen.add(t); tr.append((t, c)); cand[t] = [x for x in pools[g] if x != c]
        if len(tr) >= n_j: break
    orig = collections.defaultdict(list)
    with open(os.path.join(data_dir, "train.jsonl"), encoding="utf-8") as source:
        for l in source:
            r = json.loads(l); orig[r["source"]].append(r)
    labs = {k: sorted({r["label"] for r in v}) for k, v in orig.items()}
    per = (n_total - len(tr)) // len(orig); n_o = 0
    for k, v in orig.items():
        rnd.shuffle(v); got = 0
        for r in v:
            if got >= per: break
            if r["text"] in seen or not ok(r["text"]): continue
            seen.add(r["text"]); tr.append((r["text"], r["label"])); cand[r["text"]] = [x for x in labs[k] if x != r["label"]]
            got += 1; n_o += 1
    rnd.shuffle(tr)
    return [t for t, _ in tr], [c for _, c in tr], cand, {"jira": len(tr) - n_o, "original": n_o}

def install_lists(cand):
    def _lists(texts, labels, label_set, rng, repeat=1, none_share=0.3):
        out = []
        for _ in range(repeat):
            for t, y in zip(texts, labels):
                others = list(cand[t]); pre = y.split(":")[0]
                sib = [o for o in others if o.split(":")[0] == pre]; rest = [o for o in others if o not in sib]
                k = int(rng.integers(min(4, len(others) + 1), min(20, len(others) + 1) + 1))
                gold = y if rng.random() >= none_share else None
                nw = k - (1 if gold is not None else 0)
                rng.shuffle(sib); rng.shuffle(rest)
                opts = (sib[:max(nw // 2, 0)] + rest)[:nw]; opts = (opts + [o for o in sib if o not in opts])[:nw]
                if gold is not None: opts = opts + [gold]
                if len(opts) < 2: continue
                out.append((t, [opts[i] for i in F.canonical_order(opts)], gold))
        return out
    F._lists = _lists

def evaluate(zp, tests_dir, limit=None, shuffled=False):
    res = {}
    for t in TESTS:
        items = json.loads((Path(tests_dir) / f"{t}.json").read_text(encoding="utf-8")); rows = []
        for i in sample(items)[:limit]:
            o = list(items[i]["options"])
            if shuffled: random.Random(1000 + i).shuffle(o)
            s = time.perf_counter(); d = zp.decide(items[i]["text"], o)
            rows.append({"i": i, "p": dict(d.probabilities), "p_none": d.p_none, "choice": d.choice, "ms": (time.perf_counter() - s) * 1000})
        res[t] = rows
    return res

def metrics(res, tests_dir):
    dec = []; ch = []; sw = []; cf = []; ms = []; per = {}
    for t in TESTS:
        items = json.loads((Path(tests_dir) / f"{t}.json").read_text(encoding="utf-8")); pd = []
        for r in res[t]:
            g = items[r["i"]]["gold"]; ok_ = r["choice"] == g; dec.append(ok_); pd.append(ok_); ms.append(r["ms"])
            if g is not None: ch.append(max(r["p"], key=r["p"].get) == g)
            else: sw.append(r["choice"] is not None and r["p"][r["choice"]] >= 0.9)
            if ok_: cf.append((r["p"][r["choice"]] if r["choice"] is not None else r["p_none"]) >= 0.9)
        per[t] = float(np.mean(pd))
    return {"decision": float(np.mean(dec)), "picks_right_if_option": float(np.mean(ch)), "silent_mistakes": float(np.mean(sw)),
            "confident_when_right": float(np.mean(cf)), "median_ms": float(np.median(ms)), "decision_per_test": per, "cases": len(dec)}

def run_config(name, base, data_dir, tests_dir, out_dir, n_total, steps, jira_share, seed, frozen=0, limit=None):
    path = os.path.join(out_dir, name + ".json")
    if os.path.exists(path):
        return json.loads(Path(path).read_text())
    texts, labels, cand, mix = make_training(data_dir, base, n_total, jira_share, seed)
    install_lists(cand)
    t0 = time.time()
    model, rep = F.fit(base, texts, labels, steps=steps, frozen_layers=frozen, seed=seed, threads=2)
    secs = time.time() - t0
    model.save(os.path.join(out_dir, name + "_model"))
    m = metrics(evaluate(model, tests_dir, limit), tests_dir)
    m.update({"name": name, "n_total": n_total, "steps": steps, "jira_share": jira_share, "seed": seed, "mix": mix, "training_seconds": round(secs)})
    with open(path, "w") as output:
        json.dump(m, output, ensure_ascii=False, indent=1)
    return m
