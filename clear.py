"""40 clear sentences: can anything tell beforehand that the robot will get one wrong?  clear.py CLEAR.jsonl PROBE_DIR WORDS.json   (WORDS.json from words.py clear)"""
import glob, json, sys
from collections import defaultdict
import numpy as np
from more import HARDER
from said import KNOWN
W = json.load(open(sys.argv[3])); S = [(s, g) for g, v in HARDER.items() for s in v]; num = {s: n for n, (s, _) in enumerate(S)}; want = dict(S); rows = []; rng = np.random.default_rng(0)
for r in map(json.loads, open(sys.argv[1])):
    if "error" in r: continue
    _, s, i = r["id"].split("|"); z = np.load(f"{sys.argv[2]}/{num[s]:02d}_{i}.npz"); own, menu = z["own_0"], z["menu_0"]; sd = menu.reshape(-1, menu.shape[-1]).std(0) + 1e-3; w = W[s]
    d = np.sqrt((((own.mean(0) - menu.mean(1)) / sd) ** 2).mean((1, 2))); e = np.sort(d); v = np.bincount((((own[:, None] - menu.mean(1)[None]) / sd) ** 2).mean((2, 3)).argmin(1), minlength=10) / len(own)
    rows.append(dict(s=s, fail=not r["success"], other=bool(set(r["first"]) - {want[s]}) and not r["success"], nearest=e[0], gap=-(e[1] - e[0]) / e[1], votes=1 - v.max(), opinions=1 - v[KNOWN.index(w["llm_top"][0])],
                     bge_far=w["bge_far"], minilm_far=w["minilm_far"], llm_entropy=w["llm_entropy"], picked=w["llm_top"][0] == want[s], asked=-w["bge_far"] < .905, bge=w["bge_top"] == want[s]))
y = np.array([r["fail"] for r in rows]); by = defaultdict(list); [by[r["s"]].append(n) for n, r in enumerate(rows)]; K = list(by)
auc = lambda x, y: float(((x[y][:, None] > x[~y][None]) + .5 * (x[y][:, None] == x[~y][None])).mean()); draw = [np.concatenate([by[K[j]] for j in rng.integers(len(K), size=len(K))]) for _ in range(2000)]
print(f"{len(rows)} episodes, {len(K)} sentences: robot right {100*np.mean(~y):.0f} %, did another trained task {100*np.mean([r['other'] for r in rows]):.0f} %"); print("worst:", sorted(((round(float(np.mean(~y[v])), 1), s) for s, v in by.items()))[:8])
col = lambda k: np.array([r[k] for r in rows], float); text = ("bge_far", "minilm_far", "llm_entropy"); best = max(text, key=lambda k: auc(col(k), y))
for k in ("nearest", "gap", "votes", "opinions") + text:
    b = [auc(col(k)[d], y[d]) for d in draw if 0 < y[d].sum() < len(d)]; q = [auc(col(k)[d], y[d]) - auc(col(best)[d], y[d]) for d in draw if 0 < y[d].sum() < len(d)]
    print(f"  {k:12s} AUROC {auc(col(k), y):.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}]   minus {best}: {np.mean(q):+.2f} [{np.percentile(q,2.5):+.2f}, {np.percentile(q,97.5):+.2f}]")
one = {s: by[s][0] for s in K}; print("chat model picks the right task for", sum(rows[n]["picked"] for n in one.values()), "| bge for", sum(rows[n]["bge"] for n in one.values()), "| demo would ask about", sum(rows[n]["asked"] for n in one.values()), "of", len(K))
