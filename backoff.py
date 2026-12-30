"""Corrected mid-task: straight on, or first open the hand / rise / go back to the start?  backoff.py RESULTS.jsonl...   Intervals over task pairs."""
import json, sys
from collections import defaultdict
import numpy as np
WAY = ("straight", "open", "lift", "home"); rng = np.random.default_rng(0); D = defaultdict(lambda: defaultdict(lambda: defaultdict(list))); old = defaultdict(list); out = {}; seen = set()
for r in (json.loads(l) for f in sys.argv[1:] for l in open(f)):
    if "error" in r or r["id"] in seen: continue
    seen.add(r["id"]); a, b, s, way, i = r["id"].split("|"); D[int(s)][(a, b)][way].append(r["success"]); old[int(s), way].append(a in r["first"])
def mean(x): m = [np.mean(rng.choice(x, len(x))) for _ in range(4000)]; return 100 * np.mean(x), *np.percentile(m, [2.5, 97.5]) * 100
print(len(seen), "episodes")
for s in sorted(D):
    P = [p for p in D[s].values() if all(len(p[w]) == 2 for w in WAY)]; print(f"\ncorrected at step {s} ({s/20:.2f} s), {len(P)} complete task pairs")
    if len(P) < 5: continue
    M = {w: np.array([np.mean(p[w]) for p in P]) for w in WAY}; out[s] = {w: mean(M[w]) for w in WAY}
    for w in WAY: print(f"  {w:9s} {out[s][w][0]:.0f} %  [{out[s][w][1]:.0f}, {out[s][w][2]:.0f}]   old task finished anyway {100*np.mean(old[s, w]):.0f} %")
    for x, y in (("home", "straight"), ("open", "straight"), ("lift", "open"), ("home", "lift")): d = mean(M[x] - M[y]); print(f"  {x} minus {y}: {d[0]:+.0f} ({d[1]:+.0f} to {d[2]:+.0f})")
if len(out) == 2: json.dump(out, open("results/backoff.json", "w"), indent=1)
