"""How late may the answer come?  answers.py RESULTS.jsonl...   Success on the meant task, by the step at which the exact instruction arrives."""
import json, sys
from collections import defaultdict
import numpy as np
from said import VAGUE
R = {r["id"]: r for f in sys.argv[1:] for r in map(json.loads, open(f)) if "error" not in r}; D = defaultdict(lambda: defaultdict(list)); F = defaultdict(lambda: defaultdict(list)); rng = np.random.default_rng(0)
for r in R.values(): _, s, i, g, step = r["id"].split("|"); D[int(step)][s].append(r["success"]); F[(s, g)][int(step)].append(r["success"])
out = {}; print(len(R), "episodes")
for step in sorted(D):
    m = [np.mean(v) for v in D[step].values()]; b = [np.mean(rng.choice(m, len(m))) for _ in range(4000)]; out[step] = [float(np.mean(m)), *map(float, np.percentile(b, [2.5, 97.5]))]; print(f"answer at step {step:2d} ({step/20:.2f} s): {100*np.mean(m):.0f} %  [{100*np.percentile(b,2.5):.0f}, {100*np.percentile(b,97.5):.0f}]  over {len(m)} of {len(VAGUE)} sentences, {sum(map(len, D[step].values()))} episodes")
P = [json.loads(l) for l in open("runs/probe.out.jsonl")]; never = defaultdict(list)
for r in P:
    _, s, _ = r["id"].split("|")
    if s in VAGUE: never[s].append(np.mean([(bool(r["first"]) and min(r["first"], key=r["first"].get) == g) for g in VAGUE[s]]))
out["never"] = float(np.mean([np.mean(v) for v in never.values()])); json.dump(out, open("results/answers.json", "w"), indent=1)
print(f"no question asked: {100*np.mean([np.mean(v) for v in never.values()]):.0f} % (first task finished is the meant one, every meaning equally likely)")
