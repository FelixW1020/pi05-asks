"""A vague start, the answer after 1.5 s: straight on (from the answer run) against going back to the start first.  late.py ANSWER.jsonl LATE.jsonl"""
import json, sys
from collections import defaultdict
import numpy as np
A = {r["id"].split("|", 1)[1]: r["success"] for r in map(json.loads, open(sys.argv[1])) if r["id"].endswith("|30")}; B = {r["id"].split("|", 1)[1]: r["success"] for r in map(json.loads, open(sys.argv[2])) if "error" not in r}
d = defaultdict(list); [d[k.split("|")[0]].append((A[k], B[k])) for k in B]; a, b = (np.array([np.mean([x[j] for x in v]) for v in d.values()]) for j in (0, 1)); rng = np.random.default_rng(0)
ci = lambda x: [round(100 * float(v)) for v in np.percentile([np.mean(rng.choice(x, len(x))) for _ in range(4000)], [2.5, 97.5])]
print(f"{len(B)} pairs of episodes, {len(d)} sentences: straight on {100*a.mean():.0f} % {ci(a)}, back to the start first {100*b.mean():.0f} % {ci(b)}, difference {100*(b-a).mean():+.0f} {ci(b-a)}")
json.dump(dict(straight=[float(a.mean()), *ci(a)], home=[float(b.mean()), *ci(b)]), open("results/late.json", "w"))
