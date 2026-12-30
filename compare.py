"""Robot signals (first look, before the arm moves) against words-only signals. compare.py; reads runs/signals.json and runs/words.json"""
import json
import numpy as np
from said import KNOWN, SAID
R, W = json.load(open("runs/signals.json")), json.load(open("runs/words.json")); S = [s for s in SAID if SAID[s][0] != "exact"]; y = np.array([SAID[s][0] == "vague" for s in S])
sig = {f"robot {k}": np.array([np.mean([l["0"][k] for l in R[s]["looks"]]) for s in S]) for k in ("nearest", "gap", "votes", "spread")}
sig |= {f"words {k}": np.array([R[s][k] for s in S]) for k in ("words_far", "words_gap")} | {f"words {k}": np.array([W[s][k] for s in S]) for k in ("minilm_far", "minilm_gap", "bge_far", "bge_gap", "llm_count", "llm_entropy") if k in W[S[0]]}
auc = lambda x, y: float(((x[y][:, None] > x[~y][None]) + .5 * (x[y][:, None] == x[~y][None])).mean()); rng = np.random.default_rng(0); V, C = np.flatnonzero(y), np.flatnonzero(~y)
draws = [np.r_[rng.choice(V, len(V)), rng.choice(C, len(C))] for _ in range(4000)]
if __name__ == "__main__":
    base = sig["robot nearest"]
    for k, x in sig.items():
        b = [auc(x[d], y[d]) for d in draws]; q = [auc(base[d], y[d]) - auc(x[d], y[d]) for d in draws]; print(f"{k:20s} {auc(x, y):.2f}  [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}]   robot nearest minus this: {auc(base,y)-auc(x,y):+.2f} [{np.percentile(q,2.5):+.2f}, {np.percentile(q,97.5):+.2f}]")
    for n in (1, 2, 3):   # does the shortlist hold the meant task?
        rob = {k: np.mean([np.mean([m in l["0"]["top"][:n] for m in SAID[s][1]]) for s in S if SAID[s][0] == k for l in R[s]["looks"]]) for k in ("reworded", "vague")}
        llm = {k: np.mean([np.mean([m in W[s]["llm_top"][:n] for m in SAID[s][1]]) for s in S if SAID[s][0] == k]) for k in rob}
        best = np.mean([min(1, n / len(SAID[s][1])) for s in S if SAID[s][0] == "vague"]); print(f"meant task in first {n}: robot {rob['vague']:.2f}, chat model {llm['vague']:.2f}, most possible {best:.2f} (vague); robot {rob['reworded']:.2f}, chat model {llm['reworded']:.2f} (reworded)")
