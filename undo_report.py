"""Third round, how far back is far enough?  undo_report.py pilot RESULTS.jsonl PLANS_DIR BACKOFF.jsonl | undo_report.py confirm RESULTS.jsonl   Intervals over task pairs."""
import json, sys
from collections import defaultdict
import numpy as np
rng = np.random.default_rng(0); R = {}
for l in open(sys.argv[2]):
    r = json.loads(l)
    if "error" not in r: R[tuple(r["id"].split("|"))] = r
def ci(x): x = np.asarray(x, float); m = [np.mean(rng.choice(x, len(x))) for _ in range(4000)]; return f"{np.mean(x):+.1f} [{np.percentile(m, 2.5):+.1f}, {np.percentile(m, 97.5):+.1f}]"
def auroc(a, b): a, b = np.asarray(a)[:, None], np.asarray(b)[None]; return float(((a > b) + .5 * (a == b)).mean())
def after(r, s): return r["steps"] - int(s)   # steps from the new order to the end


def pilot():
    from said import KNOWN
    from sim import words_count
    from undo import PAIRS
    say = [(a.replace("_", " "), b.replace("_", " ")) for a, b in PAIRS]; F = (0, 25, 50, 75, 100); old = {}
    for l in open(sys.argv[4]): r = json.loads(l); old[tuple(r["id"].split("|"))] = r
    D = defaultdict(dict)
    for (a, b, s, w, i), r in R.items():
        f = int(w[4:]); m = np.load(f"{sys.argv[3]}/{say.index((a, b)):02d}_{s}_{f}.npz")["menu"]; A, B = KNOWN.index(a), KNOWN.index(b)
        D[a, b, s][f] = dict(ok=r["success"], t=after(r, s), back=r["undo"]["steps"], words=words_count(m[[A, B]]), words8=words_count(m[[A, B]][:, :8]), others=min(words_count(m[[B, k]]) for k in range(10) if k != B), held=r["undo"]["hand"] < .035)
    for s in ("25", "60"):
        P = {k: v for k, v in D.items() if k[2] == s and len(v) == 5}; print(f"\nnew order at step {s}, {len(P)} pairs")
        for w in ("straight", "home"): q = [old[k[0], k[1], s, w, "10"] for k in P if (k[0], k[1], s, w, "10") in old]; print(f"  {w:9s} (second round, same starts) success {100*np.mean([x['success'] for x in q]):.0f} %")
        for f in F: v = [p[f] for p in P.values()]; print(f"  undo {f:3d} %  success {100*np.mean([x['ok'] for x in v]):.0f} %  steps back {np.mean([x['back'] for x in v]):.0f}  words count {np.median([x['words'] for x in v]):.2f}  done after {np.median([x['t'] for x in v if x['ok']] or [np.nan]):.0f}")
    for g in ("words", "words8", "others"):
        for s in (("25", "60"), ("25",), ("60",)):
            v = [x for k, p in D.items() if k[2] in s for x in p.values()]; print(f"{g:7s} predicts success, step {'+'.join(s):6s} AUROC {auroc([x[g] for x in v if x['ok']], [x[g] for x in v if not x['ok']]):.2f}  ({len(v)} episodes)")
    print("\nthe rule on the pilot: first point where the words count at least TH, else all the way")
    for g in ("words8", "others"):
        for th in (0, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 99):
            c = {s: [next((p[f] for f in F if p[f][g] >= th), p[100]) for k, p in D.items() if k[2] == s and len(p) == 5] for s in ("25", "60")}
            print(f"  {g:7s} {th:5} " + "   ".join(f"step {s}: {100*np.mean([x['ok'] for x in v]):.0f} %, {np.mean([x['back'] for x in v]):.0f} back" for s, v in c.items() if v))


def confirm():
    for s in sorted({k[2] for k in R}, key=int):
        P = defaultdict(lambda: defaultdict(list)); W = [w for w in ("straight", "home", "homepose", "undo") if any(k[3] == w and k[2] == s for k in R)]; n = 1 if s == "100" else 2
        for (a, b, st, w, i), r in R.items():
            if st == s: P[a, b][w].append(r)
        P = {k: v for k, v in P.items() if all(len(v[w]) == n for w in W)}; M = {w: np.array([100 * np.mean([r["success"] for r in p[w]]) for p in P.values()]) for w in W}; print(f"\nnew order at step {s}, {len(P)} complete pairs")
        for w in W: back = [r["undo"]["steps"] if "undo" in r else 45 if w.startswith("home") else 0 for p in P.values() for r in p[w]]; print(f"  {w:9s} success {ci(M[w])}  steps back {np.mean(back):.0f}  done after (median) {np.median([after(r, s) for p in P.values() for r in p[w] if r['success']]):.0f}")
        for x, y in (("undo", "straight"), ("undo", "homepose"), ("undo", "home"), ("homepose", "home")):
            if x in W and y in W: print(f"  {x} minus {y}: {ci(M[x] - M[y])}")
        for y in ("homepose", "home"):   # time, where both got there from the same start
            if y not in W: continue
            d = [np.mean(q) for p in P.values() if (q := [after(u, s) - after(h, s) for u in p["undo"] for h in p[y] if u["success"] and h["success"] and u["id"].split("|")[4] == h["id"].split("|")[4]])]
            print(f"  undo against {y}, steps to done where both succeed: {ci(d)} over {len(d)} pairs")


dict(pilot=pilot, confirm=confirm)[sys.argv[1]]()
