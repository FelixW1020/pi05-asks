"""Do pi0.5's planned actions show that an instruction is vague?  signals.py PROBE_DIR TABLE.npy TOKENIZER
Every number is per sentence (mean over its 10 starts); AUROC compares the 22 vague sentences with the 20 rewordings that have one meaning."""
import glob, json, sys
import numpy as np, sentencepiece
from said import KNOWN, SAID
probe, table, tok = sys.argv[1:4]; S = list(SAID); T = range(0, 41, 5)
sp = sentencepiece.SentencePieceProcessor(model_file=tok); tb = np.load(table, mmap_mode="r"); unit = lambda x: x / np.linalg.norm(x)
skip = set(sp.encode("the a on in of to and it")); bag = lambda s: unit(np.mean([unit(np.asarray(tb[i], np.float32)) for i in sp.encode(s) if i not in skip] or [np.ones(2048)], 0))


def auroc(a, b): a, b = np.asarray(a)[:, None], np.asarray(b)[None]; return float(((a > b) + 0.5 * (a == b)).mean())

def boot(a, b, n=4000): r = np.random.default_rng(0); a, b = np.asarray(a), np.asarray(b); return np.percentile([auroc(r.choice(a, len(a)), r.choice(b, len(b))) for _ in range(n)], [2.5, 97.5]).round(2).tolist()

out = {}
for n, s in enumerate(S):
    f = sorted(glob.glob(f"{probe}/{n:02d}_*.npz")); rows = []
    for p in f:
        z = np.load(p); r = {}
        for t in T:
            if f"own_{t}" not in z: continue
            own, menu = z[f"own_{t}"], z[f"menu_{t}"]; sd = menu.reshape(-1, menu.shape[-1]).std(0) + 1e-3   # menu: [10 tasks, 16 draws, 10 steps, 7]
            d = np.sort(np.sqrt((((own.mean(0) - menu.mean(1)) / sd) ** 2).mean((1, 2)))); order = np.argsort(np.sqrt((((own.mean(0) - menu.mean(1)) / sd) ** 2).mean((1, 2))))
            near = ((own[:, None] - menu.mean(1)[None]) / sd) ** 2; vote = np.bincount(near.mean((2, 3)).argmin(1), minlength=10) / len(own)   # which task does each single draw look like?
            r[t] = dict(spread=float((own.std(0) / sd).mean()), nearest=float(d[0]), gap=float(-(d[1] - d[0]) / (d[1] + 1e-6)), votes=float(-(vote[vote > 0] * np.log(vote[vote > 0])).sum()), top=[KNOWN[i] for i in order[:3]])
        rows.append(r)
    c = np.sort([-bag(s) @ bag(k) for k in KNOWN]); out[s] = dict(kind=SAID[s][0], looks=rows, words_far=float(c[0]), words_gap=float(-(c[1] - c[0])))
json.dump(out, open("runs/signals.json", "w"))
pick = lambda kind: [s for s in S if SAID[s][0] == kind and out[s]["looks"]]
V, C = pick("vague"), pick("reworded"); print(len(V), "vague,", len(C), "reworded")
for w in ("words_far", "words_gap"): a, b = [out[s][w] for s in V], [out[s][w] for s in C]; print(f"{w:10s} (no robot)   AUROC {auroc(a, b):.2f} {boot(a, b)}")
for sig in ("spread", "nearest", "gap", "votes"):
    line = []
    for t in T:
        m = lambda s: np.mean([l[t][sig] for l in out[s]["looks"] if t in l]); a, b = [m(s) for s in V], [m(s) for s in C]; line.append(f"{t}:{auroc(a, b):.2f}")
    print(f"{sig:10s} by step", " ".join(line), " last", boot(a, b))
for k in (1, 2, 3):
    print(f"meant task among nearest {k}:", {kind: round(float(np.mean([np.mean([m in l[t]["top"][:k] for m in SAID[s][1]]) for s in pick(kind) for l in out[s]["looks"] for t in (0,) if t in l])), 2) for kind in ("exact", "reworded", "vague")})
