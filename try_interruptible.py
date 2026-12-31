"""The add-on in openpi's own LIBERO loop (look, 5 moves, look), with a new instruction halfway.  try_interruptible.py RESULTS.jsonl [workers] [port]   Needs serve.py on 8000.
STOCK=1: the server is openpi's own instead, unchanged: scripts/serve_policy.py --env LIBERO."""
import json, os, sys
import numpy as np
import sim
from interruptible import Interruptible
from undo import TEST, files, known, say
AT, LAST = 60, 405


class Pi:   # serve.py speaks its own dialect; this gives it openpi's
    def __init__(self, client, seed): self.c, self.seed, self.n = client, seed, 0
    def infer(self, x):
        if os.environ.get("STOCK"): return self.c.infer(x)
        self.n += 1; return {"actions": np.asarray(self.c.infer(dict(obs={k: v for k, v in x.items() if k != "prompt"}, k=1, seed=[*self.seed, self.n], prompt=x["prompt"]))["actions"])[0]}


def episode(env, client, j):
    env.seed(7); env.reset(); o = env.set_init_state(sim.INITS.setdefault(j["init"], __import__("torch").load(j["init"]))[j["init_id"]])
    for _ in range(10): o = env.step([0.0] * 6 + [-1.0])[0]
    policy = Pi(client, [0, j["init_id"]]); policy = Interruptible(policy) if j["with"] else policy; plan, back = [], 0
    for t in range(LAST):
        if t == AT: plan = []
        if not plan: r = policy.infer(dict(sim.look(o), prompt=j["a"] if t < AT else j["b"])); plan = list(r["actions"][:5]); back += 5 * bool(r.get("going_back"))
        o = env.step(np.asarray(plan.pop(0)).tolist())[0]
        if t > AT and all(env.env._eval_predicate(p) for p in j["goal"]): return dict(id=j["id"], success=True, steps=t + 1, back=back)
    return dict(id=j["id"], success=False, steps=LAST, back=back)


sim.episode = episode
if __name__ == "__main__":
    rows = [dict(id=f"{say[a]}|{say[b]}|{w}|{i}", bddl=files(a)[0], init=files(a)[1], init_id=i, a=say[a], b=say[b], goal=known[say[b]], **{"with": w}) for a, b in TEST for w in (True, False) for i in (14,)]
    rows.sort(key=lambda r: r["bddl"]); open("runs/addon.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); sys.argv[1:] = ["runs/addon.jsonl", *sys.argv[1:]]; sim.main()
