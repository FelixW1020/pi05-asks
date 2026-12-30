"""Third round: undo only as far as needed (see NOTEBOOK.md).  undo.py pilot | undo.py confirm"""
import pathlib, random, sys
from goals import GOALS, TRAINED, files
from said import KNOWN
import jobs
jobs.out = pathlib.Path("runs"); write = jobs.write
say = {n: n.replace("_", " ") for n in TRAINED}; known = {k: GOALS[k] for k in KNOWN}
PAIRS = [(a, b) for a in TRAINED for b in TRAINED if a != b]; random.Random(30).shuffle(PAIRS); PILOT, TEST = PAIRS[:45], PAIRS[45:]


def one(a, b, step, way, i, **kw):
    f, s = files(a); return dict(id=f"{say[a]}|{say[b]}|{step}|{way}|{i}", bddl=f, init=s, init_id=i, prompt=say[a], goals=known, stop_on=say[a], max_steps=300, switch={**dict(step=step, prompt=say[b], stop_on=say[b], max_steps=345), **kw})


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        write("undo_pilot", [one(a, b, s, f"undo{int(100 * f)}", 10, how="undo", frac=f, menu=KNOWN, out=f"/home/ubuntu/work/asks/undo/{PAIRS.index((a, b)):02d}_{s}_{int(100 * f)}.npz") for a, b in PILOT for s in (25, 60) for f in (0, .25, .5, .75, 1)])
    else:
        WAYS = dict(straight={}, home=dict(retreat=45, how="home", max_steps=300), homepose=dict(retreat=45, how="homepose", max_steps=300), undo=dict(how="undo"))
        write("undo_confirm", [one(a, b, s, w, i, **kw) for a, b in TEST for s in (25, 60) for w, kw in WAYS.items() for i in (12, 13)])
        write("undo_late", [one(a, b, 100, w, 12, **WAYS[w]) for a, b in TEST for w in ("straight", "homepose", "undo")])
