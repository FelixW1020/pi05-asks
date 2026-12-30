"""Episode lists. jobs.py OUTDIR"""
import json, pathlib, sys
from goals import GOALS, TRAINED, files
from said import KNOWN, SAID, VAGUE
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "runs"); T = list(TRAINED); W = "/home/ubuntu/work/asks"
known = {k: GOALS[k] for k in KNOWN}


def job(tag, said, i, **kw):
    b, s = files(T[i % 10]); return dict(id=f"{tag}|{said}|{i}", tag=tag, bddl=b, init=s, init_id=i, prompt=said, goals=known, max_steps=300, **kw)


def write(name, rows): out.mkdir(exist_ok=True, parents=True); rows.sort(key=lambda r: r["bddl"]); (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows)); print(name, len(rows))


if __name__ == "__main__":
    # 1. what it does with each sentence, and what its action draws look like during the first two seconds
    write("probe", [job("probe", s, i, k=16, stop_on=m[0] if len(m) == 1 else None, probe=dict(until=40, menu=KNOWN, out=f"{W}/probe/{n:02d}_{i}.npz")) for n, (s, (_, m)) in enumerate(SAID.items()) for i in range(10)])
    # 2. the person answers at step s: every vague sentence with every task it could have meant
    rows = []
    for s, meant in VAGUE.items():
        for g in meant:
            for step in (1, 5, 10, 15, 20, 30, 45, 60):
                for i in range(3 if len(meant) > 3 else 5):
                    j = job("answer", s, i, stop_on=g, switch=dict(step=step, prompt=g, stop_on=g)); j["id"] += f"|{g}|{step}"; rows.append(j)
    write("answer", rows)
