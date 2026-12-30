"""Second round, designed after the first (see NOTEBOOK.md): backoff, clear, late.  more.py OUTDIR"""
import json, pathlib, sys
from goals import GOALS, TRAINED, files
from said import KNOWN, VAGUE
from jobs import job, write
MID, B_STOVE, W_TOP, DRAWER, B_TOP, PUSH, CHEESE, TURN, B_PLATE, W_RACK = KNOWN; W = "/home/ubuntu/work/asks"
HARDER = {MID: ["the second drawer down needs to be open", "slide the drawer in the middle out", "I need what is in the middle drawer so open it", "get the centre drawer open for me"],
    B_STOVE: ["set the dish on the burner", "the black bowl needs to sit on the cooker", "I want to heat up the bowl so put it on the stove", "stove is where the bowl goes"],
    W_TOP: ["stand the bottle of wine up on the cabinet", "wine goes up on the cabinet", "the bottle should be on top of the drawers", "get the wine off the table and onto the cabinet"],
    DRAWER: ["the bowl lives in the top drawer so put it in there", "stash the bowl in the upper drawer", "pull the top drawer open and drop the bowl in", "hide the bowl in the highest drawer"],
    B_TOP: ["the bowl goes up on the cabinet", "stand the bowl on the top of the cabinet", "get the bowl off the table and onto the cabinet", "leave the black bowl on top of the drawers"],
    PUSH: ["shove the plate over so it sits in front of the stove", "the plate should be right before the stove", "nudge the plate up to the front of the stove", "scoot the plate along the table to the front edge of the stove"],
    CHEESE: ["the bowl needs cream cheese in it", "pop the cheese into the bowl", "add the cream cheese to the bowl", "I want the packet of cheese sitting in the bowl"],
    TURN: ["get the burner going", "light the stove", "I want to cook so start the stove", "flip the knob so the stove is on"],
    B_PLATE: ["rest the bowl on top of the plate", "the plate should have the bowl on it", "stack the bowl onto the plate", "bowl goes on the plate"],
    W_RACK: ["slot the wine into the rack", "the rack is where the bottle goes", "store the wine bottle in the wine rack", "rack the wine"]}
if __name__ == "__main__":
    say = {n: n.replace("_", " ") for n in TRAINED}; known = {k: GOALS[k] for k in KNOWN}; rows = []
    for a in TRAINED:
        for b in TRAINED:
            if a == b: continue
            for step in (25, 60):
                for how in ("straight", "open", "lift", "home"):
                    for i in (10, 11):   # starts not used in the first correction run (0 to 3)
                        f, s = files(a); sw = dict(step=step, prompt=say[b], stop_on=say[b], max_steps=345 if how == "straight" else 300) | ({} if how == "straight" else dict(retreat=45, how=how))
                        rows.append(dict(id=f"{say[a]}|{say[b]}|{step}|{how}|{i}", bddl=f, init=s, init_id=i, prompt=say[a], goals=known, stop_on=say[a], max_steps=300, switch=sw))
    write("backoff", rows)
    write("clear", [job("clear", s, i, k=16, stop_on=g, probe=dict(until=0, menu=KNOWN, out=f"{W}/clear/{n:02d}_{i}.npz")) for n, (s, g) in enumerate((s, g) for g, v in HARDER.items() for s in v) for i in range(10)])
    rows = []
    for s, meant in VAGUE.items():
        for g in meant:
            for i in range(3 if len(meant) > 3 else 5): j = job("late", s, i, stop_on=g, switch=dict(step=30, prompt=g, stop_on=g, retreat=45, how="home")); j["id"] += f"|{g}|30"; rows.append(j)
    write("late", rows)
