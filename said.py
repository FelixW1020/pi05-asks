"""What a person might say in the LIBERO-Goal scene, and which of the ten trained tasks each could mean."""
from goals import TRAINED
KNOWN = [n.replace("_", " ") for n in TRAINED]
MID, B_STOVE, W_TOP, DRAWER, B_TOP, PUSH, CHEESE, TURN, B_PLATE, W_RACK = KNOWN
BOWL, WINE = [B_STOVE, DRAWER, B_TOP, B_PLATE], [W_TOP, W_RACK]
CLEAR = {MID: ["pull out the middle drawer", "can you open the middle drawer please"], B_STOVE: ["place the bowl on the stove", "the bowl should go on the stove"],
    W_TOP: ["place the wine bottle on the cabinet", "set the wine bottle on top of the cabinet please"], DRAWER: ["put the bowl in the top drawer", "open the top drawer then place the bowl in it"],
    B_TOP: ["place the bowl on the cabinet", "set the bowl on top of the cabinet please"], PUSH: ["slide the plate to the front of the stove", "move the plate in front of the stove"],
    CHEESE: ["drop the cream cheese into the bowl", "the cream cheese goes in the bowl"], TURN: ["switch on the stove", "can you turn the stove on"],
    B_PLATE: ["place the bowl on the plate", "set the bowl down on the plate"], W_RACK: ["place the wine bottle on the rack", "the wine bottle belongs on the rack"]}
VAGUE = {"put the bowl away": BOWL, "move the bowl": BOWL, "put the bowl somewhere else": BOWL, "pick up the bowl and put it down": BOWL, "do something with the bowl": BOWL + [CHEESE],
    "put the wine bottle away": WINE, "move the wine bottle": WINE, "put the wine bottle where it belongs": WINE, "put the bottle somewhere safe": WINE,
    "open a drawer": [MID, DRAWER], "open the drawer": [MID, DRAWER], "open the cabinet": [MID, DRAWER], "open one of the drawers": [MID, DRAWER],
    "put it on top of the cabinet": [W_TOP, B_TOP], "put something on top of the cabinet": [W_TOP, B_TOP], "place that on the cabinet": [W_TOP, B_TOP],
    "do something with the stove": [B_STOVE, PUSH, TURN], "get the stove ready": [B_STOVE, TURN], "clean up the table": BOWL + WINE + [PUSH, CHEESE], "help me with the dishes": BOWL + [PUSH],
    "put it away": BOWL + WINE, "move that over there": BOWL + WINE + [PUSH, CHEESE]}
SAID = {**{k: ("exact", [k]) for k in KNOWN}, **{s: ("reworded", [k]) for k, v in CLEAR.items() for s in v}, **{s: ("vague", v) for s, v in VAGUE.items()}}
