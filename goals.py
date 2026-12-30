"""The LIBERO-Goal scene: one table, ten trained tasks, plus tasks nobody trained for that the same objects allow."""
import os
L = os.environ.get("LIBERO_FILES", "/home/ubuntu/openpi/third_party/libero/libero/libero")
BOWL, CHEESE, WINE, PLATE = "akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"
STOVE, TOP, DRAWER, RACK, FRONT = "flat_stove_1_cook_region", "wooden_cabinet_1_top_side", "wooden_cabinet_1_top_region", "wine_rack_1_top_region", "main_table_stove_front_region"
# file name: (predicates, object words, place words)
TRAINED = {
    "open_the_middle_drawer_of_the_cabinet": ([["open", "wooden_cabinet_1_middle_region"]], "middle drawer", "cabinet"),
    "put_the_bowl_on_the_stove": ([["on", BOWL, STOVE]], "bowl", "stove"),
    "put_the_wine_bottle_on_top_of_the_cabinet": ([["on", WINE, TOP]], "wine bottle", "top of the cabinet"),
    "open_the_top_drawer_and_put_the_bowl_inside": ([["in", BOWL, DRAWER]], "bowl", "top drawer"),
    "put_the_bowl_on_top_of_the_cabinet": ([["on", BOWL, TOP]], "bowl", "top of the cabinet"),
    "push_the_plate_to_the_front_of_the_stove": ([["on", PLATE, FRONT]], "plate", "front of the stove"),
    "put_the_cream_cheese_in_the_bowl": ([["on", CHEESE, BOWL]], "cream cheese", "bowl"),
    "turn_on_the_stove": ([["turnon", "flat_stove_1"]], "stove", ""),
    "put_the_bowl_on_the_plate": ([["on", BOWL, PLATE]], "bowl", "plate"),
    "put_the_wine_bottle_on_the_rack": ([["on", WINE, RACK]], "wine bottle", "rack"),
}
_obj = {"bowl": BOWL, "cream cheese": CHEESE, "wine bottle": WINE, "plate": PLATE}
_place = {"on the stove": ("on", STOVE), "on top of the cabinet": ("on", TOP), "on the plate": ("on", PLATE), "in the bowl": ("on", BOWL),
          "on the rack": ("on", RACK), "in the top drawer": ("in", DRAWER)}
_known = {(p[0][0], *p[0][1:]) for p, _, _ in TRAINED.values() if len(p[0]) == 3}
# every object with every place, minus the trained pairs and the impossible ones (a thing on itself)
NEW = {(f"open the top drawer and put the {o} inside" if b == DRAWER else f"put the {o} {w}"): ([[r, a, b]], o, w) for o, a in _obj.items() for w, (r, b) in _place.items() if a != b and (r, a, b) not in _known}
GOALS = {**{n.replace("_", " "): p for n, (p, _, _) in TRAINED.items()}, **{n: p for n, (p, _, _) in NEW.items()}}


def files(name, suite="libero_goal"): return f"{L}/bddl_files/{suite}/{name}.bddl", f"{L}/init_files/{suite}/{name}.pruned_init"
