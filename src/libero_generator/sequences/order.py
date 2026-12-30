"""Order the literals of a conjunctive goal into primitive steps (docs/sequences.md, 'Order').

Each literal is resolved on its own with the single-literal rules of tasks.resolve. Ordering rules:
- a Close of a fixture comes after every In whose region belongs to that fixture (put in, then close);
- otherwise the BDDL order is kept (it is the instruction's order: "turn on the stove and put the moka
  pot on it");
- an In into an articulated fixture's region gets an implicit Open before it; the open compartments of OPEN_FIXTURES
  (LIBERO-90's wooden_two_layer_shelf) get none.
Literals no rule covers make the whole goal unsupported (NotImplementedError names them)."""
from __future__ import annotations


def _fixture_of(name: str) -> str:
    for suf in ("_contain_region", "_heating_region", "_top_region", "_middle_region", "_bottom_region", "_region"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


OPEN_FIXTURES = ("wooden_two_layer_shelf",)   # fixtures whose regions are open compartments: no door or drawer, nothing to Open
                                              # (the shelf has no articulation to Open; LIBERO-90 KITCHEN_SCENE9 / STUDY_SCENE4)


def articulated(region: str) -> bool:
    """Can `region` (an In destination) be opened? False for the open compartments of OPEN_FIXTURES."""
    return not _fixture_of(region).startswith(OPEN_FIXTURES)


def plan_steps(goal, single_rules) -> list[dict]:
    steps, missing = [], []
    for lit in goal:
        spec = None
        for rule in single_rules:
            spec = rule([lit])
            if spec is not None:
                break
        if spec is None:
            missing.append(lit)
        else:
            steps.append(dict(primitive=spec.primitive, args=dict(spec.args), literal=list(lit)))
    # a stack carried into a container (LIBERO-90 N-64/65 "stack the left bowl on the right bowl and place them in the tray"):
    # In(B, C) after On(A, B) moves B with A nested in it -> pick_and_place(B, C's contain region, nested=(A,)) (its stack grasp)
    for j, st in enumerate(steps):
        lit = st["literal"]
        if st["primitive"] not in ("pick_and_drop", "pick_and_place") or lit[0].lower() != "in" or not lit[2].endswith("_contain_region"):
            continue
        tops = [s_["literal"][1] for s_ in steps[:j] if s_["literal"][0].lower() == "on" and s_["literal"][2] == lit[1]]
        if tops:                                                # (a bowl into a container already resolves to pick_and_place)
            dest = st["args"]["dest"] if st["primitive"] == "pick_and_place" else lit[2]
            steps[j] = dict(primitive="pick_and_place", args=dict(target=lit[1], dest=dest, nested=tuple(tops)), literal=list(lit))
    # an object INTO an articulated fixture's region (drawer, microwave): open it first (skipped when already open)
    out = []
    for st in steps:
        if ((st["primitive"] == "pick_and_place" and st["args"].get("contain")) or st["primitive"] == "insert") and articulated(st["args"]["dest"]):
            out.append(dict(primitive="open_close", args=dict(target=st["args"]["dest"], open=True), literal=["Open", st["args"]["dest"]],
                            skip_if_holds=True, implicit=True))
        out.append(st)
    steps = out
    # several objects into the same container: pick_and_drop packs them (first into a corner, the next beside it)
    for prim in ("pick_and_drop", "pick_and_place"):           # several objects into / onto the same destination: pack them
        dests = [st["args"].get("dest") for st in steps if st["primitive"] == prim]
        for st in steps:
            if st["primitive"] == prim and dests.count(st["args"].get("dest")) > 1:
                st["args"]["pack"] = True
                if prim == "pick_and_place":                    # the later objects onto the same region (order-aware packing)
                    later = steps[steps.index(st) + 1:]
                    st["args"]["pack_next"] = tuple(x["args"]["target"] for x in later if x["primitive"] == prim
                                                    and x["args"].get("dest") == st["args"].get("dest"))
    if missing:
        raise NotImplementedError(f"no primitive covers the goal literals {missing} (sequence of {goal})")
    closes = [s for s in steps if s["literal"][0].lower() == "close"]
    others = [s for s in steps if s["literal"][0].lower() != "close"]
    # an implicit Open must stay before its In and after any explicit Close it would undo: kept in place (closes go last)
    ordered = list(others)
    for c in closes:
        fx = _fixture_of(c["literal"][1])
        # after the last In into that fixture, else keep its BDDL position among the others
        idx = [i for i, s in enumerate(ordered) if s["literal"][0].lower() == "in" and _fixture_of(s["literal"][2]).startswith(fx)]
        pos = (max(idx) + 1) if idx else min(len(ordered), [i for i, s in enumerate(steps) if s is c][0])
        ordered.insert(pos, c)
    return ordered
