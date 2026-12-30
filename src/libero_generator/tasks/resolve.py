"""Task -> primitive resolution.

A task is identified by its BDDL goal, not by its name, so the same rules cover LIBERO benchmark tasks
and custom tasks written as BDDL. Each rule inspects the goal literals and returns a TaskSpec
(primitive name + keyword arguments for the primitive's policy), or None to let the next rule try.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .bddl import goal_literals


@dataclass
class TaskSpec:
    primitive: str
    args: dict = field(default_factory=dict)
    goal: list = field(default_factory=list)


HOLLOW_WIDE = ("bowl",)    # object names of hollow objects wider than the open gripper (grasped at the rim)


def _hollow_into_container(goal):
    """(In <bowl> <container>_contain_region) -> pick_and_place(target=bowl, dest=container): a bowl is wider than the open
    gripper, so pick_and_drop's top grasp cannot hold it; pick_and_place
    grasps it at the rim (common.grasp_rim, pitched to the flare) and sets it down on the container's floor, where LIBERO's
    In holds (body origin inside the region). Only LIBERO-90 has such goals (LIVING_ROOM_SCENE4 bowl into the tray)."""
    if len(goal) == 1 and goal[0][0].lower() == "in" and goal[0][2].endswith("_contain_region") \
            and any(w in goal[0][1] for w in HOLLOW_WIDE):
        obj, region = goal[0][1], goal[0][2]
        return TaskSpec("pick_and_place", dict(target=obj, dest=region[: -len("_contain_region")]), goal)
    return None


def _in_container(goal):
    """(In <obj> <container>_contain_region) -> pick_and_drop(target=obj, dest=container)."""
    if len(goal) == 1 and goal[0][0].lower() == "in" and goal[0][2].endswith("_contain_region"):
        obj, region = goal[0][1], goal[0][2]
        return TaskSpec("pick_and_drop", dict(target=obj, dest=region[: -len("_contain_region")]), goal)
    return None


ENCLOSURES = ("microwave",     # fixtures whose region is reached through a side opening under a ceiling
              "wooden_two_layer_shelf")   # LIBERO-90 (KITCHEN_SCENE9, STUDY_SCENE4): the shelf's top / bottom compartments, open at the front


def _insert_enclosure(goal):
    """(In <obj> <enclosure region>) for a fixture with a ceiling over its region and a side opening (the microwave's
    heating region) -> insert(target=obj, dest=region); the sequence layer opens it first."""
    if len(goal) == 1 and goal[0][0].lower() == "in" and goal[0][2].startswith(ENCLOSURES):
        return TaskSpec("insert", dict(target=goal[0][1], dest=goal[0][2]), goal)
    return None


def _in_fixture_region(goal):
    """(In <obj> <fixture region>) for a region that is not a container's '_contain_region' (a drawer; an enclosure
    such as the microwave is matched before, by _insert_enclosure) -> pick_and_place(target=obj, dest=region, contain=True); the
    sequence layer opens it first."""
    if len(goal) == 1 and goal[0][0].lower() == "in" and not goal[0][2].endswith("_contain_region"):
        return TaskSpec("pick_and_place", dict(target=goal[0][1], dest=goal[0][2], contain=True), goal)
    return None


def _on_destination(goal):
    """(On <obj> <dest>) with dest an object or a site region -> pick_and_place(target=obj, dest=dest)."""
    if len(goal) == 1 and goal[0][0].lower() == "on":
        return TaskSpec("pick_and_place", dict(target=goal[0][1], dest=goal[0][2]), goal)
    return None


def _turn(goal):
    """(Turnon X) / (Turnoff X) -> turn_on_off(target=X, on=True / False)."""
    if len(goal) == 1 and goal[0][0].lower() in ("turnon", "turnoff"):
        return TaskSpec("turn_on_off", dict(target=goal[0][1], on=goal[0][0].lower() == "turnon"), goal)
    return None


def _open_close(goal):
    """(Open X) / (Close X) -> open_close(target=X, open=True / False)."""
    if len(goal) == 1 and goal[0][0].lower() in ("open", "close"):
        return TaskSpec("open_close", dict(target=goal[0][1], open=goal[0][0].lower() == "open"), goal)
    return None


SINGLE = [_hollow_into_container, _in_container, _insert_enclosure, _in_fixture_region, _on_destination, _turn, _open_close]


def _sequence(goal):
    """A conjunction of several literals, or a single literal that needs a precondition step (an object into a
    drawer: open it first) -> sequence(steps=[...]) ordered by sequences.order.plan_steps."""
    from ..sequences.order import articulated
    if len(goal) > 1 or (len(goal) == 1 and goal[0][0].lower() == "in" and not goal[0][2].endswith("_contain_region")
                         and articulated(goal[0][2])):     # an open shelf compartment needs no Open: its primitive alone
        from ..sequences.order import plan_steps
        return TaskSpec("sequence", dict(steps=plan_steps(goal, SINGLE)), goal)
    return None


RULES = [_sequence] + SINGLE


def resolve(bddl_text: str) -> TaskSpec:
    goal = goal_literals(bddl_text)
    for rule in RULES:
        spec = rule(goal)
        if spec is not None:
            return spec
    raise NotImplementedError(f"no primitive covers the goal {goal}; supported goal predicates: On, In, Open, Close, Turnon, Turnoff "
                              "(docs/custom_tasks.md, 'Goals and primitives')")
