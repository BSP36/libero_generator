"""Primitive tasks: one sub-package per primitive, registered here by name.

A primitive turns a task specification (tasks.TaskSpec: primitive name + arguments such as the target
object and the destination) into a policy that generates one demonstration.
"""
from .pick_and_drop import CtrlParams as PickAndDropCtrl, PickAndDropPolicy
from .pick_and_place import CtrlParams as PickAndPlaceCtrl, PickAndPlacePolicy
from .insert import CtrlParams as InsertCtrl, InsertPolicy
from .open_close import CtrlParams as OpenCloseCtrl, OpenClosePolicy
from .turn_on_off import CtrlParams as TurnOnOffCtrl, TurnOnOffPolicy

REGISTRY = {"pick_and_drop": (PickAndDropPolicy, PickAndDropCtrl),
            "pick_and_place": (PickAndPlacePolicy, PickAndPlaceCtrl),
            "turn_on_off": (TurnOnOffPolicy, TurnOnOffCtrl),
            "open_close": (OpenClosePolicy, OpenCloseCtrl),
            "insert": (InsertPolicy, InsertCtrl)}


def get(name: str):
    """(policy class, execution-parameter class) of a registered primitive."""
    if name not in REGISTRY:
        raise KeyError(f"unknown primitive {name!r}; registered: {sorted(REGISTRY)}")
    return REGISTRY[name]
