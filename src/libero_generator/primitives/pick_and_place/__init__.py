"""pick_and_place: pick an object and set it down ON a destination (object or region): BDDL goals
On(obj, X)."""
from .params import CtrlParams
from .policy import PickAndPlacePolicy

__all__ = ["CtrlParams", "PickAndPlacePolicy"]
