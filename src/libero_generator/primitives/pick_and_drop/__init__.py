"""pick_and_drop primitive: pick an object resting on a support and drop it into a container."""
from .params import CtrlParams
from .policy import PickAndDropPolicy

__all__ = ["CtrlParams", "PickAndDropPolicy"]
