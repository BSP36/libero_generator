"""Task layer: read a task's BDDL and map its goal to a primitive with arguments."""
from .resolve import RULES, TaskSpec, resolve

__all__ = ["RULES", "TaskSpec", "resolve"]
