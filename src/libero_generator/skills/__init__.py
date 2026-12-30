"""Primitive skills: the core of the generator. A primitive task is a chain of skills (skills.base.SkillChain).
Catalog of the skills: docs/skills.md (META in each module: what it does, when it applies, variation).
"""
from .approach_pick import ApproachPick
from .approach_pose import ApproachPose
from .articulate import OpenDoor, PullDrawer, PushDoor, PushDrawer
from .insert_carry import InsertCarry, PushIn
from .turn_knob import TurnKnob
from .grip_settle import GripSettle
from .lift_arc_drop import LiftArcDrop
from .place_on import LayInto, LiftMovePlace, LowCarryPlace, PlaceInto
from .slide_out import SlideOut
from .tilted_insert import PitchedCarry, SagCarry, TiltedCarry, TiltedRetreat
from .verify_lift import VerifyLift

CATALOG = {s.name: s for s in (ApproachPick, GripSettle, SlideOut, LiftArcDrop, LowCarryPlace, LiftMovePlace, PlaceInto, LayInto, VerifyLift,
                               TurnKnob, ApproachPose, PullDrawer, PushDrawer, PushDoor, OpenDoor, InsertCarry, PushIn, TiltedCarry, TiltedRetreat,
                               PitchedCarry, SagCarry)}
