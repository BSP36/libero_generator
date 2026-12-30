"""dataset_qc: quality checks of generated LIBERO-like demonstrations (the npz files that scripts/make_demos.py writes).

Two layers:

  L1 filter  cheap checks on the arrays of every episode (episode.py; no simulator): high recall, false positives expected
  L2 verify  replay of an episode in the simulator with tiny perturbations of its initial state (replay/stability.py)

A demonstration reaches these checks after the generator's own acceptance (goal reached, no collision, upright rule, open-loop
replay). REGISTRY lists every check; `catalog()` prints it; `get(id)` returns one entry."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Check:
    id: str
    layer: str            # L1 filter | L2 verify
    family: str           # physics | still | gripper | object | render | stability
    detects: str
    rule: str             # threshold / decision rule
    impl: str             # the function or module (dataset_qc.*) that implements it
    input: str = ""       # npz | sim
    scan: bool = True     # run by `python -m dataset_qc scan`
    notes: str = ""
    tags: tuple = field(default_factory=tuple)


_C = Check
REGISTRY: dict[str, Check] = {c.id: c for c in [
    # ---------------- L1 episode filters (arrays of one npz)
    _C("ep.nonfinite", "L1 filter", "physics", "values no rule can judge: NaN / inf in state, eef_quat, action, object_pos, object_quat; non-unit (e.g. all-zero) quaternions",
       "any non-finite value, or a quaternion norm that differs from 1 by > 1e-3 = fail; no other check is run on the episode", "dataset_qc.episode.bad_values", "npz"),
    _C("ep.still_v2", "L1 filter", "still", "still run >= 10 steps before done", "grip < 1 mm AND turn < 0.5 deg per step; >= 10 observed still steps in a row before done (steps t < done) = fail, also when the run goes on after done",
       "dataset_qc.episode.still_mask / still_report", "npz"),
    _C("ep.still_tail", "L1 filter", "still", "still run >= 10 steps that crosses done or lies after it (release tail), or that reaches 10 only with the unobserved last step",
       "same still step; a run >= 10 with fewer than 10 observed steps before done = review; a run that reaches the last frame counts one step more (the step of the last action is not observed)",
       "dataset_qc.episode.still_tail", "npz"),
    _C("ep.lead_wait", "L1 filter", "still", "leading zero-action wait", "lead_wait_k >= 2 = fail", "dataset_qc.episode.lead_wait", "npz"),
    _C("ep.gripper_stick", "L1 filter", "gripper", "object rises with the opening fingers", "> 8 mm with the hand within 30 steps of an open, a finger joint > 0.03 = fail",
       "dataset_qc.episode.gripper_stick", "npz"),
    _C("ep.air_close", "L1 filter", "gripper", "gripper clack (close / reopen that grasps nothing)", "close <= 8 steps, nothing moves >= 5 mm, then open = review; caddy-book pre-shape = keep",
       "dataset_qc.episode.air_closes", "npz"),
    _C("ep.fall", "L1 filter", "object", "target falls visibly after done (done fires while it is held above the goal)", "drop > 20 mm in the frames after done = fail; review when the last primitive of the episode is pick_and_drop (it releases above the container by design)",
       "dataset_qc.episode.fall_after", "npz"),
    _C("ep.no_release", "L1 filter", "object", "the episode has no release tail: it ends at the step the goal is reached, the letting go and the retreat are not in it",
       "meta['release']['extended'] is false = review; the detail is the reason the tail was not kept", "dataset_qc.__main__.scan_npz", "npz"),
    _C("ep.tail_disp", "L1 filter", "object", "the steps after done move an object the task names", "> 10 mm (L1 distance from the frame at done) = review", "dataset_qc.episode.displacement",
       "npz"),
    _C("ep.tail_disp_other", "L1 filter", "object", "the steps after done move an object the task does not name", "> 1 mm (L1 distance from the frame at done) = fail",
       "dataset_qc.episode.displacement", "npz", notes="a check id of its own, so that a decision on the ep.tail_disp review of the same episode cannot clear it"),
    _C("ep.prefix_disp", "L1 filter", "physics", "an object the task does not name moves up to done (collision)", "> 1 mm (L1 distance from frame 0) = fail", "dataset_qc.episode.displacement", "npz",
       notes="from the stored frames; the observation after the last action of an episode cut at done is not in the npz"),
    _C("ep.front_blank", "L1 filter", "render", "front camera sees only the wall", "beige fraction of the upper three quarters of the rows > 0.95 = fail", "dataset_qc.episode.front_blank", "npz"),
    _C("ep.sky", "L1 filter", "render", "broken front view (sky / floor only)", "stored top-half blue fraction > 0.3 = review", "dataset_qc.episode.sky_fraction", "npz",
       notes="misses flipped images and some broken scenes"),
    # ---------------- L2 verification in the simulator
    _C("replay.stability", "L2 verify", "stability", "demo breaks under numeric differences (another CPU)",
       "reference replay + replays with init + N(0, 1e-9) (4 for a decision): same done, goal holds, no collision", "dataset_qc.replay.stability", "sim", scan=False,
       notes="the level 1e-6 also breaks about 10 % of sound demos: reported for information, not a gate"),
]}


def get(cid: str) -> Check:
    return REGISTRY[cid]


def catalog(layer: str | None = None) -> str:
    rows = [c for c in REGISTRY.values() if layer is None or c.layer.startswith(layer)]
    return "\n".join(f"{c.id:22s} {c.layer:10s} {c.family:9s} {c.detects}  [{c.rule}]  -> {c.impl}" for c in rows)
