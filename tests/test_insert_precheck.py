"""insert's height-window pre-check: the rule, the policy hook and generate.py's
handling of a deterministic planning rejection (no repeat for other candidates / fail-retry seeds)."""
import importlib.util
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from libero_generator.common.infeasible import PlanningInfeasible
from libero_generator.primitives.insert import policy as P
from libero_generator.primitives.insert.enclosure import enclosure_from_boxes, height_window
from libero_generator.primitives.insert.params import CtrlParams


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _microwave():
    """A box open toward -y with a 144 mm interior (z -0.072 .. 0.072 about the region centre at z 1.016: the L-10 microwave's
    world interior 0.944 .. 1.088)."""
    walls = [_box([-0.13, -0.08, -0.09], [-0.10, 0.12, 0.09]), _box([0.10, -0.08, -0.09], [0.13, 0.12, 0.09]),
             _box([-0.10, 0.10, -0.09], [0.10, 0.12, 0.09]), _box([-0.10, -0.08, -0.09], [0.10, 0.10, -0.072]),
             _box([-0.10, -0.08, 0.072], [0.10, 0.10, 0.09])]
    pos = np.array([0.0, 0.0, 1.016])
    return enclosure_from_boxes(pos, np.eye(3), np.array([0.12, 0.08, 0.06]), [w + pos for w in walls])


def _gen():
    spec = importlib.util.spec_from_file_location("generate_mod", Path(__file__).resolve().parents[1] / "scripts/generate.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_rule_microwave_mugs():
    E = _microwave(); c = CtrlParams()
    assert np.isclose(c.floor_gap, 0.003)
    red = height_window(E, 0.1327, c.floor_gap)                                   # the mug of red_mug_to_microwave_close:
    assert red["ok"] and red["interior_mm"] == 144.0 and abs(red["window_mm"] - 11.3) < 1e-9   # 11.3 mm free: kept
    assert red["needed_mm"] == 3.0
    assert height_window(E, 0.1061, c.floor_gap)["ok"] and height_window(E, 0.1032, c.floor_gap)["ok"]
    assert height_window(E, 0.141, c.floor_gap)["ok"]                             # exactly floor_gap free: kept
    tall = height_window(E, 0.1415, c.floor_gap)                                  # 2.5 mm free: no release under the ceiling
    assert not tall["ok"] and abs(tall["window_mm"] - 2.5) < 1e-9
    assert not height_window(E, 0.150, c.floor_gap)["ok"]                         # taller than the interior


def test_planning_infeasible_is_the_not_implemented_kind():
    ex = PlanningInfeasible("insert: height window", dict(window_mm=11.3, depends_on=dict(carry_margin=0.008)))
    assert isinstance(ex, NotImplementedError) and ex.info["reason"] == "insert: height window" and ex.info["window_mm"] == 11.3


def _policy(monkeypatch, h_obj, floor_gap=0.003):
    """An InsertPolicy shell (no simulator): snapshot / find_body / find_enclosure stubbed to the microwave above."""
    lo = np.array([0.0, 0.0, 0.95]); B = SimpleNamespace(lo=lo, hi=lo + np.array([0.1, 0.1, h_obj]))
    monkeypatch.setattr(P.S, "snapshot", lambda sim, finger_q=0.0: SimpleNamespace(bodies={"mug": B}))
    monkeypatch.setattr(P.S, "find_body", lambda snap, name: "mug")
    monkeypatch.setattr(P, "find_enclosure", lambda env, snap, dest: _microwave())
    pol = P.InsertPolicy.__new__(P.InsertPolicy)
    pol.env = SimpleNamespace(sim=None); pol.obs = {"robot0_gripper_qpos": np.zeros(2)}
    pol.target, pol.dest, pol.info = "red_coffee_mug_1", "microwave_1_heating_region", {}
    pol.ctrl = CtrlParams(floor_gap=floor_gap)
    return pol


def test_policy_precheck_raises_with_the_numbers(monkeypatch):
    pol = _policy(monkeypatch, 0.1415)
    with pytest.raises(PlanningInfeasible) as ei:
        pol._height_precheck()
    msg, info = str(ei.value), ei.value.info
    assert msg.startswith("insert: height window 144 mm < object 142 mm + margins 3 mm (free 2.5 mm")
    assert info["window_mm"] == 2.5 and info["h_obj_mm"] == 141.5 and info["needed_mm"] == 3.0
    assert info["depends_on"] == dict(floor_gap=0.003) and pol.info["precheck"]["ok"] is False


def test_policy_precheck_passes_and_records(monkeypatch):
    pol = _policy(monkeypatch, 0.1327)                                             # the red mug still plans
    hw = pol._height_precheck()
    assert hw["ok"] and pol.info["precheck"] is hw
    assert _policy(monkeypatch, 0.1415, floor_gap=0.002)._height_precheck()["ok"]


def test_policy_precheck_leaves_a_scene_without_opening_to_the_chains(monkeypatch):
    pol = _policy(monkeypatch, 0.1415)

    def no_opening(env, snap, dest):
        raise NotImplementedError("insert: expected one side opening")
    monkeypatch.setattr(P, "find_enclosure", no_opening)
    assert pol._height_precheck() is None and "precheck" not in pol.info


INF = dict(reason="insert: height window", window_mm=2.5, h_obj_mm=141.5, needed_mm=3.0, depends_on=dict(floor_gap=0.003))


def test_infeasible_for_keys():
    g = _gen()
    r = dict(success=False, infeasible=INF)
    assert g._infeasible_for(r) and g._infeasible_for(r, ("carry_path", "place_path"))
    assert not g._infeasible_for(r, ("floor_gap",))                               # a candidate changing the rule's input runs
    assert not g._infeasible_for(dict(success=False)) and not g._infeasible_for(dict(success=False, infeasible=None))


def _fake_run(g, monkeypatch, calls, infeasible=True):
    def run(scene, out, prm, ctrl, render, place=True, seed=None, spec=None):
        calls.append((str(out), seed))
        r = dict(episode_id=scene.episode_id, success=not infeasible, done=not infeasible, oracle_collided=False, accepted=not infeasible,
                 five=None, seed=seed, **({"infeasible": INF} if infeasible else {}))
        d = Path(out) / g._name(scene, seed); d.mkdir(parents=True, exist_ok=True); (d / "result.json").write_text(json.dumps(r))
        return r
    monkeypatch.setattr(g, "_run_episode", run)


def _args(**kw):
    a = Namespace(candidates="carry_path=arc,profile;place_path=corner,profile", no_render=True, no_place=False, no_suite_options=True,
                  strict=False, fail_retries=3, krfb=False)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_candidates_and_retries_skip_a_proven_rejection(monkeypatch, tmp_path):
    g = _gen(); calls = []
    _fake_run(g, monkeypatch, calls)
    scene = SimpleNamespace(episode_id="E1", suite="/x", task_name="t")
    out = tmp_path / "tag"; out.mkdir()
    prm, ctrl = SimpleNamespace(), SimpleNamespace()
    a = _args()
    r, c = g.generate_kr(scene, out, prm, ctrl, a, None, None)
    assert len(calls) == 1 and r["selected"]["skipped_candidates"] == ["profile+profile"]
    r, c = g.run_fail_retries(scene, out, prm, ctrl, a, None, None, r, c)
    assert len(calls) == 1 and r["skipped_retries"] == 3 and r["retry"]["rescued"] is False
    doc = json.loads((out / "E1" / "result.json").read_text())
    assert doc["skipped_retries"] == 3 and doc["infeasible"]["window_mm"] == 2.5 and doc["selected"]["skipped_candidates"] == ["profile+profile"]


def test_candidates_that_change_the_margin_still_run(monkeypatch, tmp_path):
    g = _gen(); calls = []
    _fake_run(g, monkeypatch, calls)
    scene = SimpleNamespace(episode_id="E", suite="/x", task_name="t")
    out = tmp_path / "tag"; out.mkdir()
    ctrl = SimpleNamespace(floor_gap=0.003)
    r = g.run_candidates(scene, out, SimpleNamespace(), ctrl, _args(candidates="floor_gap=0.003,0.002"), None, None)
    assert len(calls) == 2 and "skipped_candidates" not in r["selected"]


def test_ordinary_failures_still_retry(monkeypatch, tmp_path):
    g = _gen(); calls = []
    _fake_run(g, monkeypatch, calls, infeasible=False)
    scene = SimpleNamespace(episode_id="E", suite="/x", task_name="t")
    out = tmp_path / "tag"; out.mkdir()
    first = dict(success=False, done=False, oracle_collided=False, accepted=False)
    (out / "E").mkdir(); (out / "E" / "result.json").write_text(json.dumps(first))
    r, _ = g.run_fail_retries(scene, out, SimpleNamespace(), SimpleNamespace(), _args(candidates="none"), None, None, first)
    assert len(calls) == 1 and r["retry"]["rescued"] and "skipped_retries" not in r        # the first retry succeeds (fake)
