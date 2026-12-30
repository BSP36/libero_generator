"""Remedies of the failure feedback loop (runtime/remedies.py, docs/failure_feedback.md): presets, the remedy plan per class, the tray-first alternative chain and the ledgers.
Pure functions; no environment."""
import csv

from libero_generator.runtime import remedies as RM


def test_tight_preset_values():
    kv = dict(t.split("=") for t in RM.PRESETS["tight"])
    assert float(kv["carry_margin"]) == 0.003 and float(kv["hand_margin"]) == 0.003 and float(kv["floor_gap"]) == 0.002


def test_tight_preset_keys_exist():
    import dataclasses
    import importlib
    fields = set()
    for mod in ("libero_generator.primitives.insert.params", "libero_generator.primitives.pick_and_place.params",
                "libero_generator.common.params"):
        m = importlib.import_module(mod)
        for v in vars(m).values():
            if dataclasses.is_dataclass(v):
                fields |= {f.name for f in dataclasses.fields(v)}
    for t in RM.PRESETS["tight"]:
        assert t.split("=")[0] in fields, t


def test_speed_tokens():
    kv = dict(t.split("=") for t in RM.speed_tokens(0.7))
    assert abs(float(kv["v_max"]) - 0.0091) < 1e-9 and abs(float(kv["v_app"]) - 0.0035) < 1e-9 and abs(float(kv["w_max"]) - 0.042) < 1e-9


def test_plan_per_class():
    assert RM.plan("A", "exclude_infeasible", False) == dict(kind="ledger_infeasible", run=False)
    b = RM.plan("B", "retry_margin_tight", False); assert b["run"] and b["init"] == "same" and b["set"] == list(RM.PRESETS["tight"])
    assert RM.plan("C", "ledger_needs_skill", False)["kind"] == "ledger_needs_skill"
    assert RM.plan("C", "ledger_needs_skill", True) == dict(kind="alt_chain", run=True, init="same")
    d = RM.plan("D", "retry_other_init", False); assert d["init"] == "next" and d["speed"] == 0.7 and d["judge_variant"] == "retry_other_init"
    assert RM.plan("E", "human_review", False)["run"] is False


class _Spec:
    def __init__(self, primitive, args):
        self.primitive, self.args = primitive, args


def test_tray_first_chain():
    st = [dict(primitive="pick_and_place", args=dict(target="bowl_2", dest="ramekin_1"), literal=["On", "bowl_2", "ramekin_1"]),
          dict(primitive="pick_and_place", args=dict(target="ramekin_1", dest="tray_1", nested=("bowl_2",)), literal=["In", "ramekin_1", "tray_1_contain_region"])]
    name, a = RM.alt_chain(_Spec("sequence", dict(steps=st)))
    assert name == "tray_first"
    assert a["steps"][0]["args"] == dict(target="ramekin_1", dest="tray_1") and a["steps"][0]["literal"][0] == "In"
    assert a["steps"][1] == st[0]
    assert st[1]["args"]["nested"] == ("bowl_2",)                       # input untouched
    assert RM.alt_chain(_Spec("pick_and_place", dict(target="x", dest="y"))) == (None, None)
    st2 = [dict(st[0]), dict(st[1], args=dict(target="ramekin_1", dest="tray_1"))]   # no nested -> not a stack carry
    assert RM.alt_chain(_Spec("sequence", dict(steps=st2))) == (None, None)


def test_ledger_append(tmp_path):
    p = tmp_path / "sub" / "l.csv"
    row = dict(task_id="S-05", bddl_stem="t_x", episode="R1-S-05-0000", remedy="ledger_needs_skill", reason="r", evidence="e", source="s")
    row["class"] = "C"
    assert RM.ledger_append(p, row) and not RM.ledger_append(p, row)
    assert RM.ledger_append(p, dict(row, episode="R1-S-05-0001"))
    rows = list(csv.DictReader(open(p)))
    assert len(rows) == 2 and rows[0]["class"] == "C" and list(rows[0]) == list(RM.LEDGER_FIELDS)


def test_ledger_append_writes_the_header_into_an_empty_file(tmp_path):
    p = tmp_path / "l.csv"; p.write_text("")                              # e.g. created by `touch`
    row = dict(task_id="S-05", bddl_stem="t_x", episode="R1-S-05-0000", remedy="exclude_infeasible", reason="r", evidence="e", source="s")
    row["class"] = "A"
    assert RM.ledger_append(p, row) and not RM.ledger_append(p, row) and not RM.ledger_append(p, dict(row, reason="other words"))
    assert p.read_text().splitlines()[0] == ",".join(RM.LEDGER_FIELDS)
    rows = list(csv.DictReader(open(p)))
    assert len(rows) == 1 and rows[0]["task_id"] == "S-05" and rows[0]["class"] == "A" and rows[0]["date"]


def test_speed_tokens_scale_the_configured_values():
    assert RM.speed_tokens(1.0) == ["v_max=0.013", "v_app=0.005", "w_max=0.06"]
    assert RM.speed_tokens(0.5, base=dict(v_max=0.02)) == ["v_max=0.01", "v_app=0.0025", "w_max=0.03"]


def test_tray_first_instruction_execution_order():
    # stack-then-place instructions run with tray_first
    cases = {"stack the left bowl on the right bowl and place them in the tray": "put the right bowl in the tray and stack the left bowl on it",
             "stack the right bowl on the left bowl and place them in the tray": "put the left bowl in the tray and stack the right bowl on it",
             "stack the middle black bowl on the back black bowl and place them in the tray": "put the back black bowl in the tray and stack the middle black bowl on it",
             "stack the black bowl on the plate and put them in the basket": "put the plate in the basket and stack the black bowl on it"}
    for old, new in cases.items():
        assert RM.tray_first_instruction(old) == new
        ins, extra = RM.chain_instruction("tray_first", old)
        assert ins == new and extra == dict(instruction_original=old, instruction_note=RM.INSTRUCTION_NOTE["tray_first"])
    assert RM.tray_first_instruction("stack the black bowl at the front on the black bowl in the middle") is None   # no container
    try:
        RM.chain_instruction("tray_first", "put the bowl on the plate")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert RM.chain_instruction(None, "put the bowl on the plate") == ("put the bowl on the plate", {})
    assert RM.chain_instruction("other_chain", "x") == ("x", {})
    assert set(RM.ALT_CHAIN_INSTRUCTION) <= set(RM.ALT_CHAINS)
