"""The judge contract (runtime/failure_judge.py) and scripts/judge_failures.py `collect` on verdict files a judge may really
write: not JSON, JSON that is not an object, fields of the wrong type. No simulator."""
import importlib.util
import json
from pathlib import Path

import pytest

from libero_generator.runtime import failure_judge as FJ

GOOD = {"class": "D", "remedy": "retry_other_init", "confidence": 0.7, "evidence": ["frames/fail.png"], "notes": ""}


def _script():
    spec = importlib.util.spec_from_file_location("judge_failures", Path(__file__).parents[1] / "scripts" / "judge_failures.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("v", [[], "A", None, 3, 0.5, True, [GOOD]])
def test_validate_a_verdict_that_is_not_an_object(v):
    err = FJ.validate(v)
    assert len(err) == 1 and "one JSON object" in err[0] and type(v).__name__ in err[0]


def test_validate_fields_of_the_wrong_type():
    assert FJ.validate(GOOD) == []
    assert FJ.validate(dict(GOOD, **{"class": ["D"]})) == ["class ['D'] not in A-E"]            # unhashable: an error, no exception
    assert FJ.validate(dict(GOOD, **{"class": {"D": 1}})) == ["class {'D': 1} not in A-E"]
    assert FJ.validate(dict(GOOD, remedy=["retry_other_init"])) == ["remedy ['retry_other_init'] not in the table"]
    assert FJ.validate(dict(GOOD, **{"class": "d"})) == ["class 'd' not in A-E"]
    assert FJ.validate({k: v for k, v in GOOD.items() if k != "class"}) == ["class None not in A-E"]
    assert FJ.validate(dict(GOOD, remedy="exclude_infeasible")) == ["remedy exclude_infeasible belongs to class A, not D"]
    assert len(FJ.validate({})) == 4
    assert FJ.validate(dict(GOOD, notes=3)) == ["notes must be a string"] and FJ.validate(dict(GOOD, confidence=True))
    assert FJ.validate({k: v for k, v in GOOD.items() if k != "notes"}) == []
    for k in FJ.CLASSES:                                                              # every class has a remedy that validates
        rem = next(r for r, (c, _) in FJ.REMEDIES.items() if c == k)
        assert FJ.validate(dict(GOOD, **{"class": k}, remedy=rem)) == []


def test_read_verdict_never_raises(tmp_path):
    f = tmp_path / "verdict.json"
    assert FJ.read_verdict(f)[0] == {} and "cannot be parsed" in FJ.read_verdict(f)[1][0]          # no file
    for text in ("{not json", "", "```", "```json\n```", "\xff\xfe"):
        f.write_bytes(text.encode("latin-1"))
        v, err = FJ.read_verdict(f)
        assert v == {} and len(err) == 1 and "cannot be parsed" in err[0], text
    f.write_text("[1, 2]")
    assert FJ.read_verdict(f) == ([1, 2], ["the verdict must be one JSON object, got list"])
    f.write_text("```json\n" + json.dumps(GOOD) + "\n```\n")
    assert FJ.read_verdict(f) == (GOOD, [])
    f.write_text("```" + json.dumps(GOOD) + "```")                                    # a fence without a line break
    assert FJ.read_verdict(f)[1]


def test_verdict_hash_is_of_the_content():
    h = FJ.verdict_sha256(GOOD)
    assert len(h) == 64 and h == FJ.verdict_sha256(dict(reversed(list(GOOD.items()))))
    assert h == FJ.verdict_sha256(FJ.parse_verdict("```json\n" + json.dumps(GOOD, indent=4) + "\n```"))
    for k, new in (("class", "C"), ("remedy", "retry_speed_0.7"), ("confidence", 0.71), ("evidence", ["frames/last.png"]), ("notes", "x")):
        assert FJ.verdict_sha256(dict(GOOD, **{k: new})) != h, k


def test_prompt_names_only_fields_that_exist(tmp_path):
    (tmp_path / "packet.json").write_text(json.dumps(dict(files={}, frames_source="none")))
    t = FJ.render_prompt(tmp_path, tmp_path / "verdict.json")
    assert f"(brief {FJ.BRIEF_VERSION})" in t and isinstance(FJ.BRIEF_VERSION, str) and FJ.BRIEF_VERSION
    assert "This packet has no image" in t and "retry once" not in t and "several cameras" not in t
    assert "lift_max_m below ~0.01 m) -> C" in t and "Choose E rather than guessing" in t


def _judge_dir(tmp_path, verdicts):
    out = tmp_path / "judge"; out.mkdir()
    (out / "judge_index.json").write_text(json.dumps([dict(packet=p, label=None, task_id="T") for p in verdicts]))
    for p, text in verdicts.items():
        (out / p).mkdir()
        if text is not None:
            (out / p / "verdict.json").write_text(text if isinstance(text, str) else json.dumps(text))
    return out


def test_collect_lists_every_verdict_and_exits_1_when_one_is_invalid(tmp_path, capsys):
    J = _script()
    out = _judge_dir(tmp_path, dict(p_good=GOOD, p_list="[]", p_str='"A"', p_null="null", p_cls=dict(GOOD, **{"class": ["D"]}),
                                    p_json="{not json", p_wrong=dict(GOOD, remedy="retry_margin_tight", confidence=1.5), p_none=None))
    rows = {r["packet"]: r for r in J.collect(out, log=False)}
    assert set(rows) == {"p_good", "p_list", "p_str", "p_null", "p_cls", "p_json", "p_wrong"}
    assert [p for p, r in rows.items() if r["valid"]] == ["p_good"]
    assert all(isinstance(r["verdict"], dict) for r in rows.values())                 # the table can be printed for every row
    assert "one JSON object" in rows["p_list"]["errors"][0] and "cannot be parsed" in rows["p_json"]["errors"][0]
    assert not (out / "judge_log.jsonl").exists()
    assert J.main(["collect", "--out", str(out)]) == 1                                # the exit status says a verdict is invalid
    cap = capsys.readouterr()
    assert "6 of 7 verdict(s) invalid" in cap.err and "p_wrong" in cap.err and "p_good" not in cap.err.split("invalid:")[1]
    assert "| p_list |" in cap.out and "(invalid: the verdict must be one JSON object, got list)" in cap.out
    assert "belongs to class B, not D" in cap.out and "confidence 1.5" in cap.out
    assert len((out / "judge_log.jsonl").read_text().splitlines()) == 7


def test_collect_exits_0_when_every_verdict_is_valid(tmp_path, capsys):
    J = _script()
    out = _judge_dir(tmp_path, dict(p1=GOOD, p2={"class": "E", "remedy": "human_review", "confidence": 0.2, "evidence": ["x"]}))
    assert J.main(["collect", "--out", str(out), "--no-log"]) == 0
    cap = capsys.readouterr()
    assert "invalid" not in cap.out and "invalid" not in cap.err and not (out / "judge_log.jsonl").exists()


def test_collect_without_any_verdict_exits_1(tmp_path, capsys):
    J = _script()
    out = _judge_dir(tmp_path, dict(p1=None))
    assert J.main(["collect", "--out", str(out)]) == 1 and "no verdict found" in capsys.readouterr().err
    assert J.main(["collect", "--out", str(tmp_path / "typo")]) == 1 and "no verdict found" in capsys.readouterr().err


def test_confusion_counts_a_verdict_without_a_class():
    t = _script().confusion([dict(truth="C", verdict={}), dict(truth="C", verdict={"class": "C"}), dict(truth="A", verdict={"class": None})])
    assert "| C | 1 | 1 |" in t and "| A | 0 | 1 |" in t
