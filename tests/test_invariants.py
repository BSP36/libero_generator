"""Evaluator-fidelity invariants checked on the source.

These patterns give data that differs from the evaluator (a recorded MJCF has 2-8x heavier objects; a preset
gripper ramp; replay loops outside the oracle). Generation must stay inside EpisodeOracle's episode loop with the evaluator's
own compiled model. A line may opt out only with the marker `# fidelity-ok` (diagnostic code)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [p for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))]
FORBIDDEN = {
    "recorded / external model loading": r"reset_from_xml_string|from_xml_string|from_xml_path|MjModel\.from_xml|\bmodel_file\b",
    "writing physics parameters": r"\b(body_(mass|inertia|ipos|iquat)|geom_(friction|size|solref|solimp|margin)|dof_(damping|armature))\s*\[[^\]]*\]\s*=(?!=)",
    "building an env outside EpisodeOracle": r"OffScreenRenderEnv\(|ControlEnv\(|get_libero_env\(|TASK_MAPPING\[",
    "stepping the simulation outside the oracle loop": r"\benv\.step\(|\bsim\.step\(|mj_step\(|\bsim\.forward\(",
    "setting the simulator state": r"set_state_from_flattened|\bsim\.set_state\(",
    "presetting the gripper ramp": r"current_action\s*=(?!=)",
    "reseeding numpy's global RNG (fixture draws)": r"np\.random\.seed\(",
}


def test_no_forbidden_patterns():
    hits = []
    for p in FILES:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if "# fidelity-ok" in line or line.lstrip().startswith("#"):
                continue
            for why, pat in FORBIDDEN.items():
                if re.search(pat, line):
                    hits.append(f"{p.relative_to(ROOT)}:{i}: {why}: {line.strip()}")
    assert not hits, "evaluator-fidelity violations:\n" + "\n".join(hits)


def test_frozen_models_exist():
    import json
    d = json.loads((ROOT / "ops/evaluator_models.json").read_text())
    assert d and all(v["control_freq"] == 20.0 and len(v["sha256"]) == 64 for v in d.values())
