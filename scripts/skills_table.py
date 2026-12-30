"""The skill catalog table of docs/skills.md, generated from the skills' META (between the CATALOG markers). Host; the
checkout's src/ is put on sys.path.

    python scripts/skills_table.py            # rewrite the table in docs/skills.md (the file is written only when it changes)
    python scripts/skills_table.py --check    # compare only: exit 1 when docs/skills.md is not up to date, write nothing
"""
import argparse
import re
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/: the shared helper _repo
import _repo  # noqa: E402,F401  (src/ and vendor/ on sys.path)

MARK = re.compile(r"(<!-- CATALOG:BEGIN -->\n).*?(<!-- CATALOG:END -->)", re.S)


def row(cells):
    return "| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in cells) + " |"


def table() -> str:
    from libero_generator.primitives import REGISTRY
    from libero_generator.skills import CATALOG
    from libero_generator.skills.grasp_targets import TARGETS
    out = ["### Primitives (groupings of skills)", "", row(["primitive", "chain"]), row(["---"] * 2)]
    for name, (cls, _) in REGISTRY.items():
        out.append(row([f"`{name}`", cls.CHAIN]))
    out += ["", "### Skills", "", row(["skill", "does", "applies", "used by"]), row(["---"] * 4)]
    for name, cls in sorted(CATALOG.items()):
        m = cls.META
        out.append(row([f"`{name}`", m["does"], m["applies"], ", ".join(m["used_by"])]))
    out += ["", "### Grasp targets (planners used by approach_pick; not skills)", "", row(["target", "does", "incidence"]), row(["---"] * 3)]
    for name, t in TARGETS.items():
        out.append(row([f"`{name}`", t["does"], t["incidence"]]))
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Regenerate (or with --check only compare) the skill catalog table of docs/skills.md.")
    ap.add_argument("--check", action="store_true", help="compare only: exit 1 when the table in the file differs, write nothing")
    ap.add_argument("--file", default=str(Path(__file__).resolve().parents[1] / "docs" / "skills.md"), help="the markdown file (default docs/skills.md)")
    a = ap.parse_args(argv)
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("skills_table.py: numpy is not installed; install it, or run the tool in the simulation image: "
              "docker/run_sim.sh python scripts/skills_table.py ...", file=sys.stderr)
        return 2
    p = Path(a.file); s = p.read_text()
    if not MARK.search(s):
        print(f"{p}: no CATALOG:BEGIN / CATALOG:END markers", file=sys.stderr); return 2
    new = MARK.sub(lambda m: m.group(1) + table() + m.group(2), s)
    if new == s:
        print("up to date", p); return 0
    if a.check:
        print(f"{p}: the catalog table is not up to date; run `python scripts/skills_table.py`", file=sys.stderr); return 1
    p.write_text(new); print("updated", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
