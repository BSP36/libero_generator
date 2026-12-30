"""Shared set-up of the command-line tools: the checkout's src/ and vendor/ on sys.path, and the path convention.

Importing this module puts <checkout>/src and <checkout>/vendor on sys.path, so `python scripts/<tool>.py` works without
PYTHONPATH. Paths stored by the feedback loop are container paths: /work/<x> is <workspace>/<x> on the host and
/work/libero_generator/<x> is <checkout>/<x>; host_path() maps them back (docs/configuration.md).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTAINER_WORKSPACE = Path("/work")
CONTAINER_CHECKOUT = Path("/work/libero_generator")


def _on_path(p: Path) -> bool:
    for q in sys.path:
        try:
            if q and Path(q).resolve() == p:
                return True
        except OSError:
            continue
    return False


for _p in (REPO / "vendor", REPO / "src"):
    if _p.is_dir() and not _on_path(_p.resolve()):
        sys.path.insert(0, str(_p))


def in_container() -> bool:
    """True inside docker/run_sim.sh (this checkout is mounted at /work/libero_generator)."""
    return REPO == CONTAINER_CHECKOUT


def host_path(p) -> str | None:
    """The host path of a container path under /work, or None when it cannot be told (not under /work, or the host directories
    were not passed in)."""
    p = Path(p)
    for root, var in ((CONTAINER_CHECKOUT, "LG_HOST_CHECKOUT"), (CONTAINER_WORKSPACE, "LG_HOST_WORKSPACE")):
        base = os.environ.get(var)
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        return str(Path(base) / rel) if base else None
    return None


class OutputPathError(ValueError):
    """An output path that would not be kept: inside the container, on the container's own filesystem or a temporary one."""


def _mount_of(p: Path) -> tuple[str, str]:
    """(mount point, filesystem type) of the mount that holds `p`, from /proc/self/mountinfo; ("/", "") when it cannot be read."""
    best = ("/", "")
    try:
        for line in open("/proc/self/mountinfo"):
            left, _, right = line.partition(" - ")
            mp = left.split()[4].replace("\\040", " "); fs = right.split()[0]
            if (str(p) == mp or str(p).startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best[0]):
                best = (mp, fs)
    except (OSError, IndexError):
        pass
    return best


def output_path(p, flag: str = "--out") -> Path:
    """The directory a tool writes to, checked inside docker/run_sim.sh, where only the mounted directories are kept: /work
    (the workspace) and what the caller mounted. A host path under the workspace or the checkout is mapped to its place under
    /work. A path on the container's own filesystem or on a temporary one (/tmp) raises OutputPathError: the run would end
    normally and the files would be gone with the container, or the directory could not be made. Outside the container, and
    with LG_ALLOW_CONTAINER_OUT=1 (the tests), the path is returned unchanged."""
    p = Path(p)
    if not in_container() or not p.is_absolute() or os.environ.get("LG_ALLOW_CONTAINER_OUT") == "1":
        return p
    q = Path(os.path.normpath(p))
    for root, var in ((CONTAINER_WORKSPACE, "LG_HOST_WORKSPACE"), (CONTAINER_CHECKOUT, "LG_HOST_CHECKOUT")):
        base = os.environ.get(var)
        if base and (str(q) == base or str(q).startswith(base.rstrip("/") + "/")) and not q.exists():
            return root / q.relative_to(base)          # a host path of a mounted directory: its place in the container
    anc = q
    while not anc.exists() and anc != anc.parent:
        anc = anc.parent
    mp, fs = _mount_of(anc.resolve())
    if mp != "/" and fs != "tmpfs":
        return q
    ws = os.environ.get("LG_HOST_WORKSPACE")
    raise OutputPathError(f"{flag} {p}: inside docker/run_sim.sh this path is on "
                          + ("a temporary filesystem" if fs == "tmpfs" else "the container's own filesystem")
                          + ", so nothing written there would be kept. Give a path under /work"
                          + (f" (/work/<x> is {ws}/<x> on the host)" if ws else " (/work/<x> is <workspace>/<x> on the host)")
                          + ", or a relative path, which is taken under /work")


def path_note() -> str:
    """One paragraph that tells a reader on the host where the container paths of a written file are."""
    ws, co = os.environ.get("LG_HOST_WORKSPACE"), os.environ.get("LG_HOST_CHECKOUT")
    return ("Paths are container paths (docker/run_sim.sh): `/work/libero_generator/<x>` is "
            + (f"`{co}/<x>`" if co else "`<checkout>/<x>`") + " on the host, every other `/work/<x>` is "
            + (f"`{ws}/<x>`" if ws else "`<workspace>/<x>` (the workspace is $LG_WORKSPACE, default `<checkout>/workspace`)")
            + " on the host.")


def warn_outside_container(tool: str) -> None:
    """The feedback loop stores container paths; a stage run on the host stores host paths that the next stage cannot open."""
    if not in_container():
        print(f"note: run {tool} through docker/run_sim.sh (paths under /work); host paths cannot be used by "
              f"apply_remedies.py.", file=sys.stderr, flush=True)
