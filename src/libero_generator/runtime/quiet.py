"""Console output of the simulation stack, kept off the terminal by default.

`quiet()` is called once at the start of a tool: robosuite and Gym are imported with stderr pointed at the log file,
<workspace>/logs/third_party.log. LG_VERBOSE=1 switches this off.
"""
from __future__ import annotations

import contextlib
import os
import sys
import time
from pathlib import Path

NOISY_IMPORTS = ("robosuite", "gym")              # print warnings to stderr when first imported
_STATE: dict = {}


def verbose() -> bool:
    """LG_VERBOSE set to anything but an empty string or 0: third-party output goes to the terminal, as without this module."""
    return os.environ.get("LG_VERBOSE", "").strip() not in ("", "0")


def log_file() -> Path | None:
    """<workspace>/logs/third_party.log with a header line for this process appended, or None without a workspace
    ($LG_WORKSPACE unset) or when the file cannot be written."""
    ws = os.environ.get("LG_WORKSPACE")
    if not ws:
        return None
    p = Path(ws) / "logs" / "third_party.log"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"== {time.strftime('%Y-%m-%dT%H:%M:%S')} pid {os.getpid()}: {' '.join(sys.argv)}\n")
    except OSError:
        return None
    return p


@contextlib.contextmanager
def stderr_to(path: Path | None):
    """Inside the block the process's stderr (file descriptor 2: Python's and that of C libraries) is appended to `path`
    (None: dropped). `sys.stderr` itself is not replaced, so a stream handler created inside the block writes to the
    terminal again once the block is left."""
    sys.stderr.flush()
    saved = os.dup(2)
    sink = os.open(str(path) if path is not None else os.devnull, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.dup2(sink, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved); os.close(sink)


def quiet() -> Path | None:
    """Keep the import warnings of robosuite / Gym off the terminal (module docstring). Returns the
    log file they go to, or None when they are dropped or LG_VERBOSE is set. A second call does nothing."""
    if "log" in _STATE:
        return _STATE["log"]
    if verbose():
        _STATE["log"] = None
        return None
    log = _STATE["log"] = log_file()
    with stderr_to(log):
        for mod in NOISY_IMPORTS:
            try:
                __import__(mod)
            except Exception:  # noqa: BLE001  (absent on a host without the simulation stack: nothing to silence)
                pass
    return log
