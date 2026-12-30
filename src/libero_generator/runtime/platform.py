"""Platform key for the evaluator-fidelity records.

The compiled-model signature (runtime/fidelity.py) hashes float arrays rounded to 9 digits; the same
BDDL and MuJoCo version compile to bit-different arrays on different machines (an aarch64 machine vs an
x86_64 machine: the signatures differ while masses, nbody, ngeom and the controller agree).
Frozen signatures are therefore keyed by the platform, auto-detected from the environment:

    platform_key() -> "x86_64-py3.10-mujoco3.7.0-numpy1.26.4"

Inputs: CPU architecture (platform.machine()), python major.minor, mujoco and numpy versions. The CPU vendor
and model are NOT in the key (no evidence that they change a compiled array; they are recorded in
platform_record() for diagnosis). The vendored oracle (vendor/libero_cleaner/oracle/episode_oracle.py) computes
the same key with its own copy of this recipe (vendor stays self-contained); tests/test_platform.py checks
that the two agree.
"""
from __future__ import annotations

import platform as _pf
import re
import socket
import sys


def _version(mod: str) -> str:
    try:
        return str(__import__(mod).__version__)
    except Exception:  # noqa: BLE001
        return "none"


def platform_key(machine: str | None = None, py: str | None = None, mujoco: str | None = None, numpy: str | None = None) -> str:
    """'<machine>-py<maj.min>-mujoco<ver>-numpy<ver>' (filename-safe); arguments override detection (tests)."""
    machine = machine or _pf.machine() or "unknown"
    py = py or f"{sys.version_info.major}.{sys.version_info.minor}"
    mujoco = mujoco or _version("mujoco")
    numpy = numpy or _version("numpy")
    key = f"{machine}-py{py}-mujoco{mujoco}-numpy{numpy}"
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith(("model name", "hardware", "cpu model")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return _pf.processor() or "unknown"


def platform_record() -> dict:
    """Human-readable description of this machine (recorded next to each frozen entry; not part of the key)."""
    return dict(key=platform_key(), hostname=socket.gethostname(), machine=_pf.machine(), cpu=cpu_model(),
                os=f"{_pf.system()} {_pf.release()}", libc=" ".join(_pf.libc_ver()).strip(),
                python=_pf.python_version(), mujoco=_version("mujoco"), numpy=_version("numpy"))
