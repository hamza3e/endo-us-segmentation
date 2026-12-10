"""Protocol lock: training and inference refuse to run if PROTOCOL.md differs from the sha256 in PROTOCOL.lock.

`python -m eus.protocol freeze` writes the lock; `python -m eus.protocol check` verifies it.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_lock(root: Path = ROOT) -> str:
    proto, lock = root / "PROTOCOL.md", root / "PROTOCOL.lock"
    if not lock.exists():
        raise RuntimeError("PROTOCOL.lock missing: freeze the protocol before running")
    want = lock.read_text().split()[0]
    got = sha256(proto)
    if got != want:
        raise RuntimeError(f"PROTOCOL.md changed after freezing (lock {want[:12]}, file {got[:12]})")
    return got


def freeze(root: Path = ROOT) -> str:
    h = sha256(root / "PROTOCOL.md")
    (root / "PROTOCOL.lock").write_text(f"{h}  PROTOCOL.md\n")
    return h


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    print(freeze() if cmd == "freeze" else check_lock())
