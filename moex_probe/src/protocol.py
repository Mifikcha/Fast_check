"""Freeze log and the M2 holdout lock (same idea as vrp_probe/src/protocol.py).

M1 is descriptive: every calculation requires the current config section and code to match the last freeze.
`open-holdout` is closed in M1: the period from 2026-08-01 is reserved for the pre-registered M2 test.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .common import LOGS, ROOT, HoldoutLocked, now_utc

FREEZE_LOG = LOGS / "freeze_M1.jsonl"
CODE_FILES = tuple(f"src/{n}.py" for n in ("common", "protocol", "sources", "iss", "cbr", "sessions", "costs", "quality",
                                           "ceiling", "book", "carry", "compare", "report")) + ("scripts/run_m1.py",)


def code_sha256(root: Path = ROOT, files: tuple[str, ...] = CODE_FILES) -> str:
    digest = hashlib.sha256()
    for name in files:
        path = root / name
        digest.update(name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") if path.exists() else b"absent")
    return digest.hexdigest()


def read_log(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def freeze(hashes: dict[str, str], *, log: Path = FREEZE_LOG, code: str | None = None, reason: str = "") -> dict[str, Any]:
    """Append a freeze. A later freeze with a different config section is logged as a config change."""
    previous = read_log(log)
    entry = {"event": "freeze", "utc": now_utc(), "config_file_sha256": hashes["config_file_sha256"],
             "section_sha256": hashes["section_sha256"], "code_sha256": code or code_sha256(), "reason": reason,
             "config_changed": bool(previous) and previous[-1]["section_sha256"] != hashes["section_sha256"]}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return entry


def check_frozen(hashes: dict[str, str], *, log: Path = FREEZE_LOG, code: str | None = None) -> dict[str, Any]:
    frozen = read_log(log)
    if not frozen:
        raise HoldoutLocked("config was never frozen: run freeze first")
    last = frozen[-1]
    if last["section_sha256"] != hashes["section_sha256"]:
        raise HoldoutLocked("config changed after the last freeze")
    if last["code_sha256"] != (code or code_sha256()):
        raise HoldoutLocked("code changed after the last freeze")
    return last


def open_holdout() -> None:
    raise HoldoutLocked("the 2026-08-01+ holdout is reserved for Stage M2 and cannot be opened in M1")
