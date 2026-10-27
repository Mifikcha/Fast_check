"""Freeze and one-time openings, same behaviour as microstructure_alpha_probe/src/stage5_protocol.py with V1 paths.

Stricter than Stage 5: open-holdout refuses when the code changed since the last freeze (not only the config).
After the first P&L (logs/pnl_started.json) the config section can no longer change; a code fix may be re-frozen
(logged with after_pnl=true) only while the holdout is closed. `open-reserve` is closed in step A.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .common import LOGS, ROOT

FREEZE_LOG = LOGS / "freeze_V1.jsonl"
HOLDOUT_LOG = LOGS / "holdout_V1.jsonl"
FROZEN_TXT = LOGS / "frozen_hash_V1.txt"
PNL_STARTED = LOGS / "pnl_started.json"
CODE_FILES = tuple(f"src/{n}.py" for n in ("common", "protocol", "deribit", "bybit_hist", "bybit_archive", "clean", "black76",
                                           "smile", "costs", "backtest", "metrics", "bybit_spreads", "pipeline")) \
    + ("scripts/run_v1.py",)


class HoldoutLocked(RuntimeError):
    pass


def code_sha256(root: Path = ROOT, files: tuple[str, ...] = CODE_FILES) -> str:
    digest = hashlib.sha256()
    for name in files:
        path = root / name
        digest.update(name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") if path.exists() else b"absent")
    return digest.hexdigest()


def _append(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def read_log(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def freeze(hashes: dict[str, str], *, log: Path = FREEZE_LOG, started: Path = PNL_STARTED, code: str | None = None,
           txt: Path | None = FROZEN_TXT, holdout_log: Path = HOLDOUT_LOG) -> dict[str, Any]:
    if holdout_open(holdout_log):
        raise HoldoutLocked("holdout already opened: nothing can be re-frozen")
    after = started.exists()
    if after and json.loads(started.read_text(encoding="utf-8"))["section_sha256"] != hashes["section_sha256"]:
        raise HoldoutLocked(f"P&L already computed ({started.name}): a config change needs a new config version")
    entry = {"event": "freeze", "utc": _utc(), "config_file_sha256": hashes["config_file_sha256"],
             "section_sha256": hashes["section_sha256"], "code_sha256": code or code_sha256(), "after_pnl": after}
    _append(log, entry)
    if txt is not None:
        txt.write_text("\n".join(f"{k}: {v}" for k, v in entry.items()) + "\n", encoding="utf-8")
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


def mark_pnl_started(hashes: dict[str, str], what: str, *, started: Path = PNL_STARTED, log: Path = FREEZE_LOG,
                     code: str | None = None) -> None:
    check_frozen(hashes, log=log, code=code)
    if not started.exists():
        started.write_text(json.dumps({"utc": _utc(), "first": what, "section_sha256": hashes["section_sha256"]}), encoding="utf-8")


def _open(kind: str, run: Path, hashes: dict[str, str], freeze_log: Path, global_log: Path, code: str | None) -> dict[str, Any]:
    last = check_frozen(hashes, log=freeze_log, code=code)
    previous = [e for e in read_log(global_log) if e["event"] == kind]
    entry = {"event": kind, "utc": _utc(), "run": str(run), "config_file_sha256": hashes["config_file_sha256"],
             "section_sha256": hashes["section_sha256"], "code_sha256": last["code_sha256"], "frozen_utc": last["utc"],
             "opening_number": len(previous) + 1, "protocol_violation": len(previous) > 0}
    _append(global_log, entry)
    _append(Path(run) / "holdout_V1.jsonl", entry)
    return entry


def open_holdout(run: Path, hashes: dict[str, str], *, freeze_log: Path = FREEZE_LOG, global_log: Path = HOLDOUT_LOG,
                 code: str | None = None) -> dict[str, Any]:
    return _open("open_holdout", run, hashes, freeze_log, global_log, code)


def holdout_open(global_log: Path = HOLDOUT_LOG) -> bool:
    return any(e["event"] == "open_holdout" for e in read_log(global_log))


def open_reserve() -> None:
    raise HoldoutLocked("reserve B is closed in step A: it opens only in step B (after GO and the user's confirmation)")
