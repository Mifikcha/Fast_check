"""Stage 5 protocol: config freeze and the one-time, logged opening of the holdout period."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .io_utils import sha256_file


STAGE5_RUNS = PROJECT_ROOT / "runs" / "stage5"
FREEZE_LOG = STAGE5_RUNS / "freeze_log.jsonl"
GLOBAL_HOLDOUT_LOG = STAGE5_RUNS / "holdout_log.jsonl"
CODE_FILES = ("src/stage5_archive.py", "src/stage5_signals.py", "src/stage5_hypotheses.py", "src/stage5_flow.py",
              "src/stage5_protocol.py", "src/stage5_report.py", "scripts/run_stage5.py")


class HoldoutLocked(RuntimeError):
    pass


def code_sha256(root: Path = PROJECT_ROOT, files: tuple[str, ...] = CODE_FILES) -> str:
    digest = hashlib.sha256()
    for name in files:
        path = root / name
        digest.update(name.encode())
        digest.update(sha256_file(path).encode() if path.exists() else b"absent")
    return digest.hexdigest()


def _append(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def read_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def freeze(hashes: dict[str, str], *, log: Path = FREEZE_LOG, code: str | None = None) -> dict[str, Any]:
    entry = {"event": "freeze", "utc": datetime.now(timezone.utc).isoformat(),
             "config_file_sha256": hashes["config_file_sha256"], "section_sha256": hashes["section_sha256"],
             "code_sha256": code or code_sha256()}
    _append(log, entry)
    return entry


def open_holdout(run: Path, hashes: dict[str, str], *, freeze_log: Path = FREEZE_LOG,
                 global_log: Path = GLOBAL_HOLDOUT_LOG, code: str | None = None) -> dict[str, Any]:
    """Refuse unless the config equals the last freeze; log every opening (a repeat is a violation)."""
    frozen = read_log(freeze_log)
    if not frozen:
        raise HoldoutLocked("config was never frozen: run freeze-config first")
    last = frozen[-1]
    if last["section_sha256"] != hashes["section_sha256"]:      # parsed content: immune to CRLF/LF rewrites
        raise HoldoutLocked("config changed after the last freeze-config; holdout stays closed")
    code = code or code_sha256()
    previous = read_log(global_log)
    entry = {"event": "open_holdout", "utc": datetime.now(timezone.utc).isoformat(), "run": str(run),
             "config_file_sha256": hashes["config_file_sha256"], "section_sha256": hashes["section_sha256"],
             "code_sha256": code, "frozen_utc": last["utc"], "code_changed_since_freeze": code != last["code_sha256"],
             "opening_number": len(previous) + 1, "protocol_violation": len(previous) > 0}
    _append(global_log, entry)
    _append(Path(run) / "holdout_log.jsonl", entry)
    return entry
