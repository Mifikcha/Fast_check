"""Stage M3 config, freeze and holdout lock (M1 protocol functions with M3 log and code list)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from . import common, protocol
from .common import LOGS, ROOT, HoldoutLocked, sha256_file

# M3 keeps its own attempt/event logs: the M1/M2 logs stay untouched
common.ATTEMPTS, common.EVENTS = LOGS / "attempts_M3.csv", LOGS / "events_M3.jsonl"

CONFIG_M3 = ROOT / "configs" / "stageM3_frozen.yaml"
FREEZE_M3 = LOGS / "freeze_M3.jsonl"
HOLDOUT_M3 = LOGS / "holdout_opened_M3.json"
CODE_M3 = ("src/m3.py", "src/m3_data.py", "src/m3_model.py", "src/m3_run.py", "scripts/run_m3.py")


def load_m3(path: Path = CONFIG_M3) -> tuple[dict[str, Any], dict[str, str]]:
    section = yaml.safe_load(path.read_text(encoding="utf-8"))["stageM3"]
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return section, {"config_path": str(path), "config_file_sha256": sha256_file(path),
                     "section_sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def code_hash() -> str:
    return protocol.code_sha256(files=CODE_M3)


def freeze(hashes: dict[str, str], reason: str) -> dict[str, Any]:
    e = protocol.freeze(hashes, log=FREEZE_M3, code=code_hash(), reason=reason)
    (LOGS / "frozen_hash_M3.txt").write_text(f"{e['section_sha256']}  configs/stageM3_frozen.yaml (section stageM3)\n"
                                             f"{e['code_sha256']}  code {', '.join(CODE_M3)}\n{e['utc']}\n", encoding="utf-8")
    return e


def check(hashes: dict[str, str]) -> dict[str, Any]:
    return protocol.check_frozen(hashes, log=FREEZE_M3, code=code_hash())


def control_guard(day: Any, cfg: dict[str, Any], *, opened: bool = False) -> None:
    """Any data on or after the control start needs the one-time `open-holdout`."""
    if not opened and pd.Timestamp(day) >= pd.Timestamp(cfg["periods"]["control"][0]):
        raise HoldoutLocked(f"{pd.Timestamp(day).date()} is in the M3 control: run open-holdout")


def open_holdout_once() -> None:
    if HOLDOUT_M3.exists():
        raise HoldoutLocked(f"M3 control was already opened: {HOLDOUT_M3.read_text(encoding='utf-8')}")
