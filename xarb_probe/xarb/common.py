"""Paths, frozen config, holdout lock, attempts log, Tardis download with MD5 check, disk rule (Stage X1)."""

from __future__ import annotations

import csv
import hashlib
import http.client
import json
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "stageX1_frozen.yaml"
RAW, DERIVED, LOGS, REPORTS = ROOT / "data" / "raw", ROOT / "data" / "derived", ROOT / "logs", ROOT / "reports"
FREEZE = LOGS / "frozen_hash.txt"
HOLDOUT_LOG = LOGS / "holdout_opened.log"
ATTEMPTS = LOGS / "attempts.csv"
MANIFEST = ROOT / "data" / "raw_manifest.csv"
DELETED = ROOT / "data" / "deleted_log.csv"
DS = "https://datasets.tardis.dev/v1/{v}/{t}/{y}/{m}/{d}/{s}.csv.gz"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_config(path: Path = CONFIG) -> tuple[dict[str, Any], str]:
    """(section, sha256 of the parsed section + symbol table bytes with LF) — line-ending rewrites do not change it."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["stageX1"]
    for k in ("days", "depth"):                       # YAML reads 2023-01-01 as a date; keep ISO strings
        for seg, v in cfg[k].items():
            if isinstance(v, list):
                cfg[k][seg] = [str(x) for x in v]
    sym = (ROOT / cfg["symbols_table"]).read_bytes().replace(b"\r\n", b"\n")
    canon = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode() + sym
    return cfg, hashlib.sha256(canon).hexdigest()


def check_frozen() -> tuple[dict[str, Any], str]:
    """Config must match the last frozen hash; a change needs `run_x1.py freeze --reason ...` (logged)."""
    cfg, h = load_config()
    if not FREEZE.exists():
        raise RuntimeError("config is not frozen: run `run_x1.py freeze --reason ...`")
    last = FREEZE.read_text(encoding="utf-8").strip().splitlines()[-1].split("\t")[1]
    if last != h:
        raise RuntimeError(f"config changed after freeze ({last[:12]} -> {h[:12]}): refreeze with a reason")
    return cfg, h


def freeze(reason: str) -> str:
    _, h = load_config()
    LOGS.mkdir(parents=True, exist_ok=True)
    with FREEZE.open("a", encoding="utf-8") as fh:
        fh.write(f"{now_utc()}\t{h}\t{reason}\n")
    return h


def holdout_open() -> bool:
    return HOLDOUT_LOG.exists() and HOLDOUT_LOG.read_text(encoding="utf-8").strip() != ""


def days(cfg: dict[str, Any], segment: str) -> list[str]:
    """Dates (YYYY-MM-DD) of a segment; the holdout is refused until open-holdout ran."""
    if segment == "holdout" and not holdout_open():
        raise PermissionError("holdout is closed: run `run_x1.py open-holdout` first")
    return list(cfg["days"][segment])


def log_attempt(step: str, what: str, period: str, result: str) -> None:
    new = not ATTEMPTS.exists()
    LOGS.mkdir(parents=True, exist_ok=True)
    with ATTEMPTS.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "step", "what", "period", "result"])
        w.writerow([now_utc(), step, what, period, result])


def _append(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / 1e9


def raw_path(day: str, venue: str, dtype: str, symbol: str) -> Path:
    return RAW / day / dtype / f"{venue}__{symbol.replace('/', '-').replace(':', '-')}.csv.gz"


def fetch(day: str, venue: str, dtype: str, symbol: str) -> Path | None:
    """Download one Tardis free-day file (resumable: an existing verified file is kept). None if the venue has no file."""
    p = raw_path(day, venue, dtype, symbol)
    if p.exists():
        return p
    y, m, d = day.split("-")
    url = DS.format(v=venue, t=dtype, y=y, m=m, d=d, s=symbol.upper().replace("/", "-").replace(":", "-"))
    req = urllib.request.Request(url, headers={"User-Agent": "xarb-probe/X1"})
    for i in range(12):                              # ~15 min of retries: transient outages must not stop the run
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                body, md5 = r.read(), (r.headers.get("x-md5") or "").strip('"')
            break
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 404):
                return None
            wait = int(e.headers.get("Retry-After") or 0)
            print(f"retry {i} {url}: HTTP {e.code}, Retry-After {wait} s", flush=True)
            if e.code == 429 and wait > 120:               # daily free quota used up: wait for the window, not a retry
                time.sleep(min(wait, 86_400) + 60)
                continue
            time.sleep(min(2 ** i, 120))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as e:
            print(f"retry {i} {url}: {e!r}", flush=True)
            time.sleep(min(2 ** i, 120))
    else:
        raise RuntimeError(f"download failed: {url}")
    got = hashlib.md5(body).hexdigest()
    if md5 and md5 != got:
        raise RuntimeError(f"md5 mismatch {url}: {md5} != {got}")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.replace(p)
    _append(MANIFEST, {"utc": now_utc(), "path": str(p.relative_to(ROOT)), "bytes": len(body), "md5": got,
                       "md5_checked": bool(md5), "url": url})
    return p


def ensure_space(reserve_gb: float, need_gb: float) -> None:
    """Disk rule: free >= reserve + need, else delete the largest processed and verified raw day of this stage only."""
    while free_gb() < reserve_gb + need_gb:
        done = [d for d in RAW.iterdir() if d.is_dir() and (DERIVED / d.name / "DONE").exists()] if RAW.exists() else []
        if not done:
            raise RuntimeError(f"disk: {free_gb():.1f} GB free, nothing processed left to delete in data/raw: ask the owner")
        big = max(done, key=lambda d: sum(f.stat().st_size for f in d.rglob("*") if f.is_file()))
        for f in sorted(big.rglob("*.csv.gz")):
            size, h = f.stat().st_size, hashlib.md5(f.read_bytes()).hexdigest()
            f.unlink()
            _append(DELETED, {"utc": now_utc(), "path": str(f.relative_to(ROOT)), "bytes": size, "md5": h,
                              "redownload": "Tardis free day, same URL as in raw_manifest.csv"})
        shutil.rmtree(big)
