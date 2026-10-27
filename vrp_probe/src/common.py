"""Stage V1 shared pieces: paths, config, segments, attempts/events logs, rate-limited public GET, immutable raw files."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
CONFIG = ROOT / "configs" / "stageV1_frozen.yaml"
RAW, CLEAN = ROOT / "data" / "raw", ROOT / "data" / "clean"
LOGS, REPORTS, RUNS, DOCS = ROOT / "logs", ROOT / "reports", ROOT / "runs" / "stageV1", ROOT / "docs"
ATTEMPTS, EVENTS = LOGS / "attempts.csv", LOGS / "events.jsonl"
F1 = REPO / "funding_carry_probe"          # read only


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config(path: Path = CONFIG) -> tuple[dict[str, Any], dict[str, str]]:
    """(section, hashes); the section hash is over parsed content, so CRLF/LF rewrites do not change it."""
    section = yaml.safe_load(path.read_text(encoding="utf-8"))["stageV1"]
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return section, {"config_path": str(path), "config_file_sha256": sha256_file(path),
                     "section_sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def segment_of(friday: pd.Timestamp, cfg: dict[str, Any]) -> str | None:
    d = pd.Timestamp(friday).tz_localize(None).normalize() if pd.Timestamp(friday).tzinfo else pd.Timestamp(friday).normalize()
    for name, (a, b) in cfg["segments"].items():
        if pd.Timestamp(a) <= d <= pd.Timestamp(b):
            return name
    return None


def log_attempt(step: str, what: str, period: str, result: str) -> None:
    new = not ATTEMPTS.exists()
    LOGS.mkdir(parents=True, exist_ok=True)
    with ATTEMPTS.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "step", "what", "period", "result"])
        w.writerow([now_utc(), step, what, period, result])


def log_event(kind: str, **info: Any) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with EVENTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"utc": now_utc(), "kind": kind, **info}, ensure_ascii=False, default=str) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Rest:
    """Public GET only, one shared rate limit, exponential backoff with jitter on 429/5xx/network errors."""

    def __init__(self, max_per_s: float = 5.0, retries: int = 8, timeout: float = 30.0) -> None:
        self.interval, self.retries, self.timeout = 1.0 / max_per_s, retries, timeout
        self._next, self._lock, self.requests = 0.0, threading.Lock(), 0

    def _wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        time.sleep(delay)

    def get(self, url: str, params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Returns (raw record with url/params/time/body, parsed JSON). Raises on a non-retryable answer."""
        full = f"{url}?{urllib.parse.urlencode(params)}"
        backoff = 1.0
        for attempt in range(self.retries + 1):
            self._wait()
            self.requests += 1
            try:
                req = urllib.request.Request(full, headers={"User-Agent": "vrp-probe/V1"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = r.read().decode()
                parsed = json.loads(body)
                if parsed.get("retCode") in (10006, 10016, 10429):          # Bybit "busy" codes
                    raise ConnectionError(f"bybit busy {parsed.get('retCode')}")
                return {"url": url, "params": params, "received_utc": now_utc(), "body": body}, parsed
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504):
                    log_event("http_error", url=full, code=exc.code)
                    raise
                err = f"HTTP {exc.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
                err = repr(exc)
            log_event("retry", url=full, attempt=attempt, error=err)
            time.sleep(min(backoff, 120.0) * (1 + random.random() * 0.2))
            backoff *= 2
        log_event("gave_up", url=full)
        raise RuntimeError(f"gave up after retries: {full}")


def write_once(path: Path, records: list[dict[str, Any]]) -> None:
    """Raw API answers as .jsonl.gz, written atomically and never overwritten."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_raw(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def md(df: pd.DataFrame, index: bool = False, digits: int = 4) -> str:
    """Markdown table without `tabulate` (not in the shared .venv)."""
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.{digits}g}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    return "\n".join(lines + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)])
