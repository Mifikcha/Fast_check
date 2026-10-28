"""Stage T1 shared pieces: paths, config, segments, attempts/events logs, rate-limited public GET."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
CONFIG = ROOT / "configs" / "stageT1_frozen.yaml"
RAW, CLEAN = ROOT / "data" / "raw", ROOT / "data" / "clean"
LOGS, REPORTS, RUNS, DOCS = ROOT / "logs", ROOT / "reports", ROOT / "runs" / "stageT1", ROOT / "docs"
ATTEMPTS, EVENTS = LOGS / "attempts.csv", LOGS / "events.jsonl"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config(path: Path = CONFIG) -> tuple[dict[str, Any], dict[str, str]]:
    """(section, hashes); the section hash is over parsed content, so CRLF/LF rewrites do not change it."""
    section = yaml.safe_load(path.read_text(encoding="utf-8"))["stageT1"]
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return section, {"config_path": str(path), "config_file_sha256": sha256_file(path),
                     "section_sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def segment_of(day, cfg: dict[str, Any]) -> str | None:
    d = pd.Timestamp(day).tz_localize(None) if pd.Timestamp(day).tzinfo else pd.Timestamp(day)
    for name, (a, b) in cfg["segments"].items():
        if pd.Timestamp(a) <= d.normalize() <= pd.Timestamp(b):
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


_ev_lock = threading.Lock()


def log_event(kind: str, **info: Any) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with _ev_lock, EVENTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"utc": now_utc(), "kind": kind, **info}, ensure_ascii=False, default=str) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Http:
    """Public GET only, one shared rate limit, exponential backoff with jitter on 429/5xx/network errors."""

    def __init__(self, max_per_s: float = 5.0, retries: int = 8, timeout: float = 60.0) -> None:
        self.interval, self.retries, self.timeout = 1.0 / max_per_s, retries, timeout
        self._next, self._lock, self.requests = 0.0, threading.Lock(), 0

    def _wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        time.sleep(delay)

    def get(self, url: str) -> tuple[bytes, dict[str, str]] | None:
        """(body, headers); None on 404. Raises when a short body does not match Content-Length after retries."""
        backoff = 1.0
        for attempt in range(self.retries + 1):
            self._wait()
            self.requests += 1
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "tsmom-probe/T1"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body, headers = r.read(), {k.lower(): v for k, v in r.headers.items()}
                if "content-length" in headers and int(headers["content-length"]) != len(body):
                    raise ConnectionError(f"size {len(body)} != Content-Length {headers['content-length']}")
                return body, headers
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return None
                if exc.code not in (418, 429, 500, 502, 503, 504):
                    log_event("http_error", url=url, code=exc.code)
                    raise
                err = f"HTTP {exc.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                err = repr(exc)
            log_event("retry", url=url, attempt=attempt, error=err)
            time.sleep(min(backoff, 120.0) * (1 + random.random() * 0.2))
            backoff *= 2
        log_event("gave_up", url=url)
        raise RuntimeError(f"gave up after retries: {url}")


def md(df: pd.DataFrame, index: bool = False, digits: int = 4) -> str:
    """Markdown table without `tabulate` (not in the shared .venv)."""
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.{digits}g}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    return "\n".join(lines + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)])
