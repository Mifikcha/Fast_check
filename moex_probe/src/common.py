"""Stage M1 shared pieces: paths, config, holdout guard, logs, rate-limited public GET (same pattern as tsmom_probe)."""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
import random
import ssl
import sys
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
CONFIG = ROOT / "configs" / "stageM1_frozen.yaml"
RAW, CLEAN = ROOT / "data" / "raw", ROOT / "data" / "clean"
LOGS, REPORTS, RUNS, DOCS = ROOT / "logs", ROOT / "reports", ROOT / "runs" / "stageM1", ROOT / "docs"
ATTEMPTS, EVENTS = LOGS / "attempts.csv", LOGS / "events.jsonl"


class HoldoutLocked(RuntimeError):
    pass


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config(path: Path = CONFIG) -> tuple[dict[str, Any], dict[str, str]]:
    """(section, hashes); the section hash is over parsed content, so CRLF/LF rewrites do not change it."""
    section = yaml.safe_load(path.read_text(encoding="utf-8"))["stageM1"]
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return section, {"config_path": str(path), "config_file_sha256": sha256_file(path),
                     "section_sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def research_end(cfg: dict[str, Any]) -> pd.Timestamp:
    return pd.Timestamp(cfg["periods"]["research"][1])


def guard(day: Any, cfg: dict[str, Any]) -> pd.Timestamp:
    """Every date that reaches a loader passes here: the M2 holdout cannot be read in M1."""
    d = pd.Timestamp(day).normalize()
    if d >= pd.Timestamp(cfg["periods"]["holdout_start"]):
        raise HoldoutLocked(f"{d.date()} is in the M2 holdout (from {cfg['periods']['holdout_start']})")
    return d


def half_of(ts: pd.Series | pd.DatetimeIndex, cfg: dict[str, Any]):
    import numpy as np
    return np.where(pd.DatetimeIndex(ts) < pd.Timestamp(cfg["periods"]["halves_split"]), "H1", "H2")


def log_attempt(step: str, what: str, result: str) -> None:
    new = not ATTEMPTS.exists()
    LOGS.mkdir(parents=True, exist_ok=True)
    with ATTEMPTS.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "step", "what", "result"])
        w.writerow([now_utc(), step, what, result])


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


def write_raw(path: Path, url: str, body: bytes) -> None:
    """Immutable raw response: gzip JSON {url, fetched_utc, body}; never overwritten."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump({"url": url, "fetched_utc": now_utc(), "bytes": len(body), "body": body.decode("utf-8")}, fh)
    tmp.replace(path)


def read_raw(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _moex_context(cfg: dict[str, Any] | None) -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    for f in (cfg or load_config()[0])["fetch"]["ca_files"]:
        ctx.load_verify_locations(ROOT / f)
    return ctx


class Http:
    """Public GET only, one shared rate limit, exponential backoff with jitter on 429/5xx/network errors.

    moex.com hosts other than iss.moex.com use the Russian Trusted Root CA (pinned files, this process only)."""

    def __init__(self, max_per_s: float = 5.0, retries: int = 8, timeout: float = 60.0, cfg: dict | None = None) -> None:
        self.interval, self.retries, self.timeout = 1.0 / max_per_s, retries, timeout
        self._next, self._lock, self.requests = 0.0, threading.Lock(), 0
        self._cfg = cfg

    def _wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        time.sleep(delay)

    def get(self, url: str) -> bytes | None:
        """Body; None on 404. Raises when the body does not match Content-Length after retries."""
        host = urllib.parse.urlparse(url).hostname or ""
        ctx = _moex_context(self._cfg) if host.endswith("moex.com") and host != "iss.moex.com" else None
        backoff = 1.0
        for attempt in range(self.retries + 1):
            self._wait()
            self.requests += 1
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "moex-probe/M1"})
                with urllib.request.urlopen(req, timeout=self.timeout, context=ctx) as r:
                    body, length = r.read(), r.headers.get("Content-Length")
                if length is not None and int(length) != len(body):
                    raise ConnectionError(f"size {len(body)} != Content-Length {length}")
                return body
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return None
                if exc.code not in (429, 500, 502, 503, 504):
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


def stage_module(project: str, name: str):
    """Import `<project>/src/<name>.py` under a private package name (both projects call their package `src`)."""
    pkg = f"_{project}_src"
    if pkg not in sys.modules:
        spec = importlib.util.spec_from_file_location(pkg, REPO / project / "src" / "__init__.py",
                                                      submodule_search_locations=[str(REPO / project / "src")])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module(f"{pkg}.{name}")


def md(df: pd.DataFrame, digits: int = 4) -> str:
    """Markdown table without `tabulate`."""
    fmt = lambda v: f"{v:.{digits}g}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)])
