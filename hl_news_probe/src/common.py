"""Shared helpers: paths, public HTTP, raw-data manifest."""
import csv, hashlib, json, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "N1_raw_manifest.csv"
HL = "https://api.hyperliquid.xyz/info"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) research-script"


def http(url, body=None, headers=None, tries=4, timeout=60):
    h = {"User-Agent": UA, **(headers or {})}
    data = None
    if body is not None:
        data, h["Content-Type"] = json.dumps(body).encode(), "application/json"
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, h), timeout=timeout) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def info(body):
    return json.loads(http(HL, body))


def save_raw(rel, content: bytes, source):
    """Write raw bytes under data/raw/<rel> and log path, source, size, sha256."""
    p = RAW / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    new = not MANIFEST.exists()
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["utc_fetched", "path", "source", "bytes", "sha256"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), f"data/raw/{rel}", source,
                    len(content), hashlib.sha256(content).hexdigest()])
    return p
