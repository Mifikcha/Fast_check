"""Bybit official history-data archive for options (BTC/ETH): ob25 order book ZIPs, trades, option mark klines.

Download is immutable (sidecar JSON with URL, time, sha256), as in Stage 5 `stage5_archive.fetch`. The order book is
replayed from snapshot + delta per option symbol and sampled: top of book every `book_sample_s`, depth inside
1x/2x/3x half-spread every `depth_sample_s`. Unzipped text is streamed and never stored.
"""

from __future__ import annotations

import io
import json
import shutil
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import CLEAN, RAW, log_event, now_utc, sha256_file

ARCH = RAW / "bybit_archive"


def fetch(url: str, dest: Path, min_free_gb: float) -> Path | None:
    """Download once; None when the archive has no such file (403/404 remembered in a marker)."""
    meta, missing = dest.with_name(dest.name + ".json"), dest.with_name(dest.name + ".missing.json")
    if dest.exists() and meta.exists():
        return dest
    if missing.exists():
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < min_free_gb * 1e9:
        raise RuntimeError(f"free disk below {min_free_gb} GB, refusing {url}")
    tmp = dest.with_name(dest.name + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "vrp-probe/V1"})
        with urllib.request.urlopen(req, timeout=300) as r, tmp.open("wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
            expected = int(r.headers.get("Content-Length", -1))
        if expected >= 0 and tmp.stat().st_size != expected:      # a dropped connection can end the stream silently
            tmp.unlink()
            raise ConnectionError(f"truncated download {url}: expected {expected} bytes")
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        if exc.code in (403, 404):
            missing.write_text(json.dumps({"url": url, "http_status": exc.code, "checked_utc": now_utc()}), encoding="utf-8")
            return None
        raise
    tmp.replace(dest)
    meta.write_text(json.dumps({"url": url, "fetched_utc": now_utc(), "bytes": dest.stat().st_size,
                                "sha256": sha256_file(dest)}), encoding="utf-8")
    return dest


def archive_days(cfg: dict[str, Any]) -> list[str]:
    a = cfg["data"]["archive"]
    last = date.fromisoformat(a["recent_last_day"])
    days = {last - timedelta(n) for n in range(a["recent_days"])}
    d = date.fromisoformat(a["first_day"])
    while d <= last:                                  # first Friday of each covered month
        m = d.replace(day=1)
        fri = m + timedelta((4 - m.weekday()) % 7)
        if fri < date.fromisoformat(a["first_day"]):
            fri += timedelta(7)
        if fri <= last:
            days.add(fri)
        d = (m + timedelta(32)).replace(day=1)
    return sorted(x.isoformat() for x in days)


def download(cfg: dict[str, Any], log=print) -> None:
    a = cfg["data"]["archive"]
    jobs = [(kind, coin, day) for day in archive_days(cfg) for coin in cfg["assets"] for kind in ("trades", "mark_kline", "orderbook")]
    with ThreadPoolExecutor(3) as pool:
        futs = {pool.submit(fetch, a[k].format(coin=c, day=d), ARCH / k / c / Path(a[k].format(coin=c, day=d)).name,
                            a["min_free_disk_gb"]): (k, c, d) for k, c, d in jobs}
        for f in as_completed(futs):
            try:
                log(f"{now_utc()} archive {futs[f]} -> {'ok' if f.result() else 'missing'}")
            except Exception as exc:
                log_event("archive_failed", job=str(futs[f]), error=repr(exc))
                log(f"archive FAILED {futs[f]}: {exc!r}")


# --------------------------------------------------------------------------- order book replay

def _depth(levels: dict[float, float], limit: float, side: int) -> float:
    return sum(s for p, s in levels.items() if (p <= limit if side > 0 else p >= limit))


def wanted_symbols(mark_zip: Path, day: str, max_dte: float = 30, delta_range=(0.03, 0.65)) -> set[str]:
    """Instruments worth replaying: expiry within max_dte days and |delta| inside delta_range at some minute of the day."""
    mk = pd.read_csv(mark_zip, usecols=["instrument_name", "delta"])
    d = mk.groupby("instrument_name")["delta"].agg(lambda x: x.abs().min()).rename("lo").to_frame()
    d["hi"] = mk.groupby("instrument_name")["delta"].agg(lambda x: x.abs().max())
    exp = pd.to_datetime(d.index.str.split("-").str[1], format="%d%b%y")
    dte = (exp - pd.Timestamp(day)).days
    keep = (dte <= max_dte) & (d["hi"] >= delta_range[0]) & (d["lo"] <= delta_range[1])
    return set(d.index[keep])


def replay(zip_path: Path, book_s: int, depth_s: int, symbols: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """One coin/day; each instrument is a separate member of the ZIP. Book state is sampled on a fixed time grid
    (every book_s / depth_s seconds from 00:00 to 24:00 UTC): the state just before the first message past each grid
    point. One-sided books are kept (NaN side) to measure "no two-sided quote". A delta whose `u` is not previous
    u + 1 invalidates the book until the next snapshot; invalid or crossed books are not sampled."""
    top, depth = [], []
    n = {"members": 0, "lines": 0, "snapshots": 0, "gaps": 0, "crossed_samples": 0}
    day0 = int(pd.Timestamp(zip_path.name[:10], tz="UTC").value // 10**6)
    end = day0 + 86_400_000
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            sym = info.filename.split("_", 1)[1].rsplit(".", 1)[0]
            if symbols is not None and sym not in symbols:
                continue
            n["members"] += 1
            bids: dict[float, float] = {}
            asks: dict[float, float] = {}
            valid, last_u = False, None
            nt, nd = day0, day0

            def sample(t: int) -> None:
                nonlocal nd
                if not valid:
                    return
                bb, ba = (max(bids) if bids else np.nan), (min(asks) if asks else np.nan)
                if bb >= ba:
                    n["crossed_samples"] += 1
                    return
                top.append((t, sym, bb, bids.get(bb, 0.0), ba, asks.get(ba, 0.0)))
                if t >= nd and bids and asks:
                    mid, hs = (bb + ba) / 2, (ba - bb) / 2
                    row = [t, sym, bb, ba]
                    for k in (1, 2, 3):
                        row += [_depth(asks, mid + k * hs, 1), _depth(bids, mid - k * hs, -1)]
                    depth.append(tuple(row))

            with zf.open(info) as raw:
                for line in io.TextIOWrapper(raw, encoding="utf-8"):
                    if not line.strip():
                        continue
                    n["lines"] += 1
                    m = json.loads(line)
                    ts, d = int(m["ts"]), m["data"]
                    while nt <= ts and nt < end:
                        sample(nt)
                        if nt >= nd:
                            nd += depth_s * 1000
                        nt += book_s * 1000
                    u = int(d["u"])
                    if m["type"] == "snapshot" or u == 1:
                        bids.clear()
                        asks.clear()
                        valid, n["snapshots"] = True, n["snapshots"] + 1
                    elif last_u is not None and u != last_u + 1:
                        valid, n["gaps"] = False, n["gaps"] + 1
                    last_u = u
                    for side, lv in ((bids, d.get("b", [])), (asks, d.get("a", []))):
                        for p, s in lv:
                            p, s = float(p), float(s)
                            if s == 0:
                                side.pop(p, None)
                            else:
                                side[p] = s
            while nt < end:                                  # quiet tail: the last state holds
                sample(nt)
                if nt >= nd:
                    nd += depth_s * 1000
                nt += book_s * 1000
    top_df = pd.DataFrame(top, columns=["ts", "symbol", "bid", "bid_size", "ask", "ask_size"])
    depth_df = pd.DataFrame(depth, columns=["ts", "symbol", "bid", "ask", "ask_1x", "bid_1x", "ask_2x", "bid_2x", "ask_3x", "bid_3x"])
    for df in (top_df, depth_df):
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return top_df, depth_df, n


def _compact_one(zip_path: Path, book_s: int, depth_s: int) -> str:
    out = CLEAN / "bybit_book" / f"{zip_path.stem}.top.parquet"
    if out.exists():
        return f"skip {zip_path.name}"
    coin, day = zip_path.parent.name, zip_path.name[:10]
    mark = ARCH / "mark_kline" / coin / f"{day}_{coin}_USDT.OHLC.csv.zip"
    top, depth, n = replay(zip_path, book_s, depth_s, wanted_symbols(mark, day) if mark.exists() else None)
    out.parent.mkdir(parents=True, exist_ok=True)
    depth.to_parquet(out.with_name(f"{zip_path.stem}.depth.parquet"), index=False)
    top.to_parquet(out, index=False)                # written last: marks the day as done
    (out.with_name(f"{zip_path.stem}.counters.json")).write_text(json.dumps(n), encoding="utf-8")
    return f"{zip_path.name} {n}"


def compact(cfg: dict[str, Any], workers: int = 4, log=print) -> None:
    a = cfg["data"]["archive"]
    zips = sorted((ARCH / "orderbook").glob("*/*.zip"))
    with ProcessPoolExecutor(workers) as pool:
        for f in as_completed([pool.submit(_compact_one, z, a["book_sample_s"], a["depth_sample_s"]) for z in zips]):
            try:
                log(f"{now_utc()} compact {f.result()}")
            except Exception as exc:
                log_event("compact_failed", error=repr(exc))
                log(f"compact FAILED {exc!r}")


# --------------------------------------------------------------------------- step B raw data

def download_step_b(cfg: dict[str, Any], b: dict[str, Any], log=print) -> None:
    """Step B raw data, downloaded now and not analysed in step A: full option order books, trades, mark klines
    for the latest archive days that step A does not use."""
    a = cfg["data"]["archive"]
    d0, d1 = date.fromisoformat(b["first_day"]), date.fromisoformat(b["last_day"])
    skip = set(archive_days(cfg))
    days = [d for d in ((d0 + timedelta(n)).isoformat() for n in range((d1 - d0).days + 1)) if d not in skip]
    log(f"step B days ({len(days)}): {days[0]} .. {days[-1]}")
    jobs = [(k, c, d) for d in days for c in cfg["assets"] for k in ("trades", "mark_kline", "orderbook")]
    with ThreadPoolExecutor(3) as pool:
        futs = {pool.submit(fetch, a[k].format(coin=c, day=d), RAW / "bybit_archive_B" / k / c / Path(a[k].format(coin=c, day=d)).name,
                            a["min_free_disk_gb"]): (k, c, d) for k, c, d in jobs}
        for f in as_completed(futs):
            try:
                log(f"{now_utc()} step B {futs[f]} -> {'ok' if f.result() else 'missing'}", flush=True)
            except Exception as exc:
                log_event("step_b_failed", job=str(futs[f]), error=repr(exc))
                log(f"step B FAILED {futs[f]}: {exc!r}", flush=True)
