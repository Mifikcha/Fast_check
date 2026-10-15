"""Stage 5 / H0: public Bybit (and Binance) archives -> immutable raw files -> compact Parquet.

Raw files are never overwritten: each lives in data/archive/raw/<source>/<symbol>/ with a sidecar
JSON (URL, fetch time, sha256, size). The order book is replayed from snapshot + delta and kept as
10 levels per update; unpacked text is streamed from the ZIP and never stored.
"""

from __future__ import annotations

import hashlib
import heapq
import io
import json
import shutil
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from .config import PROJECT_ROOT
from .io_utils import atomic_write_dataframe, atomic_write_json, sha256_file


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "stage5_hypotheses.yaml"
ARCHIVE = PROJECT_ROOT / "data" / "archive"
LEVELS = 10
BOOK_COLUMNS = (["ts", "cts", "u", "seq", "kind", "valid"]
                + [f"{s}{k}{i}" for s in "ba" for k in "ps" for i in range(1, LEVELS + 1)])


# --------------------------------------------------------------------------- config

def load_config(path: str | Path | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    path = Path(path or DEFAULT_CONFIG).resolve()
    section = yaml.safe_load(path.read_text(encoding="utf-8"))["stage5"]
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return section, {"config_path": str(path), "config_file_sha256": sha256_file(path),
                     "section_sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def symbols(section: dict[str, Any]) -> list[str]:
    out = list(section["symbols"]["core"])
    if section["symbols"].get("from_stage4_finalists"):
        out += [s for s in section["symbols"]["finalists"] if s not in out]
    if len(out) > 8:
        raise ValueError("at most 8 symbols")
    return out


def period_days(section: dict[str, Any], period: str) -> list[str]:
    """Sampled UTC days of a period (end exclusive). Calibration keeps every day."""
    bounds = section["periods"][period]
    start, end = date.fromisoformat(bounds["start"]), date.fromisoformat(bounds["end"])
    weekdays = set(section["day_sample"]["weekdays"])
    days = [start + timedelta(n) for n in range((end - start).days)]
    if period != "pilot_calibration":
        days = [d for d in days if d.weekday() in weekdays]
    return [d.isoformat() for d in days]


def period_symbols(section: dict[str, Any], period: str) -> list[str]:
    if period == "pilot_calibration":
        return list(section["day_sample"]["calibration_symbols"])
    return symbols(section)


# --------------------------------------------------------------------------- immutable download

def fetch(url: str, dest: Path, *, source: str, min_free_gb: float = 0.0, timeout: float = 120) -> Path | None:
    """Download once. Returns None when the server has no such file (404, remembered in a marker)."""
    meta, missing = dest.with_name(dest.name + ".json"), dest.with_name(dest.name + ".missing.json")
    if dest.exists() and meta.exists():
        return dest
    if missing.exists():
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < min_free_gb * 1e9:
        raise RuntimeError(f"free disk below {min_free_gb} GB, refusing to download {url}")
    tmp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "microstructure-alpha-probe/stage5"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle, 1 << 20)
    except urllib.error.HTTPError as error:
        tmp.unlink(missing_ok=True)
        if error.code in (403, 404):     # S3 answers 403/404 for keys that do not exist
            atomic_write_json({"url": url, "source": source, "http_status": error.code,
                               "checked_utc": datetime.now(timezone.utc).isoformat()}, missing)
            return None
        raise
    if dest.exists():                    # someone else finished first: keep the original bytes
        tmp.unlink()
    else:
        tmp.rename(dest)
    atomic_write_json({"url": url, "source": source, "fetched_utc": datetime.now(timezone.utc).isoformat(),
                       "bytes": dest.stat().st_size, "sha256": sha256_file(dest)}, meta)
    return dest


def raw_path(source: str, symbol: str, name: str) -> Path:
    return ARCHIVE / "raw" / source / symbol / name


def compact_path(kind: str, symbol: str, day: str) -> Path:
    return ARCHIVE / "compact" / kind / symbol / f"{day}.parquet"


# --------------------------------------------------------------------------- order book replay

def replay_orderbook(lines: Iterable[str], *, max_age_s: float = 60.0, day: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay snapshot + delta messages into a 10-level table and quality counters.

    A delta whose ``u`` is not ``previous u + 1`` breaks the sequence: the book is invalid until the
    next snapshot. A crossed top of book marks that message invalid. Times are archive ``ts`` (ms).
    """
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    rows: list[list[float]] = []
    synced, prev_u, prev_ts, prev_seq = False, None, None, None
    gaps = crossed = backwards = seq_backwards = snapshots = 0
    for line in lines:
        if not line.strip():
            continue
        message = json.loads(line)
        data = message["data"]
        u, ts = int(data["u"]), int(message["ts"])
        seq = int(data.get("seq", 0))
        if message["type"] == "snapshot":
            bids.clear()
            asks.clear()
            synced, snapshots, kind = True, snapshots + 1, 0
        else:
            kind = 1
            if prev_u is not None and u != prev_u + 1:
                gaps += 1
                synced = False
        if prev_ts is not None and ts < prev_ts:
            backwards += 1
        if prev_seq is not None and seq < prev_seq:
            seq_backwards += 1
        prev_u, prev_ts, prev_seq = u, ts, seq
        for side, book in (("b", bids), ("a", asks)):
            for price, size in data.get(side) or ():
                p, s = float(price), float(size)
                if s == 0.0:
                    book.pop(p, None)
                else:
                    book[p] = s
        top_b = heapq.nlargest(LEVELS, bids)
        top_a = heapq.nsmallest(LEVELS, asks)
        is_crossed = bool(top_b and top_a and top_b[0] >= top_a[0])
        crossed += is_crossed
        valid = synced and not is_crossed and bool(top_b) and bool(top_a)
        pad = [np.nan] * LEVELS
        bp = (top_b + pad)[:LEVELS]
        ap = (top_a + pad)[:LEVELS]
        rows.append([ts, int(message.get("cts", data.get("cts", 0)) or 0), u, seq, kind, valid,
                     *bp, *[bids[p] for p in top_b] + pad[len(top_b):],
                     *ap, *[asks[p] for p in top_a] + pad[len(top_a):]])
    frame = pd.DataFrame(rows, columns=BOOK_COLUMNS)
    for col in ("ts", "cts", "u", "seq"):
        frame[col] = frame[col].astype("int64")
    frame["kind"] = frame["kind"].astype("int8")
    frame["valid"] = frame["valid"].astype(bool)
    n = len(frame)
    quality = {"messages": n, "snapshots": snapshots, "seq_gaps": gaps,
               "seq_gap_pct": 100.0 * gaps / n if n else np.nan,
               "crossed": crossed, "crossed_book_pct": 100.0 * crossed / n if n else np.nan,
               "ts_backwards": backwards, "seq_backwards": seq_backwards}
    if n > 1:
        step = np.diff(frame["ts"].to_numpy())
        quality.update(update_ms_median=float(np.median(step)), update_ms_p90=float(np.percentile(step, 90)),
                       update_ms_min=float(step.min()))
    quality["coverage_pct"] = coverage_pct(frame, day, max_age_s) if day else np.nan
    return frame, quality


def covered_seconds(ts: np.ndarray, valid: np.ndarray, seconds: np.ndarray, max_age_s: float) -> np.ndarray:
    """Second s (UTC, whole seconds) is covered if the last message with ts <= s is valid and fresh."""
    idx = np.searchsorted(ts, seconds * 1000, side="right") - 1
    ok = idx >= 0
    j = np.clip(idx, 0, None)
    return ok & valid[j] & (seconds * 1000 - ts[j] <= max_age_s * 1000)


def day_seconds(day: str) -> np.ndarray:
    start = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())
    return np.arange(start + 1, start + 86401, dtype=np.int64)        # labels (t-1, t], like Stage 2


def coverage_pct(frame: pd.DataFrame, day: str, max_age_s: float) -> float:
    if frame.empty:
        return 0.0
    return 100.0 * float(covered_seconds(frame["ts"].to_numpy(), frame["valid"].to_numpy(),
                                         day_seconds(day), max_age_s).mean())


# --------------------------------------------------------------------------- per symbol-day jobs

def _write_compact(frame: pd.DataFrame, path: Path, quality: dict[str, Any] | None = None) -> None:
    if path.exists():
        return
    atomic_write_dataframe(frame, path)
    if quality is not None:
        atomic_write_json(quality, path.with_suffix(".quality.json"))


def build_orderbook_day(section: dict[str, Any], symbol: str, day: str) -> dict[str, Any] | None:
    out = compact_path("ob10", symbol, day)
    qpath = out.with_suffix(".quality.json")
    if out.exists() and qpath.exists():
        return json.loads(qpath.read_text(encoding="utf-8"))
    name = f"{day}_{symbol}_ob200.data.zip"
    src = fetch(section["sources"]["bybit_orderbook"].format(symbol=symbol, day=day),
                raw_path("bybit_orderbook", symbol, name), source="bybit_orderbook",
                min_free_gb=section["storage"]["min_free_gb"])
    if src is None:
        return None
    with zipfile.ZipFile(src) as archive, archive.open(archive.namelist()[0]) as handle:
        frame, quality = replay_orderbook(io.TextIOWrapper(handle, encoding="utf-8"),
                                          max_age_s=section["max_book_age_s"], day=day)
    quality.update(symbol=symbol, day=day, raw_sha256=json.loads(src.with_name(src.name + ".json").read_text())["sha256"])
    _write_compact(frame, out, quality)
    return quality


def parse_bybit_trades(raw: Path) -> pd.DataFrame:
    frame = pd.read_csv(raw, compression="gzip")
    out = pd.DataFrame({
        "ts_us": np.round(frame["timestamp"].to_numpy(float) * 1e6).astype("int64"),
        "side": np.where(frame["side"].eq("Buy"), 1, -1).astype("int8"),
        "size": frame["size"].astype(float),
        "price": frame["price"].astype(float),
        "rpi": (frame["RPI"] if "RPI" in frame else pd.Series(0, index=frame.index)).fillna(0).astype("int8"),
    })
    return out.sort_values("ts_us", kind="stable").reset_index(drop=True)


def build_trades_day(section: dict[str, Any], symbol: str, day: str) -> bool:
    out = compact_path("trades", symbol, day)
    if out.exists():
        return True
    src = fetch(section["sources"]["bybit_trades"].format(symbol=symbol, day=day),
                raw_path("bybit_trades", symbol, f"{symbol}{day}.csv.gz"), source="bybit_trades",
                min_free_gb=section["storage"]["min_free_gb"])
    if src is None:
        return False
    _write_compact(parse_bybit_trades(src), out)
    return True


def parse_binance_aggtrades(raw: Path) -> pd.DataFrame:
    with zipfile.ZipFile(raw) as archive, archive.open(archive.namelist()[0]) as handle:
        frame = pd.read_csv(handle)
    if "transact_time" not in frame:     # old files have no header
        frame.columns = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
                         "transact_time", "is_buyer_maker"][: frame.shape[1]]
    maker = frame["is_buyer_maker"].astype(str).str.lower().eq("true")
    return pd.DataFrame({"ts_us": frame["transact_time"].astype("int64") * 1000,
                         "side": np.where(maker, -1, 1).astype("int8"),
                         "size": frame["quantity"].astype(float), "price": frame["price"].astype(float)})


def build_binance_trades_day(section: dict[str, Any], symbol: str, day: str) -> bool:
    out = compact_path("binance_trades", symbol, day)
    if out.exists():
        return True
    src = fetch(section["sources"]["binance_aggtrades"].format(symbol=symbol, day=day),
                raw_path("binance_aggtrades", symbol, f"{symbol}-aggTrades-{day}.zip"), source="binance_aggtrades",
                min_free_gb=section["storage"]["min_free_gb"])
    if src is None:
        return False
    _write_compact(parse_binance_aggtrades(src), out)
    return True


def _job(section: dict[str, Any], symbol: str, day: str, with_binance: bool) -> dict[str, Any]:
    quality = build_orderbook_day(section, symbol, day) or {"symbol": symbol, "day": day, "missing": True}
    quality["trades"] = build_trades_day(section, symbol, day)
    if with_binance:
        quality["binance_trades"] = build_binance_trades_day(section, symbol, day)
    return quality


def download(section: dict[str, Any], period: str, symbol_list: list[str] | None = None, *, workers: int = 8,
             days: list[str] | None = None, log=lambda m: print(m, flush=True)) -> list[dict[str, Any]]:
    symbol_list = symbol_list or period_symbols(section, period)
    days = days or period_days(section, period)
    h8_symbol = section["h8"]["symbol"]
    jobs = [(s, d) for d in days for s in symbol_list]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_job, section, s, d, period in ("dev", "holdout") and s == h8_symbol): (s, d) for s, d in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            s, d = futures[future]
            try:
                results.append(future.result())
                log(f"[{n}/{len(jobs)}] {s} {d} ok")
            except Exception as error:   # keep going; a failed day is absent and shows in quality
                results.append({"symbol": s, "day": d, "error": repr(error)})
                log(f"[{n}/{len(jobs)}] {s} {d} ERROR {error!r}")
    return results


def quality_table(section: dict[str, Any], symbol_list: list[str], days: list[str]) -> pd.DataFrame:
    """One row per symbol-day from the stored sidecars; ``excluded`` applies the quality.* rule."""
    q = section["quality"]
    rows = []
    for s in symbol_list:
        for d in days:
            path = compact_path("ob10", s, d).with_suffix(".quality.json")
            row = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"symbol": s, "day": d, "missing": True}
            row["trades_available"] = compact_path("trades", s, d).exists()
            rows.append(row)
    table = pd.DataFrame(rows)
    for col in ("seq_gap_pct", "crossed_book_pct", "coverage_pct"):
        if col not in table:
            table[col] = np.nan
    reasons = []
    for _, r in table.iterrows():
        why = []
        if r.get("missing") is True or not np.isfinite(r["coverage_pct"]):
            why.append("missing")
        else:
            if r["seq_gap_pct"] > q["max_seq_gap_pct"]:
                why.append("seq_gaps")
            if r["crossed_book_pct"] > q["max_crossed_book_pct"]:
                why.append("crossed")
            if r["coverage_pct"] < q["min_coverage_pct"]:
                why.append("coverage")
        reasons.append(";".join(why))
    table["exclusion_reason"] = reasons
    table["excluded"] = table["exclusion_reason"].ne("")
    return table.drop(columns=[c for c in ("missing",) if c in table])


def load_book(symbol: str, day: str) -> pd.DataFrame:
    return pd.read_parquet(compact_path("ob10", symbol, day))


def load_trades(symbol: str, day: str, kind: str = "trades") -> pd.DataFrame | None:
    path = compact_path(kind, symbol, day)
    return pd.read_parquet(path) if path.exists() else None


# --------------------------------------------------------------------------- Binance 1h klines (H7)

KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
                 "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def months(start: str, end: str) -> list[str]:
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    out, y, m = [], a.year, a.month
    while (y, m) < (b.year, b.month) or ((y, m) == (b.year, b.month) and b.day > 1):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def binance_klines(section: dict[str, Any], symbol: str, month_list: list[str]) -> pd.DataFrame:
    parts = []
    for month in month_list:
        src = fetch(section["sources"]["binance_klines_1h"].format(symbol=symbol, month=month),
                    raw_path("binance_klines_1h", symbol, f"{symbol}-1h-{month}.zip"), source="binance_klines_1h",
                    min_free_gb=section["storage"]["min_free_gb"])
        if src is None:
            continue
        with zipfile.ZipFile(src) as archive, archive.open(archive.namelist()[0]) as handle:
            frame = pd.read_csv(handle, header=None)
        if not str(frame.iloc[0, 0]).isdigit():
            frame = frame.iloc[1:]
        frame.columns = KLINE_COLUMNS[: frame.shape[1]]
        parts.append(frame)
    if not parts:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    out = pd.concat(parts, ignore_index=True).apply(pd.to_numeric, errors="coerce")
    out["open_time"] = out["open_time"].astype("int64")
    if out["open_time"].max() > 10**14:  # some newer files are in microseconds
        out.loc[out["open_time"] > 10**14, "open_time"] //= 1000
    return out.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
