"""Stage 4 data layer: public Bybit REST/WS, immutable raw storage, L1 metrics.

Only public endpoints, no keys. Raw responses are stored with request parameters and
receive time and are never replaced; re-running a download only fills what is missing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .config import PROJECT_ROOT
from .io_utils import atomic_write_dataframe, atomic_write_json, sha256_file


DEFAULT_SCREENING_CONFIG = PROJECT_ROOT / "configs" / "stage4_screening.yaml"
SCREENING_ROOT = PROJECT_ROOT / "data" / "screening"
MINUTE_MS = 60_000
RETRY_RET_CODES = {10006, 10016, 10429}   # rate limit / server busy


def utc_stamp(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def to_ms(value: str | pd.Timestamp) -> int:
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return int(stamp.value // 1_000_000)


# --------------------------------------------------------------------------- config

def load_screening_config(path: str | Path | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    config_path = Path(path or DEFAULT_SCREENING_CONFIG).resolve()
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or "stage4_screening" not in document:
        raise ValueError(f"{config_path} has no stage4_screening section")
    section = document["stage4_screening"]
    start, end = pd.Timestamp(section["period"]["start_utc"]), pd.Timestamp(section["period"]["end_utc"])
    split = pd.Timestamp(section["period"]["halves_split_utc"])
    if not start < split < end:
        raise ValueError("period must satisfy start < halves_split < end")
    if set(section["cost_scenarios"]) != set(section["taker_sides"]):
        raise ValueError("cost_scenarios and taker_sides must name the same scenarios")
    if float(section["base_notional_usd"]) not in [float(x) for x in section["notional_usd"]]:
        raise ValueError("base_notional_usd must be one of notional_usd")
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    hashes = {"config_path": str(config_path), "config_file_sha256": sha256_file(config_path),
              "section_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}
    return section, hashes


# --------------------------------------------------------------------------- events / rest

class EventLog:
    """Append-only JSONL log of requests, retries and errors."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, event: str, **details: Any) -> None:
        record = {"utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class RateLimiter:
    def __init__(self, max_per_s: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.interval = 1.0 / float(max_per_s)
        self.clock, self.sleep = clock, sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self.clock()
            if now < self._next:
                self.sleep(self._next - now)
                now = self._next
            self._next = now + self.interval


class ApiError(RuntimeError):
    pass


def _default_opener(url: str, timeout: float) -> tuple[int, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "microstructure-alpha-probe/stage4"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


class BybitRest:
    """Public GET client: global rate limit, exponential backoff with jitter on 429/5xx."""

    def __init__(self, api: dict[str, Any], events: EventLog, *,
                 opener: Callable[[str, float], tuple[int, str]] = _default_opener,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 max_per_s: float | None = None, rng: random.Random | None = None) -> None:
        self.base = str(api["rest_base"]).rstrip("/")
        self.timeout = float(api["timeout_s"])
        self.max_retries = int(api["max_retries"])
        self.backoff_initial = float(api["backoff_initial_s"])
        self.backoff_max = float(api["backoff_max_s"])
        self.events, self.opener, self.sleep = events, opener, sleep
        self.limiter = RateLimiter(max_per_s or float(api["max_requests_per_s"]), clock=clock, sleep=sleep)
        self.rng = rng or random.Random(4)
        self.requests = 0
        self.retries = 0

    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """Return {request, received_utc, status, body, response}; raise ApiError after retries."""
        query = urllib.parse.urlencode(params)
        url = f"{self.base}{path}?{query}"
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            self.requests += 1
            error: str | None = None
            try:
                status, body = self.opener(url, self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                status, body, error = -1, "", f"network: {exc}"
            received = datetime.now(timezone.utc).isoformat()
            parsed: dict[str, Any] | None = None
            if status == 200:
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError as exc:
                    error = f"bad json: {exc}"
            retryable = status == 429 or status >= 500 or status == -1 or error is not None
            if parsed is not None:
                code = int(parsed.get("retCode", 0))
                if code == 0:
                    return {"request": {"path": path, "params": params}, "received_utc": received,
                            "status": status, "body": body, "response": parsed}
                retryable = code in RETRY_RET_CODES
                error = f"retCode {code}: {parsed.get('retMsg')}"
            elif error is None:
                error = f"http {status}: {body[:200]}"
            if not retryable or attempt == self.max_retries:
                self.events.write("request_failed", path=path, params=params, status=status, error=error, attempt=attempt)
                raise ApiError(f"{path} {params}: {error}")
            delay = min(self.backoff_max, self.backoff_initial * 2 ** attempt) * self.rng.uniform(0.8, 1.2)
            self.retries += 1
            self.events.write("retry", path=path, params=params, status=status, error=error,
                              attempt=attempt, sleep_s=round(delay, 3))
            self.sleep(delay)
        raise ApiError("unreachable")  # pragma: no cover


def _write_json_new(payload: Any, path: Path) -> None:
    atomic_write_json(payload, path)


# --------------------------------------------------------------------------- universe

def select_universe(instruments: list[dict[str, Any]], tickers: list[dict[str, Any]],
                    section: dict[str, Any]) -> pd.DataFrame:
    rule = section["universe"]
    start = pd.Timestamp(section["period"]["start_utc"])
    cutoff = start - pd.Timedelta(days=int(rule["min_listing_days"]) - 90)
    turnover = {t["symbol"]: float(t.get(rule["rank_by"]) or 0.0) for t in tickers}
    rows = []
    for item in instruments:
        launch = pd.Timestamp(int(item.get("launchTime") or 0), unit="ms", tz="UTC")
        rows.append({
            "symbol": item["symbol"], "contract_type": item.get("contractType"), "status": item.get("status"),
            "quote_coin": item.get("quoteCoin"), "launch_time_utc": launch,
            "tick_size": float(item.get("priceFilter", {}).get("tickSize") or np.nan),
            "qty_step": float(item.get("lotSizeFilter", {}).get("qtyStep") or np.nan),
            rule["rank_by"]: turnover.get(item["symbol"], np.nan),
        })
    table = pd.DataFrame(rows)
    table["passes_contract_filter"] = ((table["quote_coin"] == rule["quote_coin"])
                                       & (table["contract_type"] == rule["contract_type"])
                                       & (table["status"] == rule["status"]))
    table["passes_listing_filter"] = table["launch_time_utc"] <= cutoff
    eligible = table.loc[table["passes_contract_filter"] & table["passes_listing_filter"]]
    eligible = eligible.sort_values([rule["rank_by"], "symbol"], ascending=[False, True], kind="stable")
    top = list(eligible["symbol"].head(int(rule["top_n"])))
    forced = [s for s in rule["always_include"] if s not in top and s in set(table["symbol"])]
    chosen = top + forced
    result = table.set_index("symbol").loc[chosen].reset_index()
    result["turnover_rank"] = [int(np.flatnonzero(eligible["symbol"].to_numpy() == s)[0]) + 1
                               if s in set(eligible["symbol"]) else np.nan for s in result["symbol"]]
    result["selected_by"] = ["top_n" if s in top else "always_include" for s in result["symbol"]]
    result["listing_cutoff_utc"] = cutoff
    return result


def screen_universe(section: dict[str, Any], hashes: dict[str, str], *, root: Path = SCREENING_ROOT,
                    client: BybitRest | None = None, now: datetime | None = None) -> Path:
    stamp = utc_stamp(now)
    raw_dir = root / "raw" / "universe" / stamp
    raw_dir.mkdir(parents=True, exist_ok=False)
    events = EventLog(root / "logs" / f"screen-universe-{stamp}" / "events.jsonl")
    client = client or BybitRest(section["api"], events)
    instruments: list[dict[str, Any]] = []
    cursor, page = "", 0
    while True:
        params = {"category": section["category"], "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        reply = client.get("/v5/market/instruments-info", params)
        _write_json_new({k: reply[k] for k in ("request", "received_utc", "status", "response")},
                        raw_dir / f"instruments_page_{page:03d}.json")
        instruments += reply["response"]["result"]["list"]
        cursor = reply["response"]["result"].get("nextPageCursor") or ""
        page += 1
        if not cursor:
            break
    reply = client.get("/v5/market/tickers", {"category": section["category"]})
    _write_json_new({k: reply[k] for k in ("request", "received_utc", "status", "response")}, raw_dir / "tickers.json")
    universe = select_universe(instruments, reply["response"]["result"]["list"], section)
    universe["snapshot_utc"] = reply["received_utc"]
    out = root / "universe" / stamp
    atomic_write_dataframe(universe, out / "universe.csv")
    atomic_write_json({"snapshot_utc": reply["received_utc"], "symbols": len(universe), "raw_dir": str(raw_dir),
                       "instrument_pages": page, **hashes}, out / "universe_manifest.json")
    events.write("universe_done", symbols=len(universe))
    return out / "universe.csv"


def latest_universe(root: Path = SCREENING_ROOT) -> Path:
    options = sorted((root / "universe").glob("*/universe.csv")) if (root / "universe").exists() else []
    if not options:
        raise FileNotFoundError("no universe snapshot; run screen-universe first")
    return options[-1]


# --------------------------------------------------------------------------- klines

def kline_windows(start_ms: int, end_ms: int, window_minutes: int) -> list[tuple[int, int]]:
    """Fixed windows aligned to start; each (first, last) is inclusive and <= window_minutes long."""
    windows, step = [], window_minutes * MINUTE_MS
    first = start_ms
    while first < end_ms:
        windows.append((first, min(first + step, end_ms) - MINUTE_MS))
        first += step
    return windows


def symbol_ranges(section: dict[str, Any], symbol: str) -> tuple[int, int]:
    start = to_ms(section["period"]["start_utc"])
    end = to_ms(section["period"]["end_utc"])
    calibration = section.get("calibration") or {}
    if symbol == calibration.get("symbol"):
        end = max(end, to_ms(calibration["end_utc"]))
    return start, end


def parse_klines(rows: list[list[str]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["start_ms", "open", "high", "low", "close", "volume", "turnover"])
    if frame.empty:
        return frame.astype({"start_ms": "int64", **{c: float for c in frame.columns[1:]}})
    frame["start_ms"] = frame["start_ms"].astype("int64")
    for col in frame.columns[1:]:
        frame[col] = frame[col].astype(float)
    return frame


def _part_path(root: Path, symbol: str, first: int, last: int) -> Path:
    return root / "raw" / "klines" / symbol / f"w-{first}-{last}.parquet"


def write_immutable_parquet(frame: pd.DataFrame, path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to replace raw part: {path}")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           b"stage4": json.dumps(metadata, ensure_ascii=False, default=str).encode()})
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    try:
        pq.write_table(table, temporary, compression="zstd")
        with temporary.open("rb+") as handle:   # survive a sudden power loss / forced reboot
            os.fsync(handle.fileno())
        os.rename(temporary, path)   # refuses an existing target on Windows
    finally:
        temporary.unlink(missing_ok=True)


def fetch_symbol_klines(client: BybitRest, section: dict[str, Any], symbol: str, *, root: Path = SCREENING_ROOT,
                        only_from_ms: int | None = None, events: EventLog | None = None) -> dict[str, int]:
    """Download missing windows only; existing parts are left untouched."""
    start, end = symbol_ranges(section, symbol)
    stats = {"windows": 0, "fetched": 0, "skipped": 0, "rows": 0}
    for first, last in kline_windows(start, end, int(section["klines"]["window_minutes"])):
        if only_from_ms is not None and last < only_from_ms:
            continue
        stats["windows"] += 1
        path = _part_path(root, symbol, first, last)
        if path.exists():
            stats["skipped"] += 1
            continue
        params = {"category": section["category"], "symbol": symbol, "interval": str(section["klines"]["interval_min"]),
                  "start": first, "end": last, "limit": 1000}
        reply = client.get("/v5/market/kline", params)
        rows = reply["response"]["result"].get("list") or []
        frame = parse_klines(rows)
        frame = frame.loc[(frame["start_ms"] >= first) & (frame["start_ms"] <= last)] if len(frame) else frame
        write_immutable_parquet(frame, path, {"request": reply["request"], "received_utc": reply["received_utc"],
                                              "raw_response": reply["body"],
                                              "response_sha256": hashlib.sha256(reply["body"].encode()).hexdigest()})
        stats["fetched"] += 1
        stats["rows"] += len(frame)
    if events:
        events.write("symbol_klines", symbol=symbol, **stats)
    return stats


def fetch_klines(section: dict[str, Any], symbols: Iterable[str], *, root: Path = SCREENING_ROOT,
                 client: BybitRest | None = None, last_days: float | None = None,
                 progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, dict[str, int]]:
    stamp = utc_stamp()
    events = EventLog(root / "logs" / f"fetch-klines-{stamp}" / "events.jsonl")
    client = client or BybitRest(section["api"], events)
    only_from = None
    if last_days is not None:
        only_from = to_ms(section["period"]["end_utc"]) - int(last_days * 1440) * MINUTE_MS
    result = {}
    symbols = list(symbols)
    for index, symbol in enumerate(symbols, 1):
        try:
            result[symbol] = fetch_symbol_klines(client, section, symbol, root=root, only_from_ms=only_from, events=events)
        except ApiError as exc:
            events.write("symbol_failed", symbol=symbol, error=str(exc))
            result[symbol] = {"error": str(exc)}
        if progress:
            progress({"phase": "klines", "step": index, "total": len(symbols),
                      "message": f"{symbol}: {result[symbol]}"})
    return result


def assemble_klines(symbol: str, start_ms: int, end_ms: int, *, root: Path = SCREENING_ROOT) -> pd.DataFrame:
    """Ascending complete minute grid on [start, end); absent minutes have NaN prices and missing=True."""
    parts = sorted((root / "raw" / "klines" / symbol).glob("w-*.parquet")) if (root / "raw" / "klines" / symbol).exists() else []
    frames = [pd.read_parquet(p) for p in parts]
    frames = [f for f in frames if len(f)]
    data = pd.concat(frames, ignore_index=True) if frames else parse_klines([])
    data = data.sort_values("start_ms", kind="stable").drop_duplicates("start_ms", keep="first")
    grid = pd.DataFrame({"start_ms": np.arange(start_ms, end_ms, MINUTE_MS, dtype="int64")})
    merged = grid.merge(data, on="start_ms", how="left")
    merged["missing"] = merged["close"].isna()
    merged.insert(0, "timestamp", pd.to_datetime(merged["start_ms"], unit="ms", utc=True))
    return merged


def kline_quality(frame: pd.DataFrame, section: dict[str, Any]) -> dict[str, Any]:
    missing = frame["missing"].to_numpy(bool)
    present = ~missing
    zero = present & (frame["volume"].fillna(0).to_numpy(float) <= 0)
    longest = 0
    if missing.any():
        edges = np.flatnonzero(np.diff(np.r_[0, missing.astype(int), 0]))
        longest = int((edges[1::2] - edges[::2]).max())
    quality = section["quality"]
    missing_pct = 100 * float(missing.mean()) if len(missing) else 100.0
    zero_pct = 100 * float(zero.sum() / max(1, present.sum()))
    return {"minutes": int(len(frame)), "missing_minutes": int(missing.sum()), "missing_minutes_pct": missing_pct,
            "zero_volume_minutes_pct": zero_pct, "longest_gap_min": longest,
            "first_minute_utc": frame.loc[present, "timestamp"].min() if present.any() else None,
            "excluded_quality": bool(missing_pct > float(quality["max_missing_minutes_pct"])
                                     or zero_pct > float(quality["max_zero_volume_minutes_pct"]))}


# --------------------------------------------------------------------------- L1 metrics

def book_impact(levels: list[list[Any]] | np.ndarray, notional: float, mid: float) -> dict[str, float]:
    """Walk one side (best first). Returns vwap, impact vs mid and beyond touch (bps, >= 0 is worse)."""
    book = np.asarray(levels, dtype=float).reshape(-1, 2)
    if not len(book) or not np.isfinite(mid) or mid <= 0:
        return {"vwap": np.nan, "impact_vs_mid_bps": np.nan, "impact_beyond_touch_bps": np.nan, "insufficient": True}
    price, size = book[:, 0], book[:, 1]
    value = price * size
    cumulative = np.cumsum(value)
    if cumulative[-1] < notional:
        return {"vwap": np.nan, "impact_vs_mid_bps": np.nan, "impact_beyond_touch_bps": np.nan, "insufficient": True}
    last = int(np.searchsorted(cumulative, notional, side="left"))
    before = cumulative[last - 1] if last else 0.0
    qty = size[:last].sum() + (notional - before) / price[last]
    vwap = notional / qty
    sign = 1.0 if price[0] >= mid else -1.0   # asks above mid (buy), bids below (sell)
    return {"vwap": float(vwap), "impact_vs_mid_bps": float(sign * 1e4 * (vwap / mid - 1)),
            "impact_beyond_touch_bps": float(sign * 1e4 * (vwap / price[0] - 1)), "insufficient": False}


def snapshot_impacts(raw: str, notionals: Iterable[float]) -> list[dict[str, Any]]:
    result = json.loads(raw)["result"]
    bids, asks = result.get("b") or [], result.get("a") or []
    rows = []
    if not bids or not asks:
        return rows
    best_bid, best_ask = float(bids[0][0]), float(asks[0][0])
    mid = (best_bid + best_ask) / 2
    for notional in notionals:
        buy = book_impact(asks, notional, mid)
        sell = book_impact(bids, notional, mid)
        rows.append({"notional_usd": float(notional), "book_ts_ms": int(result.get("ts") or 0),
                     "spread_bps": 1e4 * (best_ask - best_bid) / mid,
                     "impact_vs_mid_bps": np.nanmean([buy["impact_vs_mid_bps"], sell["impact_vs_mid_bps"]])
                     if not (buy["insufficient"] or sell["insufficient"]) else np.nan,
                     "impact_beyond_touch_bps": np.nanmean([buy["impact_beyond_touch_bps"], sell["impact_beyond_touch_bps"]])
                     if not (buy["insufficient"] or sell["insufficient"]) else np.nan,
                     "insufficient": bool(buy["insufficient"] or sell["insufficient"])})
    return rows


def latest_recording(root: Path = SCREENING_ROOT, *, prefer_full: bool = True) -> Path | None:
    base = root / "l1"
    options = sorted(p for p in base.iterdir() if (p / "recording_manifest.json").exists()) if base.exists() else []
    if prefer_full:
        full = [p for p in options if not json.loads((p / "recording_manifest.json").read_text(encoding="utf-8")).get("smoke")]
        options = full or options
    return options[-1] if options else None


def l1_metrics(recording: Path, universe: pd.DataFrame, section: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Per-symbol spread (ticker 1 s samples) and impact (orderbook snapshots)."""
    sampling = section["l1_depth_sampling"]
    notionals = [float(x) for x in section["notional_usd"]]
    columns = ["second_utc_ms", "symbol", "bid", "ask"]
    samples = [pd.read_parquet(p, columns=columns) for p in sorted((recording / "ticker_samples").glob("part-*.parquet"))]
    ticks = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame(
        columns=["second_utc_ms", "symbol", "bid", "ask", "bid_size", "ask_size", "quote_age_ms"])
    info: dict[str, Any] = {"recording": str(recording), "ticker_rows": int(len(ticks))}
    if len(ticks):
        ticks = ticks.loc[(ticks["bid"] > 0) & (ticks["ask"] > 0)].copy()
        ticks["mid"] = (ticks["bid"] + ticks["ask"]) / 2
        ticks["spread_bps"] = 1e4 * (ticks["ask"] - ticks["bid"]) / ticks["mid"]
        ticks["hour_utc"] = pd.to_datetime(ticks["second_utc_ms"], unit="ms", utc=True).dt.hour
        coverage = coverage_from_seconds(ticks["second_utc_ms"].to_numpy(np.int64))
        segments = sorted((recording / "segments").glob("segment_*.json")) if (recording / "segments").exists() else []
        # Duration = seconds actually covered (resumed segments leave gaps); span is reported separately.
        info.update({"ticker_first_utc": coverage["first_utc"], "ticker_last_utc": coverage["last_utc"],
                     "ticker_duration_h": coverage["covered_h"], "ticker_span_h": coverage["span_h"],
                     "ticker_gaps": coverage["gaps"], "segments": max(1, len(segments))})
    groups = dict(tuple(ticks.groupby("symbol", sort=False))) if len(ticks) else {}
    rows = []
    for symbol in universe["symbol"]:
        part = groups.get(symbol)
        if part is None:
            part = pd.DataFrame(columns=["bid", "ask", "spread_bps"], dtype=float)
        spread = part["spread_bps"].to_numpy(float)
        tick = float(universe.loc[universe["symbol"] == symbol, "tick_size"].iloc[0])
        below_tick = float(np.mean((part["ask"] - part["bid"]).to_numpy(float) < tick * (1 - 1e-9))) if len(part) else np.nan
        rows.append({"symbol": symbol, "spread_samples": int(len(spread)),
                     "spread_coverage_h": len(spread) / 3600.0,
                     "median_spread_bps": float(np.median(spread)) if len(spread) else np.nan,
                     "p90_spread_bps": float(np.quantile(spread, 0.9)) if len(spread) else np.nan,
                     "p99_spread_bps": float(np.quantile(spread, 0.99)) if len(spread) else np.nan,
                     "median_spread_ticks": float(np.median((part["ask"] - part["bid"]) / tick)) if len(part) else np.nan,
                     "share_spread_below_tick": below_tick})
    spread_table = pd.DataFrame(rows)
    by_hour = (ticks.groupby(["symbol", "hour_utc"])["spread_bps"]
               .agg(n="size", median_spread_bps="median",
                    p90_spread_bps=lambda x: float(np.quantile(x, 0.9)),
                    p99_spread_bps=lambda x: float(np.quantile(x, 0.99))).reset_index()
               if len(ticks) else pd.DataFrame(columns=["symbol", "hour_utc", "n", "median_spread_bps",
                                                         "p90_spread_bps", "p99_spread_bps"]))
    books = [pd.read_parquet(p) for p in sorted((recording / "orderbook").glob("part-*.parquet"))]
    books = pd.concat(books, ignore_index=True) if books else pd.DataFrame(columns=["symbol", "raw", "received_utc_ms"])
    info["orderbook_snapshots"] = int(len(books))
    if len(books):
        info["orderbook_first_utc"] = pd.Timestamp(int(books["received_utc_ms"].min()), unit="ms", tz="UTC").isoformat()
        info["orderbook_last_utc"] = pd.Timestamp(int(books["received_utc_ms"].max()), unit="ms", tz="UTC").isoformat()
    impact_rows = []
    for row in books.itertuples():
        try:
            for item in snapshot_impacts(row.raw, notionals):
                impact_rows.append({"symbol": row.symbol, **item})
        except (ValueError, KeyError, TypeError):
            continue
    impacts = pd.DataFrame(impact_rows, columns=["symbol", "notional_usd", "book_ts_ms", "spread_bps",
                                                 "impact_vs_mid_bps", "impact_beyond_touch_bps", "insufficient"])
    impacts = impacts.astype({"notional_usd": float, "spread_bps": float, "impact_vs_mid_bps": float,
                              "impact_beyond_touch_bps": float, "insufficient": bool})
    max_share = float(sampling["insufficient_depth_max_share"])
    for notional in notionals:
        label = f"{int(notional)}"
        part = impacts.loc[impacts["notional_usd"] == notional]
        g = part.groupby("symbol")
        agg = pd.DataFrame({
            f"snapshots_{label}": g.size(),
            f"impact_vs_mid_median_bps_{label}": g["impact_vs_mid_bps"].median(),
            f"impact_vs_mid_p90_bps_{label}": g["impact_vs_mid_bps"].quantile(0.9),
            f"impact_beyond_touch_median_bps_{label}": g["impact_beyond_touch_bps"].median(),
            f"insufficient_share_{label}": g["insufficient"].mean(),
        }).reset_index()
        spread_table = spread_table.merge(agg, on="symbol", how="left")
        share = spread_table[f"insufficient_share_{label}"]
        spread_table[f"insufficient_depth_{label}"] = share.isna() | (share > max_share)
    spread_table["book_spread_median_bps"] = spread_table["symbol"].map(
        impacts.loc[impacts["notional_usd"] == notionals[0]].groupby("symbol")["spread_bps"].median())
    spread_table["missing_l1"] = spread_table["spread_samples"].eq(0) | spread_table[f"snapshots_{int(notionals[0])}"].isna()
    return spread_table, by_hour, info


# --------------------------------------------------------------------------- L1 recorder

class PartWriter:
    """Buffer rows; publish each Parquet part once (temp + rename, never replace)."""

    def __init__(self, directory: Path, max_seconds: float, *, prefix: str = "part",
                 allow_existing: bool = False) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=allow_existing)
        self.prefix = prefix
        self.max_seconds = max_seconds
        self.rows: list[dict[str, Any]] = []
        self.index = 0
        self.last = time.monotonic()
        self.rows_written = 0

    def append(self, row: dict[str, Any]) -> None:
        self.rows.append(row)

    def maybe_flush(self) -> None:
        if time.monotonic() - self.last >= self.max_seconds:
            self.flush()

    def flush(self) -> None:
        self.last = time.monotonic()
        if not self.rows:
            return
        frame = pd.DataFrame(self.rows)
        path = self.directory / f"{self.prefix}-{self.index:06d}-{uuid.uuid4().hex[:8]}.parquet"
        write_immutable_parquet(frame, path, {"rows": len(frame)})
        self.index += 1
        self.rows_written += len(frame)
        self.rows = []


CHECKPOINT_INTERVAL_S = 3600.0   # hourly forced flush + checkpoint.json (parts also rotate every part_seconds)
GAP_REPORT_S = 120               # coverage gaps longer than this are listed


def recording_coverage(recording: Path) -> dict[str, Any]:
    """Seconds actually covered by published ticker parts (all segments), and gaps between them."""
    parts = sorted((Path(recording) / "ticker_samples").glob("part-*.parquet"))
    seconds = np.concatenate([pd.read_parquet(p, columns=["second_utc_ms"])["second_utc_ms"].to_numpy(np.int64)
                              for p in parts]) if parts else np.array([], dtype=np.int64)
    return coverage_from_seconds(seconds) | {"ticker_parts": len(parts)}


def coverage_from_seconds(seconds: np.ndarray) -> dict[str, Any]:
    seconds = np.unique(np.asarray(seconds, dtype=np.int64))
    if not len(seconds):
        return {"covered_h": 0.0, "span_h": 0.0, "first_utc": None, "last_utc": None, "gaps": []}
    jumps = np.flatnonzero(np.diff(seconds) > GAP_REPORT_S * 1000)

    def stamp(ms: int) -> str:
        return pd.Timestamp(int(ms), unit="ms", tz="UTC").isoformat()

    return {"covered_h": len(seconds) / 3600.0, "span_h": (seconds[-1] - seconds[0]) / 3.6e6,
            "first_utc": stamp(seconds[0]), "last_utc": stamp(seconds[-1]),
            "gaps": [{"from_utc": stamp(seconds[i]), "to_utc": stamp(seconds[i + 1]),
                      "duration_h": (seconds[i + 1] - seconds[i]) / 3.6e6} for i in jumps]}


def plan_resume(recording: Path) -> dict[str, Any]:
    """Next segment number and remaining hours to reach the planned coverage."""
    recording = Path(recording)
    manifest = json.loads((recording / "recording_manifest.json").read_text(encoding="utf-8"))
    coverage = recording_coverage(recording)
    segments = sorted((recording / "segments").glob("segment_*.json")) if (recording / "segments").exists() else []
    status_path = recording / "status.json"
    previous = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    planned = float(manifest["planned_hours"])
    used = [int(p.stem.split("_")[1]) for p in segments]   # recordings made before segment files have no segment_00
    return {"segment": max(used, default=0) + 1, "planned_hours": planned, "covered_h": coverage["covered_h"],
            "remaining_h": max(0.0, planned - coverage["covered_h"]), "symbols": manifest["symbols"],
            "smoke": bool(manifest.get("smoke")), "previous_status": previous.get("status"),
            "previous_updated_utc": previous.get("updated_utc") or previous.get("ended_utc"), "coverage": coverage}


def write_checkpoint(out: Path, writers: Iterable["PartWriter"], payload: dict[str, Any]) -> None:
    """Force-publish buffered rows and record progress; called hourly and at shutdown."""
    for writer in writers:
        writer.flush()
    _write_status(Path(out) / "checkpoint.json", {"checkpoint_utc": datetime.now(timezone.utc).isoformat(), **payload})


def apply_ticker_message(state: dict[str, dict[str, Any]], message: dict[str, Any], recv_ns: int) -> str | None:
    """Merge a Bybit tickers snapshot/delta into state; returns the symbol updated."""
    topic = str(message.get("topic", ""))
    if not topic.startswith("tickers."):
        return None
    data = message.get("data") or {}
    symbol = data.get("symbol") or topic.split(".", 1)[1]
    current = {} if message.get("type") == "snapshot" else dict(state.get(symbol, {}))
    for source, target in (("bid1Price", "bid"), ("ask1Price", "ask"), ("bid1Size", "bid_size"), ("ask1Size", "ask_size")):
        if data.get(source) not in (None, ""):
            current[target] = float(data[source])
    current["recv_ns"] = recv_ns
    current["exchange_ts_ms"] = int(message.get("ts") or 0)
    state[symbol] = current
    return symbol


async def _ws_loop(symbols: list[str], sampling: dict[str, Any], state: dict[str, dict[str, Any]],
                   events: EventLog, stop: asyncio.Event, counters: dict[str, int]) -> None:
    from websockets.asyncio.client import connect
    delay = 1.0
    while not stop.is_set():
        try:
            async with connect(sampling["ws_url"], ping_interval=None, open_timeout=20, max_size=2**22) as ws:
                state.clear()
                topics = [f"tickers.{s}" for s in symbols]
                batch = int(sampling["ws_subscribe_batch"])
                for i in range(0, len(topics), batch):
                    await ws.send(json.dumps({"req_id": f"sub-{i}", "op": "subscribe", "args": topics[i:i + batch]}))
                events.write("ws_connected", topics=len(topics))
                counters["connections"] += 1
                delay = 1.0
                last_recv = time.monotonic()
                next_ping = last_recv + float(sampling["heartbeat_s"])
                while not stop.is_set():
                    timeout = max(0.05, min(next_ping - time.monotonic(), 1.0))
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                    except asyncio.TimeoutError:
                        raw = None
                    now = time.monotonic()
                    if raw is not None:
                        last_recv = now
                        counters["messages"] += 1
                        message = json.loads(raw)
                        if message.get("op") == "subscribe" and not message.get("success", True):
                            events.write("subscribe_failed", detail=message)
                        apply_ticker_message(state, message, time.time_ns())
                    if now >= next_ping:
                        await ws.send(json.dumps({"op": "ping"}))
                        next_ping = now + float(sampling["heartbeat_s"])
                    if now - last_recv > float(sampling["stale_s"]):
                        raise ConnectionError("stale websocket")
        except Exception as exc:  # reconnect on any transport problem
            if stop.is_set():
                break
            state.clear()
            counters["reconnects"] += 1
            events.write("ws_disconnected", error=str(exc), sleep_s=delay)
            await asyncio.sleep(delay * random.uniform(0.8, 1.2))
            delay = min(delay * 2, 30.0)


async def _sampler(symbols: list[str], sampling: dict[str, Any], state: dict[str, dict[str, Any]],
                   writer: PartWriter, stop: asyncio.Event) -> None:
    interval = float(sampling["sample_interval_s"])
    max_age_ns = int(float(sampling["max_quote_age_s"]) * 1e9)
    while not stop.is_set():
        await asyncio.sleep(interval - (time.time() % interval))
        now_ns = time.time_ns()
        second_ms = (now_ns // 1_000_000_000) * 1000
        for symbol in symbols:
            item = state.get(symbol)
            if not item or "bid" not in item or "ask" not in item or now_ns - item["recv_ns"] > max_age_ns:
                continue
            writer.append({"second_utc_ms": second_ms, "symbol": symbol, "bid": item["bid"], "ask": item["ask"],
                           "bid_size": item.get("bid_size", np.nan), "ask_size": item.get("ask_size", np.nan),
                           "quote_age_ms": (now_ns - item["recv_ns"]) / 1e6, "exchange_ts_ms": item["exchange_ts_ms"]})
        writer.maybe_flush()


async def _orderbook_loop(symbols: list[str], section: dict[str, Any], client: BybitRest, writer: PartWriter,
                          events: EventLog, stop: asyncio.Event, counters: dict[str, int]) -> None:
    sampling = section["l1_depth_sampling"]
    gap = float(sampling["orderbook_snapshot_every_s"]) / max(1, len(symbols))
    index = 0
    next_at = time.monotonic()
    while not stop.is_set():
        symbol = symbols[index % len(symbols)]
        index += 1
        params = {"category": section["category"], "symbol": symbol, "limit": int(sampling["orderbook_limit"])}
        requested = time.time_ns()
        try:
            reply = await asyncio.to_thread(client.get, "/v5/market/orderbook", params)
            writer.append({"symbol": symbol, "request": json.dumps(params), "requested_utc_ms": requested // 1_000_000,
                           "received_utc_ms": time.time_ns() // 1_000_000, "raw": reply["body"]})
            counters["snapshots"] += 1
        except ApiError as exc:
            counters["snapshot_errors"] += 1
            events.write("orderbook_failed", symbol=symbol, error=str(exc))
        writer.maybe_flush()
        next_at += gap
        await asyncio.sleep(max(0.0, next_at - time.monotonic()))


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.parent / f".{path.name}.tmp"
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)   # status only; raw parts are never replaced


async def record_l1_async(section: dict[str, Any], hashes: dict[str, str], symbols: list[str], *, hours: float,
                          root: Path = SCREENING_ROOT, smoke: bool = False, resume_dir: Path | None = None,
                          progress: Callable[[dict[str, Any]], None] | None = None) -> Path:
    """Record a new L1 run, or with `resume_dir` append a new segment until planned coverage is reached."""
    sampling = section["l1_depth_sampling"]
    started = datetime.now(timezone.utc)
    if resume_dir is not None:
        out = Path(resume_dir)
        plan = plan_resume(out)
        if plan["remaining_h"] <= 0:
            return out
        symbols, hours, segment = plan["symbols"], plan["remaining_h"], plan["segment"]
        prefix = f"part-s{segment:02d}"
        events = EventLog(out / "events.jsonl")
        atomic_write_json({"segment": segment, "started_utc": started.isoformat(), "covered_before_h": plan["covered_h"],
                           "remaining_h": hours, "previous_status": plan["previous_status"],
                           "previous_updated_utc": plan["previous_updated_utc"], "gaps_so_far": plan["coverage"]["gaps"],
                           **hashes}, out / "segments" / f"segment_{segment:02d}.json")
        events.write("resume", segment=segment, covered_before_h=plan["covered_h"], remaining_h=hours)
    else:
        out = root / "l1" / utc_stamp(started)
        out.mkdir(parents=True, exist_ok=False)
        events = EventLog(out / "events.jsonl")
        atomic_write_json({"started_utc": started.isoformat(), "planned_hours": hours, "symbols": symbols, "smoke": smoke,
                           **hashes, "l1_depth_sampling": sampling}, out / "recording_manifest.json")
        atomic_write_json({"segment": 0, "started_utc": started.isoformat(), "covered_before_h": 0.0, "remaining_h": hours},
                          out / "segments" / "segment_00.json")
        segment, prefix, plan = 0, "part", {"covered_h": 0.0}
    ticks = PartWriter(out / "ticker_samples", float(sampling["part_seconds"]), prefix=prefix, allow_existing=segment > 0)
    books = PartWriter(out / "orderbook", float(sampling["part_seconds"]), prefix=prefix, allow_existing=segment > 0)
    client = BybitRest(section["api"], events, max_per_s=2.0)
    state: dict[str, dict[str, Any]] = {}
    counters = {"connections": 0, "reconnects": 0, "messages": 0, "snapshots": 0, "snapshot_errors": 0}
    stop = asyncio.Event()
    deadline = time.monotonic() + hours * 3600
    next_checkpoint = time.monotonic() + CHECKPOINT_INTERVAL_S
    tasks = [asyncio.create_task(_ws_loop(symbols, sampling, state, events, stop, counters)),
             asyncio.create_task(_sampler(symbols, sampling, state, ticks, stop)),
             asyncio.create_task(_orderbook_loop(symbols, section, client, books, events, stop, counters))]
    status = "complete"

    def snapshot(state_name: str) -> dict[str, Any]:
        elapsed = (datetime.now(timezone.utc) - started).total_seconds() / 3600
        return {"status": state_name, "segment": segment, "started_utc": started.isoformat(),
                "updated_utc": datetime.now(timezone.utc).isoformat(), "elapsed_h": elapsed,
                "covered_before_segment_h": plan["covered_h"], "approx_covered_h": plan["covered_h"] + elapsed,
                "segment_target_h": hours, "ticker_rows_published": ticks.rows_written,
                "orderbook_rows_published": books.rows_written, "symbols_with_quote": len(state), **counters}

    try:
        while time.monotonic() < deadline:
            await asyncio.sleep(min(30.0, max(0.1, deadline - time.monotonic())))
            for task in tasks:
                if task.done() and task.exception():
                    raise task.exception()
            item = snapshot("recording")
            _write_status(out / "status.json", item)
            if time.monotonic() >= next_checkpoint:
                write_checkpoint(out, (ticks, books), item)
                events.write("checkpoint", segment=segment, elapsed_h=item["elapsed_h"])
                next_checkpoint += CHECKPOINT_INTERVAL_S
            if progress:
                progress({"phase": "l1", "step": "-", "total": "-", "message": json.dumps(item, default=str),
                          "elapsed_s": item["elapsed_h"] * 3600})
    except (KeyboardInterrupt, asyncio.CancelledError):
        status = "interrupted"
    finally:
        stop.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        final = snapshot(status)
        final["ended_utc"] = final.pop("updated_utc")
        write_checkpoint(out, (ticks, books), final)
        _write_status(out / "status.json", final)
        events.write("recording_end", status=status, segment=segment, **counters)
    return out


def record_l1(section: dict[str, Any], hashes: dict[str, str], symbols: list[str], *, hours: float,
              root: Path = SCREENING_ROOT, smoke: bool = False, resume_dir: Path | None = None,
              progress: Callable[[dict[str, Any]], None] | None = None) -> Path:
    try:
        return asyncio.run(record_l1_async(section, hashes, symbols, hours=hours, root=root, smoke=smoke,
                                           resume_dir=resume_dir, progress=progress))
    except KeyboardInterrupt:
        latest = latest_recording(root, prefer_full=False)
        return latest if latest is not None else root / "l1"
