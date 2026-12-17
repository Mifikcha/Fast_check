"""Read-only BTC L2 collector for Hyperliquid and Lighter.

Writes immutable ZSTD Parquet parts.  No authenticated endpoint or order endpoint
is used.  Run `python collect_hl_lighter_l2.py --hours 2` from this directory.
"""
from __future__ import annotations

import argparse
import asyncio
import email.utils
import json
import os
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq
import websockets

HL_URL = "wss://api.hyperliquid.xyz/ws"
LIGHTER_URL = "wss://mainnet.zklighter.elliot.ai/stream"
LIGHTER_META = "https://mainnet.zklighter.elliot.ai/api/v1/orderBookDetails"
DEPTH, NOTIONALS = 20, (2_000.0, 5_000.0)


def utc_ms() -> int:
    return time.time_ns() // 1_000_000


def levels_json(levels: list[tuple[float, float]]) -> str:
    return json.dumps(levels, separators=(",", ":"))


def normalized(raw: list[dict[str, Any]], reverse: bool) -> list[tuple[float, float]]:
    values = [(float(x["price"] if "price" in x else x["px"]), float(x["size"] if "size" in x else x["sz"])) for x in raw]
    values = [(p, q) for p, q in values if p > 0 and q > 0]
    return sorted(values, reverse=reverse)[:DEPTH]


def valid_book(bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> bool:
    return bool(bids and asks and bids[0][0] < asks[0][0] and all(bids[i][0] > bids[i + 1][0] for i in range(len(bids)-1)) and all(asks[i][0] < asks[i + 1][0] for i in range(len(asks)-1)))


def vwap(levels: list[tuple[float, float]], notional: float) -> float | None:
    left, base = notional, 0.0
    for price, size in levels:
        value = min(left, price * size)
        base += value / price
        left -= value
        if left <= 1e-8:
            return notional / base
    return None


def metrics(bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> dict[str, float | None]:
    mid = (bids[0][0] + asks[0][0]) / 2
    result: dict[str, float | None] = {"mid": mid}
    for n in NOTIONALS:
        buy, sell = vwap(asks, n), vwap(bids, n)
        tag = str(int(n))
        result[f"buy_vwap_{tag}"] = buy
        result[f"sell_vwap_{tag}"] = sell
        result[f"buy_slip_bps_{tag}"] = None if buy is None else (buy / mid - 1) * 1e4
        result[f"sell_slip_bps_{tag}"] = None if sell is None else (1 - sell / mid) * 1e4
    return result


SCHEMA = pa.schema([
    ("venue", pa.string()), ("session_id", pa.string()), ("connection_id", pa.string()),
    ("sequence", pa.int64()), ("exchange_ts_ms", pa.int64()), ("recv_utc_ms", pa.int64()),
    ("recv_monotonic_ns", pa.int64()), ("bids_json", pa.string()), ("asks_json", pa.string()),
    ("mid", pa.float64()), ("buy_vwap_2000", pa.float64()), ("sell_vwap_2000", pa.float64()),
    ("buy_slip_bps_2000", pa.float64()), ("sell_slip_bps_2000", pa.float64()),
    ("buy_vwap_5000", pa.float64()), ("sell_vwap_5000", pa.float64()),
    ("buy_slip_bps_5000", pa.float64()), ("sell_slip_bps_5000", pa.float64()),
])


class ImmutableWriter:
    def __init__(self, directory: Path, venue: str, session_id: str) -> None:
        self.directory, self.venue, self.session_id = directory, venue, session_id
        directory.mkdir(parents=True, exist_ok=False)
        self.rows: list[dict[str, Any]] = []
        self.part = 0; self.last_flush = time.monotonic()

    def append(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        if len(self.rows) >= 5_000 or time.monotonic() - self.last_flush >= 30:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        name = f"part-{self.part:06d}-{uuid.uuid4().hex}.parquet"
        target, temporary = self.directory / name, self.directory / f".{name}.tmp"
        pq.write_table(pa.Table.from_pylist(self.rows, schema=SCHEMA), temporary, compression="zstd")
        with temporary.open("rb+") as f:
            f.flush(); os.fsync(f.fileno())
        os.replace(temporary, target)  # unique target: never replaces a raw part
        self.rows.clear(); self.part += 1; self.last_flush = time.monotonic()


def lighter_metadata() -> tuple[int, float]:
    with urlopen(LIGHTER_META, timeout=20) as response:
        books = json.load(response)["order_book_details"]
    candidates = [x for x in books if x.get("symbol") == "BTC" and x.get("status") == "active"]
    if len(candidates) != 1:
        raise RuntimeError(f"expected one active BTC Lighter book, got {len(candidates)}")
    book = candidates[0]
    return int(book["market_id"]), float(book.get("taker_fee", 0)) * 1e4


def http_clock_check(url: str) -> dict[str, int | None]:
    """Estimate local UTC offset from an exchange HTTP Date header (coarse seconds)."""
    before = utc_ms()
    try:
        with urlopen(url, timeout=20) as response:
            date = response.headers.get("Date")
    except HTTPError as exc:  # Hyperliquid /info rejects GET but still returns Date.
        date = exc.headers.get("Date")
    after = utc_ms()
    server = int(email.utils.parsedate_to_datetime(date).timestamp() * 1000) if date else None
    return {"local_before_ms": before, "local_after_ms": after, "server_date_ms": server,
            "offset_vs_midpoint_ms": None if server is None else server - (before + after) // 2}


async def collect_hl(writer: ImmutableWriter, stop: float, events: Counter[str]) -> None:
    sequence = 0; delay = 1.0
    while time.monotonic() < stop:
        connection = uuid.uuid4().hex
        try:
            async with websockets.connect(HL_URL, ping_interval=20, ping_timeout=20, max_size=2**20) as ws:
                events["hl_connect"] += 1; delay = 1.0
                await ws.send(json.dumps({"method":"subscribe", "subscription":{"type":"l2Book", "coin":"BTC"}}))
                while time.monotonic() < stop:
                    raw = await asyncio.wait_for(ws.recv(), timeout=35)
                    received, mono = utc_ms(), time.monotonic_ns()
                    message = json.loads(raw)
                    if message.get("channel") == "pong": continue
                    if message.get("channel") != "l2Book": continue
                    data = message.get("data", {})
                    levels = data.get("levels")
                    if not isinstance(levels, list) or len(levels) != 2: continue
                    bids = normalized(levels[0], True); asks = normalized(levels[1], False)
                    if not valid_book(bids, asks): events["hl_invalid_book"] += 1; continue
                    sequence += 1; events["hl_snapshot"] += 1
                    writer.append({"venue":"hyperliquid", "session_id":writer.session_id, "connection_id":connection, "sequence":sequence, "exchange_ts_ms":int(data.get("time", 0)) or None, "recv_utc_ms":received, "recv_monotonic_ns":mono, "bids_json":levels_json(bids), "asks_json":levels_json(asks), **metrics(bids, asks)})
        except (TimeoutError, OSError, websockets.WebSocketException, json.JSONDecodeError) as exc:
            events["hl_reconnect"] += 1; events[f"hl_error_{type(exc).__name__}"] += 1
            await asyncio.sleep(min(delay, max(0, stop-time.monotonic()))); delay = min(delay * 2, 30)


def merge(book: dict[float, float], updates: list[dict[str, Any]]) -> None:
    for item in updates:
        p = float(item["price"]); q = float(item.get("size", item.get("remaining_base_amount", 0)))
        if q <= 0: book.pop(p, None)
        else: book[p] = q


async def collect_lighter(writer: ImmutableWriter, market_id: int, stop: float, events: Counter[str]) -> None:
    sequence = 0; delay = 1.0
    while time.monotonic() < stop:
        connection, bids_map, asks_map = uuid.uuid4().hex, {}, {}
        try:
            async with websockets.connect(LIGHTER_URL, ping_interval=None, max_size=2**20) as ws:
                events["lighter_connect"] += 1; delay = 1.0; subscribed = False
                while time.monotonic() < stop:
                    raw = await asyncio.wait_for(ws.recv(), timeout=35)
                    received, mono = utc_ms(), time.monotonic_ns(); message = json.loads(raw); kind = message.get("type")
                    if kind == "connected":
                        await ws.send(json.dumps({"type":"subscribe", "channel":f"order_book/{market_id}"})); continue
                    if kind == "ping": await ws.send(json.dumps({"type":"pong"})); continue
                    if kind == "subscribed/order_book":
                        book = message["order_book"]; bids_map = {}; asks_map = {}
                        merge(bids_map, book["bids"]); merge(asks_map, book["asks"]); subscribed = True
                    elif kind == "update/order_book" and subscribed:
                        book = message["order_book"]; merge(bids_map, book.get("bids", [])); merge(asks_map, book.get("asks", []))
                    else: continue
                    bids = sorted(bids_map.items(), reverse=True)[:DEPTH]; asks = sorted(asks_map.items())[:DEPTH]
                    if not valid_book(bids, asks): events["lighter_invalid_book"] += 1; continue
                    sequence += 1; events["lighter_snapshot"] += 1
                    exchange_ts = message.get("timestamp") or message.get("time") or book.get("timestamp")
                    writer.append({"venue":"lighter", "session_id":writer.session_id, "connection_id":connection, "sequence":sequence, "exchange_ts_ms":int(exchange_ts) if exchange_ts else None, "recv_utc_ms":received, "recv_monotonic_ns":mono, "bids_json":levels_json(bids), "asks_json":levels_json(asks), **metrics(bids, asks)})
        except (TimeoutError, OSError, websockets.WebSocketException, json.JSONDecodeError, KeyError, ValueError) as exc:
            events["lighter_reconnect"] += 1; events[f"lighter_error_{type(exc).__name__}"] += 1
            await asyncio.sleep(min(delay, max(0, stop-time.monotonic()))); delay = min(delay * 2, 30)


def check_rows(parts: list[Path]) -> dict[str, Any]:
    table = pa.concat_tables([pq.read_table(p) for p in parts])
    rows = table.to_pylist(); errors = []
    for row in rows:
        bids, asks = json.loads(row["bids_json"]), json.loads(row["asks_json"])
        if not valid_book(bids, asks): errors.append(row["sequence"])
    recv = [r["recv_utc_ms"] for r in rows]
    lag = [r["recv_utc_ms"] - r["exchange_ts_ms"] for r in rows if r["exchange_ts_ms"] is not None]
    lag.sort()
    return {"rows":len(rows), "invalid_books":len(errors), "recv_time_regression_count":sum(b < a for a,b in zip(recv, recv[1:])), "missing_exchange_ts":sum(r["exchange_ts_ms"] is None for r in rows), "exchange_to_receive_ms_median":lag[len(lag)//2] if lag else None, "exchange_to_receive_ms_p99":lag[min(len(lag)-1, int(len(lag)*.99))] if lag else None, "negative_exchange_to_receive_count":sum(x < 0 for x in lag)}


def report(run: Path, fees: dict[str, float]) -> Path:
    import pandas as pd
    out = []
    for venue in ("hyperliquid", "lighter"):
        files = sorted((run / venue).glob("*.parquet")); df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        costs = df
        future = df[["recv_utc_ms", "mid"]].rename(columns={"recv_utc_ms":"future_ms", "mid":"future_mid"})
        df["target_300_ms"] = df.recv_utc_ms + 300
        df = pd.merge_asof(df.sort_values("target_300_ms"), future.sort_values("future_ms"), left_on="target_300_ms", right_on="future_ms", direction="forward", tolerance=5_000)
        # first observed quote no earlier than +300ms; absence is explicitly excluded.
        df = df[df.future_ms >= df.target_300_ms]
        row = {"venue":venue, "snapshots":len(costs), "mid_move_300ms_samples":len(df), "fee_bps_per_side":fees[venue]}
        move = (df.future_mid / df.mid - 1) * 1e4
        row["mid_move_300ms_bps_median"] = move.median()
        row["abs_mid_move_300ms_bps_median"] = move.abs().median()
        row["abs_mid_move_300ms_bps_p95"] = move.abs().quantile(.95)
        for n in (2000, 5000):
            book = pd.concat([costs[f"buy_slip_bps_{n}"], costs[f"sell_slip_bps_{n}"]]).dropna()
            row[f"book_slippage_bps_{n}_median"] = book.median()
            row[f"all_in_bps_{n}_median"] = book.median() + fees[venue]
        out.append(row)
    result = pd.DataFrame(out); hl, li = result.iloc[0], result.iloc[1]
    for n in (2000, 5000): result.loc[result.venue == "lighter", f"additional_vs_hl_bps_{n}"] = li[f"all_in_bps_{n}_median"] - hl[f"all_in_bps_{n}_median"]
    extras = [result.loc[result.venue == "lighter", f"additional_vs_hl_bps_{n}"].iloc[0] for n in (2000, 5000)]
    verdict = "INCONCLUSIVE" if any(pd.isna(x) for x in extras) else all(float(x) > 4.53 for x in extras)
    result.to_csv(run / "cost_report.csv", index=False)
    # Keep the collector dependency-free beyond pandas/pyarrow; `to_markdown`
    # would require the optional tabulate package.
    text = f"# BTC L2: Hyperliquid vs Lighter\n\nVerdict: additional Lighter all-in cost exceeds 4.53 bps for both $2k and $5k: **{verdict}**. Fees are per taker side (not round-trip).\n\n```csv\n{result.to_csv(index=False)}```\n"
    path = run / "cost_report.md"; path.write_text(text, encoding="utf-8"); return path


async def main_async(args: argparse.Namespace) -> None:
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run = args.output / session; run.mkdir(parents=True, exist_ok=False)
    market_id, lighter_fee = lighter_metadata()
    fees = {"hyperliquid":args.hl_taker_bps, "lighter":lighter_fee if args.lighter_taker_bps is None else args.lighter_taker_bps}
    (run / "run_config.json").write_text(json.dumps({"session":session,"market_id":market_id,"fees":fees,"duration_s":args.hours*3600,"started_utc_ms":utc_ms()}, indent=2), encoding="utf-8")
    (run / "time_sync.json").write_text(json.dumps({"lighter":http_clock_check(LIGHTER_META), "hyperliquid":http_clock_check("https://api.hyperliquid.xyz/info")}, indent=2), encoding="utf-8")
    events: Counter[str] = Counter(); stop = time.monotonic() + args.hours * 3600
    writers = {v:ImmutableWriter(run / v, v, session) for v in fees}
    try:
        await asyncio.gather(collect_hl(writers["hyperliquid"], stop, events), collect_lighter(writers["lighter"], market_id, stop, events))
    finally:
        for w in writers.values(): w.flush()
    quality = {v:check_rows(sorted((run / v).glob("*.parquet"))) for v in writers}
    quality["events"] = dict(events); (run / "quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(report(run, fees))


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--hours", type=float, default=2); p.add_argument("--output", type=Path, default=Path("runs")); p.add_argument("--hl-taker-bps", type=float, default=4.5); p.add_argument("--lighter-taker-bps", type=float)
    args = p.parse_args()
    if args.hours <= 0: p.error("--hours must be positive")
    asyncio.run(main_async(args))


if __name__ == "__main__": main()
