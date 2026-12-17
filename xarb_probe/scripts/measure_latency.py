"""Step 0 (only with the user's consent): latency from this computer to each venue. Public endpoints only, no keys.

Run from xarb_probe/: python scripts/measure_latency.py [--minutes-ws 1] [--rest-n 20]
- clock: SNTP offset to pool.ntp.org (5 queries; median offset, its spread) -> local clock correction
- REST: round-trip time of a light public GET (server time / ticker), n requests 1 s apart
- WS: delivery delay = local receive time (NTP-corrected) - exchange trade timestamp, BTC trades, `minutes-ws` per venue
Appends one row per (venue, kind) to logs/latency.csv with the run UTC; repeat at other times of day.
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import socket
import statistics
import struct
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import websockets

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "latency.csv"

REST = {
    "binance": "https://api.binance.com/api/v3/time", "binance-futures": "https://fapi.binance.com/fapi/v1/time",
    "bybit": "https://api.bybit.com/v5/market/time", "okx": "https://www.okx.com/api/v5/public/time",
    "bitget": "https://api.bitget.com/api/v2/public/time", "gate": "https://api.gateio.ws/api/v4/spot/time",
    "kucoin": "https://api.kucoin.com/api/v1/timestamp", "mexc": "https://api.mexc.com/api/v3/time",
    "htx": "https://api.huobi.pro/v1/common/timestamp", "bingx": "https://open-api.bingx.com/openApi/swap/v2/server/time",
    "coinbase": "https://api.exchange.coinbase.com/time", "kraken": "https://api.kraken.com/0/public/Time",
    "bitfinex": "https://api-pub.bitfinex.com/v2/platform/status", "bitstamp": "https://www.bitstamp.net/api/v2/ticker/btcusd/",
    "crypto-com": "https://api.crypto.com/exchange/v1/public/get-tickers?instrument_name=BTC_USDT",
    "upbit": "https://api.upbit.com/v1/ticker?markets=KRW-BTC", "dydx-v4": "https://indexer.dydx.trade/v4/time",
    "lighter": "https://mainnet.zklighter.elliot.ai/api/v1/orderBookOrders?market_id=1&limit=1",
    "hyperliquid": ("https://api.hyperliquid.xyz/info", b'{"type":"meta"}'),
}


def _iso_ms(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000


# venue -> (url, subscribe message or None, extractor(msg) -> list of exchange trade times in ms)
WS = {
    "binance": ("wss://stream.binance.com:9443/ws/btcusdt@trade", None, lambda m: [m["T"]] if "T" in m else []),
    "binance-futures": ("wss://fstream.binance.com/ws/btcusdt@trade", None, lambda m: [m["T"]] if "T" in m else []),
    "bybit": ("wss://stream.bybit.com/v5/public/linear", {"op": "subscribe", "args": ["publicTrade.BTCUSDT"]},
              lambda m: [x["T"] for x in m.get("data", [])] if m.get("topic") else []),
    "okx": ("wss://ws.okx.com:8443/ws/v5/public", {"op": "subscribe", "args": [{"channel": "trades", "instId": "BTC-USDT"}]},
            lambda m: [int(x["ts"]) for x in m.get("data", [])]),
    "bitget": ("wss://ws.bitget.com/v2/ws/public", {"op": "subscribe", "args": [{"instType": "SPOT", "channel": "trade", "instId": "BTCUSDT"}]},
               lambda m: [int(x["ts"]) for x in m.get("data", [])] if m.get("action") == "update" else []),
    "gate": ("wss://api.gateio.ws/ws/v4/", {"time": 0, "channel": "spot.trades", "event": "subscribe", "payload": ["BTC_USDT"]},
             lambda m: [float(m["result"]["create_time_ms"])] if m.get("event") == "update" else []),
    "coinbase": ("wss://ws-feed.exchange.coinbase.com", {"type": "subscribe", "product_ids": ["BTC-USD"], "channels": ["matches"]},
                 lambda m: [_iso_ms(m["time"])] if m.get("type") == "match" else []),
    "kraken": ("wss://ws.kraken.com/v2", {"method": "subscribe", "params": {"channel": "trade", "symbol": ["BTC/USD"]}},
               lambda m: [_iso_ms(x["timestamp"]) for x in m.get("data", [])] if m.get("channel") == "trade" and m.get("type") == "update" else []),
    "hyperliquid": ("wss://api.hyperliquid.xyz/ws", {"method": "subscribe", "subscription": {"type": "trades", "coin": "BTC"}},
                    lambda m: [x["time"] for x in m.get("data", [])] if m.get("channel") == "trades" else []),
    "dydx-v4": ("wss://indexer.dydx.trade/v4/ws", {"type": "subscribe", "channel": "v4_trades", "id": "BTC-USD"},
                lambda m: [_iso_ms(x["createdAt"]) for x in m.get("contents", {}).get("trades", [])] if m.get("type") == "channel_data" else []),
}


def sntp_offset(host: str = "pool.ntp.org") -> tuple[float, float]:
    """(offset_ms, round_trip_ms): server time - local time, by the standard four-timestamp formula."""
    pkt = b"\x1b" + 47 * b"\0"
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(5)
        t1 = time.time()
        s.sendto(pkt, (host, 123))
        data, _ = s.recvfrom(48)
        t4 = time.time()
    f = lambda sec, frac: sec - 2208988800 + frac / 2 ** 32
    t2 = f(*struct.unpack("!II", data[32:40]))
    t3 = f(*struct.unpack("!II", data[40:48]))
    return ((t2 - t1) + (t3 - t4)) / 2 * 1000, ((t4 - t1) - (t3 - t2)) * 1000


def rest_rtt(url, n: int, keepalive: bool = False) -> list[float]:
    """keepalive: one persistent HTTPS connection (as a trading client keeps); the first request (handshake) is dropped."""
    out = []
    u, body = url if isinstance(url, tuple) else (url, None)
    p = urllib.parse.urlsplit(u)
    conn = http.client.HTTPSConnection(p.netloc, timeout=10) if keepalive else None
    hdr = {"User-Agent": "xarb-probe/X1", "Content-Type": "application/json"}
    for i in range(n + keepalive):
        t = time.perf_counter()
        try:
            if keepalive:
                conn.request("POST" if body else "GET", p.path + ("?" + p.query if p.query else ""), body=body, headers=hdr)
                conn.getresponse().read()
            else:
                with urllib.request.urlopen(urllib.request.Request(u, data=body, headers=hdr), timeout=10) as r:
                    r.read()
            if not (keepalive and i == 0):
                out.append((time.perf_counter() - t) * 1000)
        except Exception:
            out.append(np.nan)
            if keepalive:
                conn.close()
                conn = http.client.HTTPSConnection(p.netloc, timeout=10)
        time.sleep(1)
    return out


async def ws_delay(url, sub, ext, seconds: float, offset_ms: float) -> list[float]:
    out = []
    async with websockets.connect(url, max_size=2 ** 22, open_timeout=15) as ws:
        if sub is not None:
            await ws.send(json.dumps(sub))
        end = time.time() + seconds
        while time.time() < end:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, end - time.time()))
            except asyncio.TimeoutError:
                break
            now = time.time() * 1000 + offset_ms
            try:
                m = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if isinstance(m, dict):
                out += [now - float(t) for t in ext(m)]
    return out


def q(v) -> dict:
    a = np.array([x for x in v if x == x])
    return {"n": len(a), "median_ms": float(np.median(a)) if len(a) else np.nan,
            "p90_ms": float(np.quantile(a, 0.9)) if len(a) else np.nan, "p99_ms": float(np.quantile(a, 0.99)) if len(a) else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes-ws", type=float, default=1.0)
    ap.add_argument("--rest-n", type=int, default=20)
    ap.add_argument("--keepalive", action="store_true")
    a = ap.parse_args()
    run = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ntp = [sntp_offset() for _ in range(5)]
    off = statistics.median(o for o, _ in ntp)
    rows = [{"run_utc": run, "venue": "ntp", "kind": "clock_offset", "n": 5, "median_ms": off,
             "p90_ms": max(o for o, _ in ntp) - min(o for o, _ in ntp), "p99_ms": statistics.median(d for _, d in ntp)}]
    for v, u in REST.items():
        rows.append({"run_utc": run, "venue": v, "kind": "rest_rtt_keepalive" if a.keepalive else "rest_rtt", **q(rest_rtt(u, a.rest_n, a.keepalive))})
        print(rows[-1], flush=True)
    for v, (u, sub, ext) in (WS.items() if a.minutes_ws > 0 else []):
        try:
            d = asyncio.run(ws_delay(u, sub, ext, a.minutes_ws * 60, off))
        except Exception as e:                 # a venue that refuses the connection is recorded, not fatal
            d = []
            print(v, "ws error:", e, flush=True)
        rows.append({"run_utc": run, "venue": v, "kind": "ws_delivery", **q(d)})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)


if __name__ == "__main__":
    main()
