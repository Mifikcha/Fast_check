"""Stage M3 data: MOEX front contracts to the control end (M1 loaders), Bybit PAXGUSDT perpetual 1-min klines and
funding, second sources for the check days (Bybit spot, Binance spot archive), FRED daily, live order book snapshots.

Raw responses are immutable gzip files (M1 `write_raw`); new M3 files go to data/raw/m3 and data/clean/m3, M1/M2
files are only read. Public GET only, no keys.
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from typing import Any

import pandas as pd

from . import cbr, iss
from .common import CLEAN, RAW, Http, load_config, read_raw, write_raw

M3_RAW, M3_CLEAN = RAW / "m3", CLEAN / "m3"
BYBIT = "https://api.bybit.com/v5/market/"
MOEX_NAMES = ("GD", "Si", "CR", "BR")          # quarterly / monthly front chains
PERPS = ("GLDRUBF", "USDRUBF")


def iss_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """M1 loader config with the M3 span; holdout of M3 is guarded at evaluation time, not at download."""
    m1, _ = load_config()
    return {**m1, "periods": {"research": [cfg["periods"]["data_start"], cfg["periods"]["control"][1]],
                              "holdout_start": "2100-01-01"}}


def _json(http: Http, url: str, raw) -> Any:
    if not raw.exists():
        body = http.get(url)
        if body is None:
            raise FileNotFoundError(url)
        write_raw(raw, url, body)
    return json.loads(read_raw(raw)["body"])


def moex(http: Http, cfg: dict[str, Any]) -> None:
    mc = iss_cfg(cfg)
    ser = iss.series(http)
    for name in MOEX_NAMES:
        daily, chain = iss.quarterly_daily(http, mc, name, ser)
        windows = chain.dropna(subset=["from"])[["secid", "from", "till"]]
        iss.save(daily, f"m3/daily_{name}.parquet")
        iss.save(chain, f"m3/chain_{name}.parquet")
        iss.save(iss.chain_candles(http, mc, windows), f"m3/candles_{name}.parquet")
        print(name, "done", flush=True)
    a, b = mc["periods"]["research"]
    for secid in PERPS:
        iss.save(iss.history(http, secid, a, b, mc), f"m3/daily_{secid}.parquet")
        iss.save(iss.candles(http, secid, pd.Timestamp(a), pd.Timestamp(b), mc).assign(secid=secid),
                 f"m3/candles_{secid}.parquet")
        print(secid, "done", flush=True)
    rates = pd.concat([cbr.iss_index(http, "RUSFAR", mc), cbr.fred(http, "SOFR", mc)], axis=1)
    iss.save(rates.rename_axis("date").reset_index(), "m3/rates.parquet")
    for p in cfg["pairs"].values():
        if p["external"]["source"] == "fred_daily":
            s = p["external"]["series"]
            iss.save(cbr.fred(http, s, mc).rename_axis("date").reset_index(), f"m3/fred_{s}.parquet")


def bybit_klines(http: Http, category: str, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """1-min klines [start, end), UTC; one raw file per 1000-minute window."""
    frames, t = [], int(start.value // 10**6)
    stop = int(end.value // 10**6)
    while t < stop:
        e = min(t + 1000 * 60_000, stop) - 1
        url = f"{BYBIT}kline?category={category}&symbol={symbol}&interval=1&start={t}&end={e}&limit=1000"
        d = _json(http, url, M3_RAW / f"bybit_{category}_{symbol}" / f"{t}.json.gz")
        if d.get("retCode") != 0:
            raise RuntimeError(f"{url}: {d.get('retMsg')}")
        frames.append(pd.DataFrame(d["result"]["list"], columns=["ts", "open", "high", "low", "close", "volume", "turnover"]))
        t = e + 1
    out = pd.concat(frames, ignore_index=True).astype(float)
    out["ts"] = pd.to_datetime(out["ts"].astype("int64"), unit="ms")
    return out.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def bybit_funding(http: Http, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frames, t, stop, step = [], int(start.value // 10**6), int(end.value // 10**6), 200 * 4 * 3_600_000  # 4h interval since 2025
    while t < stop:
        e = min(t + step, stop) - 1
        url = f"{BYBIT}funding/history?category=linear&symbol={symbol}&startTime={t}&endTime={e}&limit=200"
        d = _json(http, url, M3_RAW / f"bybit_funding_w800h_{symbol}" / f"{t}.json.gz")
        frames.append(pd.DataFrame(d["result"]["list"]))
        t = e + 1
    out = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({"ts": pd.to_datetime(out["fundingRateTimestamp"].astype("int64"), unit="ms"),
                        "rate": out["fundingRate"].astype(float)})
    return out.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def binance_day(http: Http, symbol: str, day: str) -> pd.DataFrame:
    url = f"https://data.binance.vision/data/spot/daily/klines/{symbol}/1m/{symbol}-1m-{day}.zip"
    raw = M3_RAW / "binance" / f"{symbol}-1m-{day}.zip"
    if not raw.exists():
        body = http.get(url)
        if body is None:
            raise FileNotFoundError(url)
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(body)
    with zipfile.ZipFile(raw) as z:
        df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None).iloc[:, :6]
    df.columns = ["ts", "open", "high", "low", "close", "volume"]
    unit = "us" if df["ts"].iloc[0] > 1e14 else "ms"          # Binance switched spot archives to microseconds in 2025
    df["ts"] = pd.to_datetime(df["ts"], unit=unit)
    return df


def orderbook_snapshots(http: Http, symbol: str, n: int = 12, pause_s: float = 5.0) -> pd.DataFrame:
    rows = []
    for _ in range(n):
        d = json.loads(http.get(f"{BYBIT}orderbook?category=linear&symbol={symbol}&limit=1"))["result"]
        bid, ask = float(d["b"][0][0]), float(d["a"][0][0])
        rows.append({"ts_ms": d["ts"], "bid": bid, "ask": ask, "spread_bps": 1e4 * (ask - bid) / ((ask + bid) / 2)})
        time.sleep(pause_s)
    return pd.DataFrame(rows)


def external(http: Http, cfg: dict[str, Any]) -> None:
    a = pd.Timestamp("2022-03-14")
    b = pd.Timestamp(cfg["periods"]["control"][1]) + pd.Timedelta(days=1)
    M3_CLEAN.mkdir(parents=True, exist_ok=True)
    bybit_klines(http, "linear", "PAXGUSDT", a, b).to_parquet(M3_CLEAN / "paxg_perp_1m.parquet", index=False)
    bybit_funding(http, "PAXGUSDT", a, b).to_parquet(M3_CLEAN / "paxg_funding.parquet", index=False)
    checks = []
    for day in cfg["second_source"]["check_days"]:
        d0 = pd.Timestamp(day)
        sp = bybit_klines(http, "spot", "PAXGUSDT", d0, d0 + pd.Timedelta(days=1)).assign(src="bybit_spot")
        bn = binance_day(http, "PAXGUSDT", day).assign(src="binance_spot")
        checks.append(pd.concat([sp, bn], ignore_index=True).assign(day=day))
    pd.concat(checks, ignore_index=True)[["day", "src", "ts", "close", "volume"]].to_parquet(
        M3_CLEAN / "second_source.parquet", index=False)
