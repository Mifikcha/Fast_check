"""Raw API answers -> parquet: Deribit trades (07-09 UTC windows), DVOL, delivery prices; Bybit minute klines; RV."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from . import bybit_hist
from .common import CLEAN, RAW, read_raw

MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def parse_instrument(name: str) -> tuple[pd.Timestamp, float, str]:
    """BTC-24NOV23-37500-P -> (2023-11-24 08:00 UTC, 37500.0, 'P'). Deribit options expire at 08:00 UTC."""
    _, exp, k, cp = name.split("-")
    day, mon, yr = int(exp[:-5]), MONTHS[exp[-5:-2]], 2000 + int(exp[-2:])
    return pd.Timestamp(year=yr, month=mon, day=day, hour=8, tz="UTC"), float(k.replace("d", ".")), cp


def trades(cur: str) -> pd.DataFrame:
    rows = []
    for p in sorted((RAW / "deribit" / "trades" / cur).glob("*.jsonl.gz")):
        for rec in read_raw(p):
            rows += json.loads(rec["body"])["result"]["trades"]
    df = pd.DataFrame(rows)
    n_raw = len(df)
    df = df.drop_duplicates("trade_id")
    df.attrs["duplicates"] = n_raw - len(df)
    parsed = [parse_instrument(n) for n in df["instrument_name"]]
    df["expiry"] = pd.DatetimeIndex([x[0] for x in parsed])
    df["strike"] = [x[1] for x in parsed]
    df["cp"] = [x[2] for x in parsed]
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["block"] = df["block_trade_id"].notna() if "block_trade_id" in df else False
    keep = ["ts", "trade_id", "instrument_name", "expiry", "strike", "cp", "price", "iv", "mark_price", "index_price",
            "amount", "direction", "block"]
    return df[keep].sort_values(["ts", "trade_id"]).reset_index(drop=True)


def dvol(cur: str) -> pd.DataFrame:
    rows = [r for rec in read_raw(RAW / "deribit" / "dvol" / f"{cur}.jsonl.gz") for r in json.loads(rec["body"])["result"]["data"]]
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"]).drop_duplicates("ts")
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.sort_values("ts").reset_index(drop=True)


def delivery(index_name: str) -> pd.DataFrame:
    rows = [r for rec in read_raw(RAW / "deribit" / "delivery" / f"{index_name}.jsonl.gz") for r in json.loads(rec["body"])["result"]["data"]]
    df = pd.DataFrame(rows).drop_duplicates("date")
    df["ts"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC") + pd.Timedelta(hours=8)
    return df[["ts", "delivery_price"]].sort_values("ts").reset_index(drop=True)


def five_min_index(sym: str) -> pd.Series:
    k = pd.read_parquet(CLEAN / "kline" / "index" / f"{sym}.parquet", columns=["ts", "close"]).set_index("ts")["close"]
    # close of the minute starting at 07:59 is the price at 08:00 -> label 5-min prices by end of minute
    k.index = k.index + pd.Timedelta(minutes=1)
    return k[k.index.minute % 5 == 0]


def realized(px: pd.Series, starts: pd.DatetimeIndex, days: int) -> pd.Series:
    """sigma_RV = sqrt(sum of squared 5-min log returns over [t, t+days] * 365 / days); NaN if >5% of points missing."""
    lr = np.log(px).diff()
    cs = lr.pow(2).cumsum()
    cnt = lr.notna().cumsum()
    out = {}
    need = days * 288
    for t in starts:
        e = t + pd.Timedelta(days=days)
        if t not in cs.index or e not in cs.index:
            out[t] = np.nan
            continue
        n = cnt[e] - cnt[t]
        out[t] = np.sqrt((cs[e] - cs[t]) * 365 / days) if n >= 0.95 * need else np.nan
    return pd.Series(out)


def clean_all(cfg: dict[str, Any], log=print) -> None:
    bybit_hist.clean_klines(cfg)
    out = CLEAN / "deribit"
    out.mkdir(parents=True, exist_ok=True)
    for cur, a in cfg["assets"].items():
        t = trades(cur)
        t.to_parquet(out / f"trades_{cur}.parquet", index=False)
        (out / f"trades_{cur}.meta.json").write_text(json.dumps({"duplicates_dropped": t.attrs.get("duplicates", 0), "rows": len(t)}))
        dvol(cur).to_parquet(out / f"dvol_{cur}.parquet", index=False)
        delivery(a["index_name"]).to_parquet(out / f"delivery_{cur}.parquet", index=False)
        log(f"clean {cur}: trades={len(t)}")
