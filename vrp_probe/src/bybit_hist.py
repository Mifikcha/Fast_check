"""Bybit minute klines (index/mark/last) for BTCUSDT/ETHUSDT before F1 coverage, plus read-only access to F1 data.

Same request pattern as funding_carry_probe/src/download.kline_month, but writing under vrp_probe/data/raw
(F1 files are never written). From cfg.data.f1_local_from on, F1's clean parquet is read instead.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd

from .common import CLEAN, F1, RAW, Rest, log_event, now_utc, read_raw, write_once

KLINE = {"index": "/v5/market/index-price-kline", "mark": "/v5/market/mark-price-kline", "last": "/v5/market/kline"}


def kline_month(rest: Rest, base: str, series: str, sym: str, month: pd.Timestamp, stop: pd.Timestamp) -> None:
    path = RAW / "bybit" / "kline" / series / sym / f"{month:%Y-%m}.jsonl.gz"
    if path.exists():
        return
    end = min(month + pd.offsets.MonthBegin(1), stop)
    recs, t = [], month
    while t < end:
        hi = min(t + pd.Timedelta(minutes=999), end - pd.Timedelta(minutes=1))
        rec, js = rest.get(base + KLINE[series], {"category": "linear", "symbol": sym, "interval": 1,
                                                  "start": int(t.value // 10**6), "end": int(hi.value // 10**6), "limit": 1000})
        if js.get("retCode") != 0:
            raise RuntimeError(f"{series} {sym} {t}: {js.get('retCode')} {js.get('retMsg')}")
        recs.append(rec)
        t = hi + pd.Timedelta(minutes=1)
    write_once(path, recs)


def download(cfg: dict[str, Any], log=print) -> None:
    d = cfg["data"]
    rest = Rest(d["max_requests_per_s"])
    stop = pd.Timestamp(d["f1_local_from"], tz="UTC")
    months = pd.date_range(pd.Timestamp(d["start"], tz="UTC"), stop - pd.Timedelta(days=1), freq="MS")
    jobs = [(s, a["perp"], m) for m in months for a in cfg["assets"].values() for s in d["kline_series"]]
    done = failed = 0
    with ThreadPoolExecutor(16) as pool:
        futs = {pool.submit(kline_month, rest, d["bybit_rest"], s, sym, m, stop): (s, sym, m) for s, sym, m in jobs}
        for f in as_completed(futs):
            try:
                f.result()
                done += 1
            except Exception as exc:
                failed += 1
                log_event("kline_failed", job=str(futs[f]), error=repr(exc))
    log(f"{now_utc()} bybit klines ok={done} failed={failed} requests={rest.requests}")


def clean_klines(cfg: dict[str, Any]) -> None:
    """One parquet per series/symbol: own raw months + F1 clean minutes (read only), deduplicated on ts."""
    for series in cfg["data"]["kline_series"]:
        for a in cfg["assets"].values():
            sym = a["perp"]
            rows = []
            for p in sorted((RAW / "bybit" / "kline" / series / sym).glob("*.jsonl.gz")):
                for rec in read_raw(p):
                    rows += json.loads(rec["body"])["result"]["list"]
            own = pd.DataFrame([r[:5] for r in rows], columns=["ts", "open", "high", "low", "close"]).astype(float)
            own["ts"] = pd.to_datetime(own["ts"].astype("int64"), unit="ms", utc=True)
            f1 = pd.read_parquet(F1 / "data" / "clean" / "kline" / series / f"{sym}.parquet")[["ts", "open", "high", "low", "close"]]
            out = pd.concat([own, f1]).drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
            dst = CLEAN / "kline" / series / f"{sym}.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(dst, index=False)


def funding(cfg: dict[str, Any]) -> pd.DataFrame:
    """F1 clean funding (read only): symbol, ts, rate for the two perps."""
    f = pd.read_parquet(F1 / "data" / "clean" / "funding.parquet", columns=["symbol", "ts", "rate"])
    return f[f["symbol"].isin([a["perp"] for a in cfg["assets"].values()])].reset_index(drop=True)
