"""Step 1-2: universe with spot pairs and resumable raw download (public Bybit REST only).

Raw files are immutable: each is written once, atomically, and skipped if it already exists.
One file = one symbol/series/month (a .jsonl.gz of the API answers exactly as received).
"""

from __future__ import annotations

import gzip
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import CLEAN, RAW, ROOT, Rest, now_utc, periods

KLINE = {  # series -> (path, category)
    "premium": ("/v5/market/premium-index-price-kline", "linear"),
    "index": ("/v5/market/index-price-kline", "linear"),
    "mark": ("/v5/market/mark-price-kline", "linear"),
    "last": ("/v5/market/kline", "linear"),
    "spot": ("/v5/market/kline", "spot"),
}


def _write_once(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _call(rest: Rest, path: str, params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    body = rest.get(path, params)
    parsed = json.loads(body)
    if parsed.get("retCode") != 0:
        raise RuntimeError(f"{path} {params}: {parsed.get('retCode')} {parsed.get('retMsg')}")
    return {"path": path, "params": params, "received_utc": now_utc(), "body": body}, parsed["result"]


def read_raw(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# --------------------------------------------------------------------------- instruments / universe

def instruments(rest: Rest) -> dict[str, pd.DataFrame]:
    out = {}
    for cat in ("linear", "spot"):
        path = RAW / "instruments" / f"{cat}.jsonl.gz"
        if not path.exists():
            recs, cursor = [], ""
            while True:
                params = {"category": cat, "limit": 1000} | ({"cursor": cursor} if cursor else {})
                rec, res = _call(rest, "/v5/market/instruments-info", params)
                recs.append(rec)
                cursor = res.get("nextPageCursor") or ""
                if not cursor:
                    break
            _write_once(path, recs)
        rows = [r for rec in read_raw(path) for r in json.loads(rec["body"])["result"]["list"]]
        out[cat] = pd.DataFrame(rows)
    return out


def build_universe(cfg: dict[str, Any], inst: dict[str, pd.DataFrame], rest: Rest) -> pd.DataFrame:
    stage4 = (ROOT / cfg["universe"]["stage4_universe_csv"]).resolve()
    if not stage4.exists():
        raise FileNotFoundError(f"{stage4} missing; fallback universe is not implemented (not needed here)")
    u = pd.read_csv(stage4)
    u = u[u["turnover_rank"].notna()].sort_values("turnover_rank")[["symbol", "turnover24h", "turnover_rank"]]
    lin = inst["linear"].set_index("symbol")
    spot = inst["spot"]
    spot = spot[(spot["quoteCoin"] == "USDT") & (spot["status"] == "Trading")].set_index("baseCoin")
    rows = []
    for sym in u["symbol"]:
        row = {"symbol": sym, "spot_symbol": None, "multiplier": 1, "reason": ""}
        if sym not in lin.index:
            row["reason"] = "perp no longer listed"
        else:
            base = lin.at[sym, "baseCoin"]
            m = re.fullmatch(r"(1000000|10000|1000|100|10)(.+)", base)
            cands = [(base, 1)] + ([(m.group(2), int(m.group(1)))] if m else [])
            hit = next(((b, k) for b, k in cands if b in spot.index), None)
            if hit is None:
                row["reason"] = "no USDT spot pair on Bybit"
            else:
                row["spot_symbol"], row["multiplier"] = spot.at[hit[0], "symbol"], hit[1]
                for col in ("fundingInterval", "upperFundingRate", "lowerFundingRate", "launchTime"):
                    row[col] = lin.at[sym, col]
        rows.append(row)
    out = pd.DataFrame(rows).merge(u, on="symbol")
    # multiplier sanity check on one recent minute (e.g. 1000PEPE perp must be ~1000 x PEPE spot)
    tol = float(cfg["universe"]["spot_multiplier_max_rel_dev"])
    for i, r in out[out["spot_symbol"].notna()].iterrows():
        # same closed minute on both legs (end = 2 min ago); an empty answer -> NaN -> dropped below
        end = int(pd.Timestamp.now(tz="UTC").floor("min").value // 10**6) - 2 * 60_000
        p, s = (_call(rest, "/v5/market/kline", {"category": c, "symbol": s_, "interval": 1, "end": end, "limit": 1})[1]["list"]
                for c, s_ in (("linear", r.symbol), ("spot", r.spot_symbol)))
        out.loc[i, "price_ratio_dev"] = float(p[0][4]) / (r.multiplier * float(s[0][4])) - 1 if p and s else np.nan
        if not abs(out.loc[i, "price_ratio_dev"]) <= tol:
            out.loc[i, ["spot_symbol", "reason"]] = [None, f"spot price mismatch ({out.loc[i, 'price_ratio_dev']:+.2%}): different asset?"]
    out["has_spot"] = out["spot_symbol"].notna()
    for col in ("fundingInterval", "upperFundingRate", "lowerFundingRate", "launchTime"):
        out[col] = pd.to_numeric(out[col])
    CLEAN.mkdir(parents=True, exist_ok=True)
    out.to_parquet(CLEAN / "universe.parquet", index=False)
    return out


# --------------------------------------------------------------------------- funding / klines

def funding_history(rest: Rest, sym: str, end_ms: int, limit: int) -> None:
    path = RAW / "funding" / f"{sym}.jsonl.gz"
    if path.exists():
        return
    recs, end = [], end_ms
    while True:  # docs: startTime alone is an error; endTime alone pages back 200 records at a time
        rec, res = _call(rest, "/v5/market/funding/history", {"category": "linear", "symbol": sym, "endTime": end, "limit": limit})
        recs.append(rec)
        if not res["list"]:
            break
        end = min(int(x["fundingRateTimestamp"]) for x in res["list"]) - 1
    _write_once(path, recs)


def premium_earliest(rest: Rest, sym: str, end_ms: int) -> None:
    """Daily premium-index candles back to the empty answer: how deep the history goes."""
    path = RAW / "premium_daily" / f"{sym}.jsonl.gz"
    if path.exists():
        return
    recs, end = [], end_ms
    while True:
        rec, res = _call(rest, KLINE["premium"][0], {"category": "linear", "symbol": sym, "interval": "D", "end": end, "limit": 1000})
        recs.append(rec)
        if not res["list"]:
            break
        end = min(int(x[0]) for x in res["list"]) - 1
    _write_once(path, recs)


def kline_month(rest: Rest, series: str, sym: str, month_start: pd.Timestamp, stop: pd.Timestamp, limit: int) -> None:
    path = RAW / "kline" / series / sym / f"{month_start:%Y-%m}.jsonl.gz"
    if path.exists():
        return
    api_path, cat = KLINE[series]
    month_end = min(month_start + pd.offsets.MonthBegin(1), stop)
    recs, t = [], month_start
    while t < month_end:
        hi = min(t + pd.Timedelta(minutes=limit - 1), month_end - pd.Timedelta(minutes=1))
        params = {"category": cat, "symbol": sym, "interval": 1, "start": int(t.value // 10**6),
                  "end": int(hi.value // 10**6), "limit": limit}
        recs.append(_call(rest, api_path, params)[0])
        t = hi + pd.Timedelta(minutes=1)
    _write_once(path, recs)


def download_all(cfg: dict[str, Any], log=print) -> None:
    rest = Rest(cfg["api"])
    inst = instruments(rest)
    uni = build_universe(cfg, inst, rest)
    log(f"universe: {len(uni)} symbols, with spot: {int(uni.has_spot.sum())}")
    p = periods(cfg)
    end_ms = int(p["end"].value // 10**6) - 1
    keep = uni[uni.has_spot]
    jobs = []
    for r in keep.itertuples():
        jobs.append((funding_history, (rest, r.symbol, end_ms, cfg["api"]["funding_limit"])))
        jobs.append((premium_earliest, (rest, r.symbol, end_ms)))
    months = pd.date_range(p["start"], p["end"] - pd.Timedelta(minutes=1), freq="MS")
    for m in months:
        for r in keep.itertuples():
            for series in cfg["kline_series"]:
                sym = r.spot_symbol if series == "spot" else r.symbol
                jobs.append((kline_month, (rest, series, sym, m, p["end"], cfg["api"]["kline_limit"])))
    done = failed = 0
    with ThreadPoolExecutor(int(cfg["api"]["threads"])) as pool:
        futures = {pool.submit(fn, *args): (fn.__name__, args[1:4]) for fn, args in jobs}
        for fut in as_completed(futures):
            try:
                fut.result()
                done += 1
            except Exception as exc:  # keep going; a re-run fills what is missing
                failed += 1
                log(f"FAILED {futures[fut]}: {exc}")
            if (done + failed) % 200 == 0:
                log(f"{now_utc()} jobs {done + failed}/{len(jobs)} failed={failed} requests={rest.requests}")
    log(f"download finished: ok={done} failed={failed} requests={rest.requests}")
