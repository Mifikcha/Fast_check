"""MOEX ISS loaders: series list, specs, daily history, 1-min candles; contract chain with the 5-day roll.

Raw responses are immutable gzip files under data/raw/iss (one file per page); a rerun reads them back
instead of downloading. Every date passes `common.guard`, so the M2 holdout is never requested.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import CLEAN, RAW, Http, guard, read_raw, research_end, write_raw

ISS = "https://iss.moex.com/iss/"
MONTH_CODES = "FGHJKMNQUVXZ"


def fetch(http: Http, url: str, raw: Path) -> dict[str, Any]:
    if not raw.exists():
        body = http.get(url)
        if body is None:
            raise FileNotFoundError(url)
        write_raw(raw, url, body)
    return json.loads(read_raw(raw)["body"])


def _table(block: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(block["data"], columns=block["columns"])


def series(http: Http) -> pd.DataFrame:
    d = fetch(http, ISS + "statistics/engines/futures/markets/forts/series.json?iss.meta=off&show_expired=1",
              RAW / "iss" / "series_show_expired.json.gz")
    return _table(d["series"])


def description(http: Http, secid: str) -> dict[str, str]:
    d = fetch(http, ISS + f"securities/{secid}.json?iss.meta=off", RAW / "iss" / "description" / f"{secid}.json.gz")
    t = _table(d["description"])
    return dict(zip(t["name"], t["value"]))


def specs(http: Http) -> pd.DataFrame:
    """Listed futures today: MINSTEP, STEPPRICE, LOTVOLUME, INITIALMARGIN (structural parameters only)."""
    d = fetch(http, ISS + "engines/futures/markets/forts/securities.json?iss.meta=off&iss.only=securities",
              RAW / "iss" / "forts_specs.json.gz")
    return _table(d["securities"])


def contracts(ser: pd.DataFrame, asset: str, prefix: str, start: str) -> pd.DataFrame:
    """Outright contracts of one asset (no calendar spreads) expiring on or after `start`."""
    pat = re.compile(rf"^{re.escape(prefix)}[{MONTH_CODES}]\d$")
    s = ser[(ser["asset_code"] == asset) & ser["secid"].map(lambda x: bool(pat.match(str(x))))].copy()
    s["expiration_date"] = pd.to_datetime(s["expiration_date"])
    return s[s["expiration_date"] >= pd.Timestamp(start)].sort_values("expiration_date").reset_index(drop=True)


def history(http: Http, secid: str, start: str, end: str, cfg: dict[str, Any], *,
            path: str = "futures/markets/forts", board: str | None = "RFUD") -> pd.DataFrame:
    """Daily history (all boards), one raw file per (year, page). `end` is clipped by the holdout guard."""
    a, b = pd.Timestamp(start), min(pd.Timestamp(end), research_end(cfg))
    frames = []
    for year in range(a.year, b.year + 1):
        f, t = max(a, pd.Timestamp(f"{year}-01-01")), min(b, pd.Timestamp(f"{year}-12-31"))
        if f > t:
            continue
        guard(t, cfg)
        pos = 0
        while True:
            url = (ISS + f"history/engines/{path}/securities/{secid}.json?iss.meta=off&from={f.date()}&till={t.date()}"
                   f"&start={pos}")
            d = fetch(http, url, RAW / "iss" / "history" / path.replace("/", "_") / secid / f"{f.date()}_{t.date()}_p{pos}.json.gz")
            page = _table(d["history"])
            frames.append(page)
            cur = _table(d["history.cursor"]).iloc[0] if "history.cursor" in d else None
            pos += len(page)
            if cur is None or pos >= int(cur["TOTAL"]) or page.empty:
                break
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if out.empty:
        return out
    out["TRADEDATE"] = pd.to_datetime(out["TRADEDATE"])
    if board and "BOARDID" in out:
        out = out[out["BOARDID"] == board]
    return out.drop_duplicates(["TRADEDATE", "SECID"] + (["BOARDID"] if "BOARDID" in out else [])).sort_values("TRADEDATE")


def candles(http: Http, secid: str, start: pd.Timestamp, end: pd.Timestamp, cfg: dict[str, Any], *,
            path: str = "futures/markets/forts") -> pd.DataFrame:
    """1-min candles for [start, end] (dates, inclusive), one raw file per (month chunk, 500-row page)."""
    guard(end, cfg)
    frames = []
    for m in pd.period_range(start, end, freq="M"):
        f, t = max(start, m.start_time.normalize()), min(end, m.end_time.normalize())
        pos = 0
        while True:
            url = (ISS + f"engines/{path}/securities/{secid}/candles.json?iss.meta=off&interval=1"
                   f"&from={f.date()}&till={t.date()}&start={pos}")
            d = fetch(http, url, RAW / "iss" / "candles1" / secid / f"{f.date()}_{t.date()}_p{pos}.json.gz")
            page = _table(d["candles"])
            frames.append(page)
            pos += len(page)
            if len(page) < 500:
                break
    out = pd.concat(frames, ignore_index=True)
    out["begin"] = pd.to_datetime(out["begin"])
    out = out[(out["begin"] >= start) & (out["begin"] < end + pd.Timedelta(days=1))]
    return out.drop_duplicates("begin").sort_values("begin").reset_index(drop=True)


def roll_dates(chain: pd.DataFrame, calendar: pd.DatetimeIndex, k: int) -> pd.Series:
    """Switch day of each contract: k trading days before its expiry (business days past the calendar end)."""
    out = {}
    for secid, exp in zip(chain["secid"], chain["expiration_date"]):
        if exp <= calendar[-1]:
            i = calendar.searchsorted(exp)
            out[secid] = calendar[max(i - k, 0)]
        else:
            # shortcut: holidays unknown after the last observed day; plain business days there
            out[secid] = exp - pd.offsets.BDay(k)
    return pd.Series(out)


def active_windows(chain: pd.DataFrame, rolls: pd.Series, start: str, end: str) -> pd.DataFrame:
    """[from, till] dates when each contract is the front one: previous roll <= day < own roll."""
    rows, prev = [], pd.Timestamp(start)
    for secid in chain["secid"]:
        r = rolls[secid]
        f, t = max(prev, pd.Timestamp(start)), min(r - pd.Timedelta(days=1), pd.Timestamp(end))
        if f <= t:
            rows.append({"secid": secid, "from": f, "till": t})
        prev = max(prev, r)
        if prev > pd.Timestamp(end):
            break
    return pd.DataFrame(rows)


def save(df: pd.DataFrame, name: str) -> Path:
    p = CLEAN / name
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return p


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(CLEAN / name)


def tick_bps(price: Any, minstep: float) -> np.ndarray:
    return 1e4 * minstep / np.asarray(price, float)


# --------------------------------------------------------------------------- orchestration

def _hist_span(exp: pd.Timestamp, start: str) -> tuple[str, str]:
    return str(max(pd.Timestamp(start), exp - pd.Timedelta(days=500)).date()), str(exp.date())


def quarterly_daily(http: Http, cfg: dict[str, Any], name: str, ser: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(daily history of every contract, chain with roll dates and active windows)."""
    q, start, end = cfg["quarterly"][name], cfg["periods"]["research"][0], cfg["periods"]["research"][1]
    chain = contracts(ser, q["asset"], q["prefix"], start)
    hist = []
    for secid, exp in zip(chain["secid"], chain["expiration_date"]):
        a, b = _hist_span(exp, start)
        if pd.Timestamp(a) <= research_end(cfg):
            hist.append(history(http, secid, a, b, cfg))
    daily = pd.concat([h for h in hist if not h.empty], ignore_index=True)
    calendar = pd.DatetimeIndex(sorted(daily.loc[daily["VOLUME"] > 0, "TRADEDATE"].unique()))
    rolls = roll_dates(chain, calendar, cfg["roll_trading_days_before_expiry"])
    windows = active_windows(chain, rolls, start, end)
    chain = chain.merge(windows, on="secid", how="left").assign(roll_date=lambda d: d["secid"].map(rolls))
    return daily, chain


def perp_daily(http: Http, cfg: dict[str, Any], secid: str) -> pd.DataFrame:
    return history(http, secid, cfg["periods"]["research"][0], cfg["periods"]["research"][1], cfg)


def chain_candles(http: Http, cfg: dict[str, Any], windows: pd.DataFrame) -> pd.DataFrame:
    frames = [candles(http, s, f, t, cfg).assign(secid=s) for s, f, t in zip(windows["secid"], windows["from"], windows["till"])]
    return pd.concat([f for f in frames if not f.empty], ignore_index=True)


def turnover(http: Http, cfg: dict[str, Any], ser: pd.DataFrame) -> pd.DataFrame:
    """Add rule input: VALUE (RUB) over the turnover window for the base list and new perpetual candidates."""
    a, b = cfg["add_rule"]["turnover_window"]
    rows = []
    for name, q in cfg["quarterly"].items():
        ch = contracts(ser, q["asset"], q["prefix"], a)
        v = sum(history(http, s, a, b, cfg)["VALUE"].sum() for s in ch["secid"] if s)
        rows.append({"instrument": name, "kind": "quarterly", "value_rub": float(v)})
    perps = ser[ser["expiration_date"].astype(str).str.startswith("2100") & ~ser["secid"].str.endswith("_CLT")]
    for secid, first in zip(perps["secid"], perps["start_date"]):
        base = secid in cfg["perpetual"]
        if not base and str(first) >= a:
            continue                     # listed inside or after the window: no full quarter of turnover
        rows.append({"instrument": secid, "kind": "perpetual" if base else "candidate",
                     "value_rub": float(history(http, secid, a, b, cfg)["VALUE"].sum())})
    t = pd.DataFrame(rows)
    median = t.loc[t["kind"] != "candidate", "value_rub"].median()
    t["median_base"] = median
    t["added"] = (t["kind"] == "candidate") & (t["value_rub"] >= median)
    keep = t[t["added"]].nlargest(cfg["add_rule"]["max_add"], "value_rub").index
    t["added"] = t.index.isin(keep)
    return t.sort_values("value_rub", ascending=False)


def spot_daily(http: Http, cfg: dict[str, Any], spec: dict[str, Any]) -> pd.DataFrame:
    a, b = cfg["periods"]["research"]
    path = f"{spec['engine']}/markets/{spec['market']}"
    return history(http, spec["secid"], str((pd.Timestamp(a) - pd.Timedelta(days=10)).date()), b, cfg,
                   path=path, board=spec.get("board"))
