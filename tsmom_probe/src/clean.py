"""Raw files -> clean panels per exchange; causal weekly universe.

Panels (parquet, one per exchange): daily close / quote volume by candle-open date (NaN on days without trading),
hourly open / close (NaN in hours without trading), funding settlements (hour-floored), hourly mark open (Binance).
A day or hour "trades" when its quote volume is > 0: after a delisting the Binance archive keeps flat zero-volume candles.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from . import binance
from .common import CLEAN, REPO

D = pd.Timedelta(days=1)


def mondays(cfg: dict[str, Any], start: str | None = None, end: str | None = None) -> pd.DatetimeIndex:
    return pd.date_range(start or cfg["segments"]["dev"][0], end or cfg["segments"]["holdout"][1], freq="W-MON", tz="UTC")


# --------------------------------------------------------------------------- daily (universe and signal)

def daily_binance() -> dict[str, pd.DataFrame]:
    syms = sorted(p.name for p in (binance.BIN / "klines_1d").iterdir())
    with ThreadPoolExecutor(8) as ex:
        frames = dict(zip(syms, ex.map(lambda s: binance.read_kind("klines_1d", s), syms)))
    long = pd.concat([f.assign(symbol=s) for s, f in frames.items() if len(f)], ignore_index=True)
    long["ts"] = long["ts"].dt.normalize()
    long = long.drop_duplicates(["symbol", "ts"])
    qv = long.pivot(index="ts", columns="symbol", values="quote_volume").sort_index()
    close = long.pivot(index="ts", columns="symbol", values="close").reindex_like(qv)
    return {"close_d": close.where(qv > 0), "qv_d": qv.where(qv > 0)}


def daily_from_hourly(close_h: pd.DataFrame, turnover_h: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Bybit: daily close = last traded hourly close of the day (normally the 23:00 candle), quote volume = sum."""
    day = close_h.index.floor("D")
    qv = turnover_h.groupby(day).sum(min_count=1)
    return {"close_d": close_h.groupby(day).last().where(qv > 0), "qv_d": qv.where(qv > 0)}


# --------------------------------------------------------------------------- universe

def universe(cfg: dict[str, Any], daily: dict[str, pd.DataFrame], weeks: pd.DatetimeIndex, extra: int = 0,
             exclude: tuple[str, ...] = ()) -> dict[pd.Timestamp, list[str]]:
    """Members at each Monday 00:00 UTC, by data strictly before the Monday.

    Eligible: traded on the previous day and first traded day <= t - 90 d. Rank by mean daily quote volume over
    the past 30 days; top_n (+ `extra` reserve for leave-one-out downloads) plus the `always` symbols.
    """
    u = cfg["universe"]
    qv, close = daily["qv_d"].drop(columns=[c for c in exclude if c in daily["qv_d"]]), daily["close_d"]
    first = qv.notna().idxmax().where(qv.notna().any())
    turn = qv.fillna(0.0).rolling(u["turnover_days"], min_periods=1).mean()
    out = {}
    for t in weeks:
        day = t - D
        if day not in turn.index:
            out[t] = []
            continue
        live = close.loc[day, qv.columns].notna()
        old = first <= day + D - pd.Timedelta(days=u["min_listed_days"])
        ranked = turn.loc[day][live & old].sort_values(ascending=False)
        members = list(ranked.index[: u["top_n"] + extra])
        out[t] = members + [s for s in u["always"] if s not in members and s in qv.columns and s not in exclude]
    return out


def download_set(cfg: dict[str, Any]) -> dict[str, set[str]]:
    """Symbol -> months ("YYYY-MM") of hourly data needed: months of every week in which the symbol is in the Binance
    universe (with 5 reserve ranks for leave-one-out), including the month the week ends in."""
    daily = load("binance", ("close_d", "qv_d"))
    weeks = mondays(cfg, cfg["segments"]["dev"][0])
    uni = universe(cfg, daily, weeks, extra=5)
    need: dict[str, set[str]] = {}
    for t, m in uni.items():
        for s in m:
            need.setdefault(s, set()).update({f"{t:%Y-%m}", f"{t + 8 * D:%Y-%m}"})
    return need


# --------------------------------------------------------------------------- hourly + funding

def hourly_binance(syms: list[str]) -> dict[str, pd.DataFrame]:
    def one(s):
        return tuple(binance.read_kind(kind, s) for kind in ("klines_1h", "mark_1h", "funding"))
    with ThreadPoolExecutor(8) as ex:
        parts = dict(zip(syms, ex.map(one, syms)))
    k = pd.concat([v[0].assign(symbol=s) for s, v in parts.items() if len(v[0])], ignore_index=True)
    m = pd.concat([v[1].assign(symbol=s) for s, v in parts.items() if len(v[1])], ignore_index=True)
    f = pd.concat([v[2].assign(symbol=s) for s, v in parts.items() if len(v[2])], ignore_index=True)
    qv = k.pivot(index="ts", columns="symbol", values="quote_volume").sort_index()
    trades = qv > 0
    out = {"open_h": k.pivot(index="ts", columns="symbol", values="open").reindex_like(qv).where(trades),
           "close_h": k.pivot(index="ts", columns="symbol", values="close").reindex_like(qv).where(trades),
           "mark_open_h": m.pivot(index="ts", columns="symbol", values="open").sort_index(),
           "kline_src": k[["ts", "symbol", "src"]]}
    f["ts_h"] = f["ts"].dt.floor("h")
    out["funding"] = f[["symbol", "ts", "ts_h", "rate", "interval_h", "src"]].sort_values(["symbol", "ts"]).reset_index(drop=True)
    return out


def bybit_local(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    f2 = REPO / cfg["data"]["f2_clean"]
    k = pd.read_parquet(f2 / "last_1h.parquet")
    wide = {c: k.pivot(index="ts", columns="symbol", values=c).sort_index() for c in ("open", "close", "turnover")}
    hours = pd.date_range(wide["open"].index[0], wide["open"].index[-1], freq="h")
    wide = {c: v.reindex(hours) for c, v in wide.items()}
    trades = wide["turnover"] > 0
    out = {"open_h": wide["open"].where(trades), "close_h": wide["close"].where(trades)}
    out.update(daily_from_hourly(out["close_h"], wide["turnover"]))
    f = pd.read_parquet(f2 / "funding.parquet")
    f["ts_h"] = f["ts"].dt.floor("h")
    out["funding"] = f[["symbol", "ts", "ts_h", "rate", "interval_h"]].assign(src="f2").sort_values(["symbol", "ts"]).reset_index(drop=True)
    return out


def hourly_gaps(cfg: dict[str, Any]) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """Missing hourly candles from the first universe month on, between the first and last row of each symbol."""
    need = download_set(cfg)
    src = pd.read_parquet(CLEAN / "binance" / "kline_src.parquet")
    out = {}
    for sym, g in src.groupby("symbol"):
        ts = pd.DatetimeIndex(g["ts"].sort_values())
        full = pd.date_range(ts[0], ts[-1], freq="h")
        miss = full.difference(ts)
        miss = miss[miss.strftime("%Y-%m") >= min(need.get(sym, {"9999"}))]
        if len(miss):
            # contiguous runs, each at most 999 hours
            run_id = np.cumsum(np.r_[1, np.diff(miss.asi8) != 3_600_000_000_000])
            out[sym] = [(grp.iloc[0], grp.iloc[-1] + pd.Timedelta(hours=1)) for _, grp in pd.Series(miss, index=miss).groupby(run_id)]
    return out


# --------------------------------------------------------------------------- storage

def save(exchange: str, panels: dict[str, pd.DataFrame]) -> None:
    (CLEAN / exchange).mkdir(parents=True, exist_ok=True)
    for name, df in panels.items():
        df.to_parquet(CLEAN / exchange / f"{name}.parquet")


def load(exchange: str, names=("close_d", "qv_d", "open_h", "close_h", "funding")) -> dict[str, pd.DataFrame]:
    return {n: pd.read_parquet(CLEAN / exchange / f"{n}.parquet") for n in names}


def truncate(data: dict[str, pd.DataFrame], until: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Drop everything at or after `until` (dev backtest: the holdout prices are not even loaded)."""
    out = {}
    for n, df in data.items():
        if "ts" in df.columns:
            out[n] = df[df["ts"] < until]
        else:
            # a daily candle with open date d closes at d + 1 day
            end = df.index + (D if n.endswith("_d") else pd.Timedelta(hours=1))
            out[n] = df[np.asarray(end <= until)]
    return out


def clean_all(cfg: dict[str, Any]) -> dict[str, Any]:
    save("binance", daily_binance())
    syms = sorted(download_set(cfg))
    if not (binance.BIN / "klines_1h").exists():             # first pass: daily only, to pick the hourly download set
        return {"binance_symbols_daily": len(load("binance", ("qv_d",))["qv_d"].columns), "download_set": len(syms),
                "months": sum(len(v) for v in download_set(cfg).values())}
    save("binance", hourly_binance(syms))
    save("bybit", bybit_local(cfg))
    return {"binance_symbols_daily": int(load("binance", ("qv_d",))["qv_d"].shape[1]), "binance_symbols_hourly": len(syms)}
