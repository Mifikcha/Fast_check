"""Stage 5 / H7: aggressor flow over hours to a day (Anastasopoulos et al.) on Binance USDT-M 1h klines.

Flow = log(taker buy quote volume) - log(taker sell quote volume) per period, z-scored on the previous
30 periods. The orthogonalised version removes the part explained by the same period's return, with
pooled OLS coefficients from strictly earlier periods. The dev run never reads holdout months.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import stage5_archive as archive
from .config import PROJECT_ROOT
from .stage5_hypotheses import nw, one_sided, write_part


PERIOD_HOURS = {"1h": 1, "4h": 4, "1d": 24}
HOUR_MS = 3_600_000


def universe(section: dict[str, Any]) -> list[str]:
    return pd.read_csv(PROJECT_ROOT / section["symbols"]["stage4_run"] / "universe.csv")["symbol"].tolist()


def load_hourly(section: dict[str, Any], symbols: list[str], end: str) -> dict[str, pd.DataFrame]:
    """Hourly klines from 2 months before the dev start up to ``end`` (exclusive month boundary)."""
    start = date.fromisoformat(section["long_horizon_periods"]["dev"]["start"]) - timedelta(days=62)
    month_list = archive.months(start.isoformat(), end)
    with ThreadPoolExecutor(max_workers=16) as pool:
        frames = dict(zip(symbols, pool.map(lambda s: archive.binance_klines(section, s, month_list), symbols)))
    end_ms = pd.Timestamp(end, tz="UTC").value // 10**6
    return {s: f[f["open_time"] < end_ms] for s, f in frames.items() if len(f)}


def period_panel(hourly: dict[str, pd.DataFrame], period: str) -> pd.DataFrame:
    """Long panel (time = period start ms, symbol): buy, sell, close; only complete periods."""
    hours = PERIOD_HOURS[period]
    parts = []
    for symbol, f in hourly.items():
        bucket = (f["open_time"] // (hours * HOUR_MS)) * hours * HOUR_MS
        g = f.assign(bucket=bucket).groupby("bucket").agg(
            buy=("taker_buy_quote_volume", "sum"), quote=("quote_volume", "sum"), close=("close", "last"),
            count=("open_time", "size"))
        g = g[g["count"] == hours]
        parts.append(pd.DataFrame({"time": g.index, "symbol": symbol, "buy": g["buy"].to_numpy(),
                                   "sell": (g["quote"] - g["buy"]).to_numpy(), "close": g["close"].to_numpy()}))
    return pd.concat(parts, ignore_index=True).sort_values(["symbol", "time"]).reset_index(drop=True)


def add_signals(panel: pd.DataFrame, period: str, lookback: int) -> pd.DataFrame:
    """flow_z (past-only z-score), ret (this period), fwd (next period, the target), flow_orth."""
    step = PERIOD_HOURS[period] * HOUR_MS
    p = panel.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        p["flow"] = np.log(p["buy"]) - np.log(p["sell"])
    p.loc[~np.isfinite(p["flow"]), "flow"] = np.nan
    out = []
    for _, g in p.groupby("symbol", sort=False):
        g = g.set_index("time").reindex(np.arange(g["time"].min(), g["time"].max() + step, step))
        g["symbol"] = g["symbol"].ffill()
        past = g["flow"].shift(1).rolling(lookback, min_periods=lookback)
        g["flow_z"] = (g["flow"] - past.mean()) / past.std()
        g["ret"] = np.log(g["close"] / g["close"].shift(1))
        g["fwd"] = g["close"].shift(-1) / g["close"] - 1
        out.append(g.reset_index(names="time"))
    p = pd.concat(out, ignore_index=True)
    return orthogonalize(p)


def orthogonalize(p: pd.DataFrame) -> pd.DataFrame:
    """flow_orth = flow_z - (a + b ret), a, b from pooled OLS over all strictly earlier periods."""
    ok = p["flow_z"].notna() & p["ret"].notna()
    q = p[ok]
    sums = pd.DataFrame({"n": 1.0, "x": q["flow_z"], "r": q["ret"], "xr": q["flow_z"] * q["ret"], "rr": q["ret"] ** 2,
                         "time": q["time"]}).groupby("time").sum().sort_index()
    prior = sums.cumsum().shift(1)
    n = prior["n"]
    var = prior["rr"] - prior["r"] ** 2 / n
    b = (prior["xr"] - prior["x"] * prior["r"] / n) / var
    a = prior["x"] / n - b * prior["r"] / n
    coef = pd.DataFrame({"a": a, "b": b}).where(n >= 100)
    p = p.merge(coef, left_on="time", right_index=True, how="left")
    p["flow_orth"] = p["flow_z"] - (p["a"] + p["b"] * p["ret"])
    return p.drop(columns=["a", "b"])


def evaluate(p: pd.DataFrame, signal: str, start_ms: int, end_ms: int, period: str, section: dict[str, Any]) -> tuple[dict, pd.DataFrame]:
    """Fama-MacBeth slope and quintile portfolios for signal times whose target period ends before end_ms."""
    cfg, lags = section["h7"], section["evaluation"]["newey_west_lags"]
    step = PERIOD_HOURS[period] * HOUR_MS
    q = p[(p["time"] >= start_ms) & (p["time"] + 2 * step <= end_ms)].dropna(subset=[signal, "ret", "fwd"])
    slopes, series = [], []
    prev_long, prev_short = {}, {}
    for t, g in q.groupby("time"):
        if len(g) < cfg["min_symbols_per_period"]:
            continue
        X = np.column_stack([np.ones(len(g)), g[signal], g["ret"]])
        beta = np.linalg.lstsq(X, g["fwd"].to_numpy(), rcond=None)[0]
        slopes.append(beta[1])
        bucket = pd.qcut(g[signal].rank(method="first"), cfg["quintiles"], labels=False)
        top, bottom = g[bucket == cfg["quintiles"] - 1], g[bucket == 0]
        long_w = dict.fromkeys(top["symbol"], 1 / len(top))
        short_w = dict.fromkeys(bottom["symbol"], 1 / len(bottom))
        turn = lambda new, old: 0.5 * sum(abs(new.get(k, 0) - old.get(k, 0)) for k in set(new) | set(old))
        row = {"time": t, "n": len(g), "q_returns": [float(g.loc[bucket == k, "fwd"].mean()) for k in range(cfg["quintiles"])],
               "long": float(top["fwd"].mean()), "short": float(bottom["fwd"].mean()), "market": float(g["fwd"].mean()),
               "turn_long": turn(long_w, prev_long) if prev_long else 1.0,
               "turn_short": turn(short_w, prev_short) if prev_short else 1.0}
        prev_long, prev_short = long_w, short_w
        series.append(row)
    s = pd.DataFrame(series)
    if s.empty:
        return {"signal": signal, "period": period, "n_periods": 0}, s
    s["long_short"] = s["long"] - s["short"]
    s["long_excess"] = s["long"] - s["market"]
    fm = nw(np.asarray(slopes), lags)
    res = {"signal": signal, "period": period, "n_periods": len(s), "mean_symbols": float(s["n"].mean()),
           "fm_slope_mean": fm["mean"], "fm_slope_t": fm["t"]}
    for name, ret, turn in (("long_short", s["long_short"], s["turn_long"] + s["turn_short"]),
                            ("long_only", s["long"], s["turn_long"]), ("long_excess", s["long_excess"], s["turn_long"])):
        r = nw(ret.to_numpy(), lags)
        res.update({f"{name}_mean_bps": 1e4 * r["mean"], f"{name}_t": r["t"], f"{name}_turnover": float(turn.mean()),
                    f"{name}_breakeven_bps_rt": 1e4 * r["mean"] / float(turn.mean()) if turn.mean() > 0 else np.nan})
    fees = section["fees_bps_per_side"]
    res["cost_taker_taker_rt"] = 2 * fees["taker"]
    res["cost_maker_taker_rt"] = fees["taker"] + fees["maker"]
    res["cost_maker_maker_rt"] = 2 * fees["maker"]
    return res, s


def bybit_vs_binance(section: dict[str, Any], hourly: dict[str, pd.DataFrame], days: dict[str, list[str]]) -> pd.DataFrame:
    """Descriptive: hourly flow log(buy/sell) on Bybit ticks vs Binance klines on the downloaded days."""
    rows = []
    for symbol in section["symbols"]["core"]:
        if symbol not in hourly:
            continue
        k = hourly[symbol].set_index("open_time")
        for day in days.get(symbol, []):
            t = archive.load_trades(symbol, day)
            if t is None:
                continue
            hour = (t["ts_us"] // 1000 // HOUR_MS) * HOUR_MS
            q = t["size"] * t["price"]
            buy = q.where(t["side"] > 0, 0).groupby(hour).sum()
            sell = q.where(t["side"] < 0, 0).groupby(hour).sum()
            for h in buy.index:
                if h in k.index:
                    bn_buy = k.loc[h, "taker_buy_quote_volume"]
                    bn_sell = k.loc[h, "quote_volume"] - bn_buy
                    rows.append({"symbol": symbol, "hour": h, "bybit_flow": np.log(buy[h] / sell[h]),
                                 "binance_flow": np.log(bn_buy / bn_sell)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    corr = out.groupby("symbol")[["bybit_flow", "binance_flow"]].corr(method="spearman").xs("bybit_flow", level=1)["binance_flow"]
    return corr.rename("spearman_hourly_flow").reset_index().assign(n_hours=out.groupby("symbol").size().to_numpy())


def run_h7(section: dict[str, Any], run: Path, period_name: str) -> pd.DataFrame:
    bounds = section["long_horizon_periods"][period_name]
    start_ms = pd.Timestamp(bounds["start"], tz="UTC").value // 10**6
    end_ms = pd.Timestamp(bounds["end"], tz="UTC").value // 10**6
    hourly = load_hourly(section, universe(section), bounds["end"])
    rows, series = [], []
    for period in section["h7"]["periods"]:
        p = add_signals(period_panel(hourly, period), period, section["h7"]["standardize_lookback"])
        for signal, version in (("flow_z", "raw"), ("flow_orth", "orth")):
            res, s = evaluate(p, signal, start_ms, end_ms, period, section)
            rows.append({**res, "version": version})
            if len(s):
                series.append(s.drop(columns=["q_returns"]).assign(period=period, version=version,
                              **{f"q{k + 1}": [r[k] for r in s["q_returns"]] for k in range(section["h7"]["quintiles"])}))
    table = pd.DataFrame(rows).assign(sample=period_name, n_symbols=len(hourly))
    write_part(run, f"h7_flow_long_horizon_{period_name}.csv", table)
    write_part(run, f"h7_series_{period_name}.parquet", pd.concat(series, ignore_index=True) if series else pd.DataFrame())
    if period_name == "holdout":   # Binance klines of 2026 belong to the H7 holdout; order-book days are Jun-Oct 2026
        from .stage5_hypotheses import read_part, included
        days: dict[str, list[str]] = {}
        for p in ("dev", "holdout"):
            quality = read_part(run, f"archive_quality_{p}.csv")
            for s, d in (included(quality) if quality is not None else {}).items():
                days.setdefault(s, []).extend(d)
        write_part(run, "h7_bybit_vs_binance_flow.csv", bybit_vs_binance(section, hourly, days))
    return table


def h7_verdict(table: pd.DataFrame, section: dict[str, Any]) -> dict[str, Any]:
    rule = section["rules"]["h7"]
    row = table[(table["period"] == rule["primary_period"]) & (table["version"] == rule["primary_version"])]
    if row.empty or "long_excess_breakeven_bps_rt" not in row:
        return {"pass": False, "reason": "no data", "p_one_sided": np.nan}
    r = row.iloc[0]
    need = rule["min_breakeven_multiple_of_taker_rt"] * 2 * section["fees_bps_per_side"]["taker"]
    return {"pass": bool(r["long_excess_breakeven_bps_rt"] >= need), "breakeven_bps_rt": r["long_excess_breakeven_bps_rt"],
            "required_bps_rt": need, "long_excess_mean_bps": r["long_excess_mean_bps"], "t": r["long_excess_t"],
            "raw_long_only_breakeven_bps_rt": r["long_only_breakeven_bps_rt"], "p_one_sided": one_sided(r["long_excess_t"])}
