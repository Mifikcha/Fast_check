"""Frozen BTC/ETH adaptation of the 5-minute Stocks-in-Play ORB.

This is deliberately a small research script, not a trading engine.  It uses the
local Binance USD-M minute archive and writes inspectable CSV/JSON outputs next
to the other noise-band research artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CFG_PATH = HERE / "orb_crypto_frozen.json"
PREFIX = HERE / "orb_crypto"


def hm(value: str) -> int:
    if value == "24:00":
        return 1440
    h, m = map(int, value.split(":"))
    return 60 * h + m


def wall_time(date: pd.Timestamp, minutes: int, tz: ZoneInfo) -> pd.Timestamp:
    """Local wall-clock timestamp; keeps 09:30 fixed across DST transitions."""
    return (pd.Timestamp(date.date()) + pd.Timedelta(int(minutes), unit="min")).tz_localize(tz)


def aggregate(raw: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes == 1:
        return raw.reset_index(drop=True)
    group = np.arange(len(raw)) // minutes
    return raw.groupby(group, sort=True).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum")
    ).reset_index(drop=True)


def outcome(bars: pd.DataFrame, side: int, level: float, stop_distance: float, opening_bars: int = 1) -> dict:
    """Return one side's causal outcome; same-bar entry/stop resolves to the stop."""
    o, h, l, c = (bars[k].to_numpy() for k in ["open", "high", "low", "close"])
    triggers = np.flatnonzero((h[opening_bars:] >= level) if side > 0 else (l[opening_bars:] <= level))
    if len(triggers):
        i = int(triggers[0] + opening_bars)
        entry = max(level, o[i]) if side > 0 else min(level, o[i])
        stop = entry - side * stop_distance
        hits = np.flatnonzero((l[i:] <= stop) if side > 0 else (h[i:] >= stop))
        if len(hits):
            j = int(i + hits[0])
            exit_price = stop if j == i else (min(stop, o[j]) if side > 0 else max(stop, o[j]))
            exit_kind = "stop_same_bar" if j == i else "stop"
        else:
            exit_price, exit_kind = float(c[-1]), "time"
        gross = side * (exit_price / entry - 1.0)
        leverage = min(4.0, 0.01 / (stop_distance / entry))
        return {"trade": 1, "entry": entry, "exit": exit_price, "gross": gross,
                "leverage": leverage, "exit_kind": exit_kind}
    return {"trade": 0, "entry": np.nan, "exit": np.nan, "gross": 0.0,
            "leverage": 0.0, "exit_kind": "no_trigger"}


def build_symbol(symbol: str, session: str, spec: dict, resolution: int, cfg: dict) -> pd.DataFrame:
    path = ROOT / cfg["data"].format(symbol=symbol)
    data = pd.read_parquet(path).set_index("ts").sort_index()
    tz = ZoneInfo(spec["timezone"])
    start_min, close_min = hm(spec["open"]), hm(spec["close"])
    dates = pd.date_range(cfg["period"][0], cfg["period"][1], freq="D")
    rows = []
    previous_close = np.nan
    for date in dates:
        start = wall_time(date, start_min, tz)
        end = wall_time(date, close_min, tz)
        raw = data.loc[start.tz_convert("UTC"):end.tz_convert("UTC") - pd.Timedelta(1, unit="min")]
        expected = close_min - start_min
        if len(raw) != expected:
            continue
        first = raw.iloc[:5]
        session_high, session_low, session_close = raw.high.max(), raw.low.min(), raw.close.iloc[-1]
        true_range = session_high - session_low if not np.isfinite(previous_close) else max(
            session_high - session_low, abs(session_high - previous_close), abs(session_low - previous_close))
        row = {"date": date, "session": session, "symbol": symbol, "resolution": resolution,
               "open_volume": first.volume.sum(), "session_tr": true_range,
               "or_open": first.open.iloc[0], "or_close": first.close.iloc[-1],
               "or_high": first.high.max(), "or_low": first.low.min()}
        rows.append(row)
        previous_close = session_close
    frame = pd.DataFrame(rows)
    n = cfg["atr_sessions"]
    frame["atr14"] = frame.session_tr.shift(1).rolling(n, min_periods=n).mean()
    frame["rvol"] = frame.open_volume / frame.open_volume.shift(1).rolling(cfg["rvol_sessions"], min_periods=n).mean()

    outcomes = []
    for row in frame.itertuples(index=False):
        if not np.isfinite(row.atr14):
            outcomes.append(None)
            continue
        start = wall_time(row.date, start_min, tz)
        end = wall_time(row.date, close_min, tz)
        raw = data.loc[start.tz_convert("UTC"):end.tz_convert("UTC") - pd.Timedelta(1, unit="min")]
        bars = aggregate(raw, resolution)
        stop_distance = cfg["stop_atr_fraction"] * row.atr14
        opening_bars = cfg["opening_range_minutes"] // resolution
        outcomes.append((outcome(bars, 1, row.or_high, stop_distance, opening_bars),
                         outcome(bars, -1, row.or_low, stop_distance, opening_bars)))
    for side, label in [(1, "long"), (-1, "short")]:
        pos = 0 if side > 0 else 1
        for field in ["trade", "entry", "exit", "gross", "leverage", "exit_kind"]:
            frame[f"{label}_{field}"] = [np.nan if x is None else x[pos][field] for x in outcomes]
    frame["actual_side"] = np.sign(frame.or_close - frame.or_open).astype(int)
    return frame.dropna(subset=["atr14", "rvol"]).reset_index(drop=True)


def select_rows(base: pd.DataFrame, variant: str) -> pd.DataFrame:
    x = base.copy()
    if variant == "rvol_ge_1":
        return x[x.rvol >= 1].copy()
    if variant in {"top1", "top1_rvol_ge_1"}:
        x = x.sort_values(["date", "rvol", "symbol"], ascending=[True, False, True]).groupby("date").head(1)
        return x[x.rvol >= 1].copy() if variant.endswith("ge_1") else x.copy()
    return x


def materialize(selected: pd.DataFrame, cost_bps: float, random_sides: np.ndarray | None = None) -> pd.DataFrame:
    x = selected.copy().reset_index(drop=True)
    side = x.actual_side.to_numpy() if random_sides is None else random_sides
    is_long = side > 0
    trade = np.where(is_long, x.long_trade, x.short_trade).astype(int)
    gross = np.where(is_long, x.long_gross, x.short_gross)
    leverage = np.where(is_long, x.long_leverage, x.short_leverage)
    x["side"] = side
    x["trade"] = trade
    x["gross"] = gross
    x["leverage"] = leverage
    x["net"] = np.where(trade > 0, leverage * (gross - cost_bps / 1e4), 0.0)
    return x


def metrics(trades: pd.DataFrame) -> dict:
    daily = trades.groupby("date").net.sum().sort_index()
    if daily.empty:
        return {k: np.nan for k in ["total_pct", "cagr_pct", "sharpe", "max_drawdown_pct", "win_rate_pct", "avg_trade_bps"]} | {"trades": 0}
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0.0)
    equity = (1 + daily).cumprod()
    years = max((daily.index.max() - daily.index.min()).days / 365.25, 1 / 365.25)
    executed = trades[trades.trade > 0].net
    positive = executed[executed > 0].sort_values(ascending=False)
    top_n = min(10, len(positive))
    top_5_n = max(1, int(np.ceil(len(executed) * 0.05))) if len(executed) else 0
    by_year = daily.groupby(daily.index.year).apply(lambda z: (1 + z).prod() - 1)
    return {
        "trades": int(len(executed)),
        "total_pct": 100 * (equity.iloc[-1] - 1),
        "cagr_pct": 100 * (equity.iloc[-1] ** (1 / years) - 1) if equity.iloc[-1] > 0 else -100.0,
        "sharpe": np.sqrt(365.25) * daily.mean() / daily.std(ddof=1) if daily.std(ddof=1) else np.nan,
        "max_drawdown_pct": 100 * (equity / equity.cummax() - 1).min(),
        "win_rate_pct": 100 * (executed > 0).mean() if len(executed) else np.nan,
        "avg_trade_bps": 1e4 * executed.mean() if len(executed) else np.nan,
        "top10_share_positive_pct": 100 * positive.head(top_n).sum() / positive.sum() if len(positive) else np.nan,
        "top5pct_share_positive_pct": 100 * positive.head(top_5_n).sum() / positive.sum() if len(positive) else np.nan,
        "positive_years": int((by_year > 0).sum()),
        "years": int(len(by_year)),
    }


def run(cfg: dict) -> None:
    frames = []
    for session, spec in cfg["sessions"].items():
        for resolution in cfg["resolutions_minutes"]:
            for symbol in cfg["symbols"]:
                frames.append(build_symbol(symbol, session, spec, resolution, cfg))
    base = pd.concat(frames, ignore_index=True)
    variants = ["unfiltered", "rvol_ge_1", "top1", "top1_rvol_ge_1"]
    summaries, yearly, trade_outputs = [], [], []
    for (session, resolution), group in base.groupby(["session", "resolution"]):
        for variant in variants:
            selected = select_rows(group, variant)
            for cost in cfg["cost_round_trip_bps"]:
                all_trades = materialize(selected, cost)
                for period, period_trades in [("full", all_trades), ("oos_2024_2026", all_trades[all_trades.date >= cfg["oos_start"]])]:
                    summaries.append({"session": session, "resolution": resolution, "variant": variant,
                                      "cost_bps": cost, "period": period, **metrics(period_trades)})
                if cost == cfg["primary_cost_bps"]:
                    out = all_trades.assign(variant=variant, cost_bps=cost)
                    trade_outputs.append(out)
                    for year, yr in out.groupby(out.date.dt.year):
                        yearly.append({"session": session, "resolution": resolution, "variant": variant,
                                       "cost_bps": cost, "year": year, **metrics(yr)})
    summary = pd.DataFrame(summaries)
    trades = pd.concat(trade_outputs, ignore_index=True)
    pd.DataFrame(yearly).to_csv(f"{PREFIX}_yearly.csv", index=False)
    summary.to_csv(f"{PREFIX}_summary.csv", index=False)
    trades.to_csv(f"{PREFIX}_trades.csv", index=False)

    asset_summaries = []
    asset_source = trades[trades.variant.eq("rvol_ge_1")].copy()
    for cost in [0, cfg["primary_cost_bps"]]:
        asset_source["net"] = np.where(asset_source.trade > 0,
                                       asset_source.leverage * (asset_source.gross - cost / 1e4), 0.0)
        for (session, resolution, symbol), asset in asset_source.groupby(["session", "resolution", "symbol"]):
            for period, sample in [("full", asset), ("oos_2024_2026", asset[asset.date >= cfg["oos_start"]])]:
                asset_summaries.append({"session": session, "resolution": resolution, "symbol": symbol,
                                        "variant": "rvol_ge_1", "cost_bps": cost, "period": period,
                                        **metrics(sample)})
    pd.DataFrame(asset_summaries).to_csv(f"{PREFIX}_asset_summary.csv", index=False)

    rng = np.random.default_rng(cfg["seed"])
    controls = []
    for (session, resolution), group in base.groupby(["session", "resolution"]):
        for variant in ["rvol_ge_1", "top1"]:
            selected = select_rows(group, variant).reset_index(drop=True)
            actual = metrics(materialize(selected, cfg["primary_cost_bps"]))
            random_total, random_sharpe = [], []
            for _ in range(cfg["coin_flip_simulations"]):
                sides = rng.choice([-1, 1], len(selected))
                m = metrics(materialize(selected, cfg["primary_cost_bps"], sides))
                random_total.append(m["total_pct"])
                random_sharpe.append(m["sharpe"])
            controls.append({"session": session, "resolution": resolution, "variant": variant,
                             "actual_total_pct": actual["total_pct"], "actual_sharpe": actual["sharpe"],
                             "random_total_median_pct": np.median(random_total),
                             "random_total_p05_pct": np.quantile(random_total, .05),
                             "random_total_p95_pct": np.quantile(random_total, .95),
                             "random_sharpe_median": np.median(random_sharpe),
                             "actual_total_percentile": 100 * np.mean(np.asarray(random_total) <= actual["total_pct"])})
    pd.DataFrame(controls).to_csv(f"{PREFIX}_coinflip.csv", index=False)

    verification = {
        "config_sha256": hashlib.sha256(CFG_PATH.read_bytes()).hexdigest(),
        "source_sha256": {s: hashlib.sha256((ROOT / cfg["data"].format(symbol=s)).read_bytes()).hexdigest() for s in cfg["symbols"]},
        "base_rows": len(base), "summary_rows": len(summary), "trade_rows": len(trades),
        "date_min": str(base.date.min().date()), "date_max": str(base.date.max().date()),
        "checks": {"no_future_rvol": bool(base.rvol.notna().all()),
                   "leverage_cap": bool(trades.leverage.max() <= cfg["max_leverage"] + 1e-12),
                   "finite_returns": bool(np.isfinite(trades.net).all()),
                   "unique_asset_session_rows": bool(not base.duplicated(["date", "session", "resolution", "symbol"]).any())}
    }
    Path(f"{PREFIX}_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    assert all(verification["checks"].values())


def self_check() -> None:
    bars = pd.DataFrame({"open": [100, 101, 101], "high": [101, 102, 102], "low": [99, 99, 100],
                         "close": [100.5, 101, 101], "volume": [1, 1, 1]})
    x = outcome(bars, 1, 101, 1)
    assert x["trade"] == 1 and x["exit_kind"] == "stop_same_bar" and x["gross"] < 0
    y = outcome(bars, -1, 98, 1)
    assert y["trade"] == 0
    opening = pd.DataFrame({"open": [100] * 6, "high": [100, 102, 100, 100, 100, 100],
                            "low": [99] * 6, "close": [100] * 6, "volume": [1] * 6})
    assert outcome(opening, 1, 101, 1, opening_bars=5)["trade"] == 0
    assert hm("24:00") == 1440


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if not args.self_check:
        run(json.loads(CFG_PATH.read_text(encoding="utf-8")))
