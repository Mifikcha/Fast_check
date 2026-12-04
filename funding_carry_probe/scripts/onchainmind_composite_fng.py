"""Causal, fixed-rule spot replication of Composite Fear & Greed Cadence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/onchainmind_composite_fng_frozen.yaml"
RAW = ROOT / "data/raw"
REPORTS = ROOT / "reports"
UTC_TODAY = pd.Timestamp("2026-11-20", tz="UTC")


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "research-backtest/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def download(config: dict) -> tuple[Path, Path]:
    RAW.mkdir(exist_ok=True)
    fg_path = RAW / "onchainmind_fng_20261120.json"
    price_path = RAW / "onchainmind_binance_spot_btcusdt_20261120.csv"
    fg_path.write_bytes(fetch_bytes(config["data"]["fear_greed_url"]))
    start_ms = int(pd.Timestamp("2018-02-01", tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(config["study"]["end_exclusive"], tz="UTC").timestamp() * 1000)
    rows: list[list] = []
    cursor = start_ms
    while cursor < end_ms:
        query = urllib.parse.urlencode({"symbol": config["data"]["symbol"], "interval": "1d", "startTime": cursor, "endTime": end_ms - 1, "limit": 1000})
        batch = json.loads(fetch_bytes(f"{config['data']['binance_spot_klines_url']}?{query}"))
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][6]) + 1
        time.sleep(0.05)
    columns = ["open_time_ms", "open", "high", "low", "close", "volume", "close_time_ms", "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
    pd.DataFrame(rows, columns=columns).drop_duplicates("open_time_ms").to_csv(price_path, index=False)
    return fg_path, price_path


def load_data(config: dict, fg_path: Path, price_path: Path) -> pd.DataFrame:
    fg = pd.DataFrame(json.loads(fg_path.read_text(encoding="utf-8"))["data"])
    fg["date"] = pd.to_datetime(pd.to_numeric(fg["timestamp"]), unit="s", utc=True).dt.normalize()
    fg["fg"] = pd.to_numeric(fg["value"])
    fg = fg.set_index("date")["fg"].sort_index()
    px = pd.read_csv(price_path)
    px["date"] = pd.to_datetime(px["open_time_ms"], unit="ms", utc=True).dt.normalize()
    for column in ("open", "high", "low", "close"):
        px[column] = pd.to_numeric(px[column])
    px = px.set_index("date")[["open", "high", "low", "close"]].sort_index()
    frame = px.join(fg, how="left")
    start = pd.Timestamp(config["study"]["start"], tz="UTC")
    end = pd.Timestamp(config["study"]["end_exclusive"], tz="UTC")
    frame = frame.loc[(frame.index >= start) & (frame.index < end)].copy()
    if config["data"]["missing_fear_greed_policy"].startswith("linear interpolate"):
        assert frame.fg.isna().sum() == 1
        frame["fg"] = frame.fg.interpolate(limit=1, limit_area="inside")
    return frame


def signals(frame: pd.DataFrame, smoothing: str, exit_kind: str, config: dict) -> pd.Series:
    params = config["signal"]
    cadence = frame.fg - frame.fg.shift(params["cadence_lag_days"])
    smooth = cadence.rolling(params["smoothing_days"], min_periods=params["smoothing_days"]).mean() if smoothing == "sma" else cadence.ewm(span=params["smoothing_days"], adjust=False, min_periods=params["smoothing_days"]).mean()
    ema200 = frame.close.ewm(span=params["ema_filter_days"], adjust=False, min_periods=params["ema_filter_days"]).mean()
    entry = smooth.gt(0) & smooth.shift(1).le(0) & frame.close.gt(ema200) & frame.fg.gt(params["fear_greed_min"])
    exit_signal = cadence.lt(0) if exit_kind == "raw" else smooth.lt(0)
    target = pd.Series(np.nan, index=frame.index, dtype=float)
    target.loc[entry] = 1.0
    target.loc[exit_signal] = 0.0
    unavailable = frame.fg.isna() | cadence.isna() | smooth.isna() | ema200.isna()
    target.loc[unavailable] = 0.0  # No fabricated score or 90th-observation substitution.
    return target.ffill().fillna(0.0).astype(int)


def execute(frame: pd.DataFrame, target: pd.Series, delay_days: int, fill: str, config: dict) -> tuple[pd.Series, pd.DataFrame]:
    fee = config["execution"]["fee_bp_per_side"] / 10_000
    slip = config["execution"]["slippage_bp_per_side"] / 10_000
    cash_rate = (1 + config["cash"]["apr"]) ** (1 / 365) - 1
    cash, btc, pending = 1.0, 0.0, 0
    nav, trades = [], []
    queued: dict[pd.Timestamp, int] = {}
    dates = frame.index
    for i, (date, row) in enumerate(frame.iterrows()):
        cash *= 1 + cash_rate
        if fill == "same_close":
            desired = int(target.iloc[i])
            price = float(row.close)
        else:
            desired = queued.pop(date, pending)
            price = float(row.open)
        current = int(btc > 0)
        if desired != current:
            if desired:
                gross = cash / (1 + fee)
                btc = gross / (price * (1 + slip))
                cash -= gross * (1 + fee)
                trades.append({"date": date.date().isoformat(), "side": "buy", "price": price, "nav_before": cash + btc * price, "signal_date": (date if fill == "same_close" else dates[max(i - delay_days, 0)]).date().isoformat()})
            else:
                gross = btc * price * (1 - slip)
                cash += gross * (1 - fee)
                btc = 0.0
                trades.append({"date": date.date().isoformat(), "side": "sell", "price": price, "nav_before": cash, "signal_date": (date if fill == "same_close" else dates[max(i - delay_days, 0)]).date().isoformat()})
            pending = desired
        if fill != "same_close" and i + delay_days < len(dates):
            queued[dates[i + delay_days]] = int(target.iloc[i])
        nav.append(cash + btc * float(row.close))
    if btc:
        price = float(frame.close.iloc[-1])
        gross = btc * price * (1 - slip)
        cash += gross * (1 - fee)
        trades.append({"date": frame.index[-1].date().isoformat(), "side": "terminal_sell", "price": price, "nav_before": cash, "signal_date": "terminal"})
        nav[-1] = cash
    return pd.Series(nav, index=frame.index, name="nav"), pd.DataFrame(trades)


def buy_hold(frame: pd.DataFrame, config: dict) -> pd.Series:
    target = pd.Series(1, index=frame.index)
    return execute(frame, target, 0, "same_close", config)[0]


def bootstrap_alpha(strategy: pd.Series, benchmark: pd.Series, seed: int, reps: int = 10_000, block: int = 30) -> tuple[float, float]:
    excess = np.diff(np.log(strategy.to_numpy())) - np.diff(np.log(benchmark.to_numpy()))
    rng = np.random.default_rng(seed)
    n = len(excess)
    starts = rng.integers(0, n, size=(reps, math.ceil(n / block)))
    sampled = excess[(starts[:, :, None] + np.arange(block)) % n].reshape(reps, -1)[:, :n]
    annual = sampled.mean(axis=1) * 365
    return tuple(np.quantile(annual, [0.025, 0.975]))


def metrics(nav: pd.Series, benchmark: pd.Series, config: dict, start: str, end: str, trades: pd.DataFrame) -> dict:
    sample = nav.loc[start:end]
    base = benchmark.loc[sample.index]
    years = (sample.index[-1] - sample.index[0]).days / 365.25
    daily = sample.pct_change().dropna()
    base_daily = base.pct_change().dropna()
    cagr = (sample.iloc[-1] / sample.iloc[0]) ** (1 / years) - 1
    base_cagr = (base.iloc[-1] / base.iloc[0]) ** (1 / years) - 1
    dd = sample / sample.cummax() - 1
    alpha_lo, alpha_hi = bootstrap_alpha(sample, base, config["study"]["seed"])
    actions = trades[(trades.date >= str(sample.index[0].date())) & (trades.date <= str(sample.index[-1].date()))]
    return {"start": str(sample.index[0].date()), "end": str(sample.index[-1].date()), "days": len(sample), "total_return": sample.iloc[-1] / sample.iloc[0] - 1, "cagr": cagr, "ann_vol": daily.std(ddof=1) * math.sqrt(365), "sharpe_vs_cash": (daily.mean() - ((1 + config['cash']['apr']) ** (1 / 365) - 1)) / daily.std(ddof=1) * math.sqrt(365), "max_drawdown": dd.min(), "buy_hold_total_return": base.iloc[-1] / base.iloc[0] - 1, "buy_hold_cagr": base_cagr, "alpha_cagr_vs_buy_hold": cagr - base_cagr, "alpha_log_return_bootstrap_95pct": [alpha_lo, alpha_hi], "trade_actions": len(actions), "round_trips": int((actions.side == "sell").sum())}


def self_check() -> None:
    cfg = load_config()
    dates = pd.date_range("2020-01-01", periods=500, freq="D", tz="UTC")
    prices = 100.0 + np.arange(len(dates))
    f = pd.DataFrame({"open": prices, "high": prices, "low": prices, "close": prices, "fg": 80.0}, index=dates)
    f.loc[dates[120:180], "fg"] = 40
    f.loc[dates[180:], "fg"] = 90
    t = signals(f, "sma", "raw", cfg)
    entry = int(np.flatnonzero(t.to_numpy())[0])
    assert t.iloc[:entry].eq(0).all() and t.iloc[entry] == 1
    nav, actions = execute(f, t, 1, "next_open", cfg)
    assert actions.iloc[0].date == dates[entry + 1].date().isoformat() and nav.notna().all()
    t.iloc[entry + 5:] = 0
    _, actions = execute(f, t, 2, "next_open", cfg)
    assert actions.iloc[1].date == dates[entry + 7].date().isoformat()


def run(config_path: Path = CONFIG_PATH) -> None:
    cfg = load_config(config_path)
    fg_path, price_path = download(cfg)
    frame = load_data(cfg, fg_path, price_path)
    assert frame.index.is_monotonic_increasing and frame.index.is_unique
    assert frame.index.to_series().diff().dropna().dt.days.eq(1).all()
    assert frame[["open", "high", "low", "close"]].notna().all().all()
    assert frame.fg.dropna().between(0, 100).all()
    benchmark = buy_hold(frame, cfg)
    primary_name = f"primary_{cfg['signal']['smoothing_primary']}60_{cfg['signal']['exit_primary'].split()[0]}_exit_next_open"
    variants = [(primary_name, cfg["signal"]["smoothing_primary"], cfg["signal"]["exit_primary"].split()[0], cfg["execution"]["primary_fill"], cfg["execution"]["primary_delay_days"])] + [(x["name"], x["smoothing"], x["exit"], x["fill"], x["delay_days"]) for x in cfg["sensitivities"]]
    summaries, all_trades = [], []
    navs = pd.DataFrame(index=frame.index)
    for name, smoothing, exit_kind, fill, delay in variants:
        target = signals(frame, smoothing, exit_kind, cfg)
        nav, trades = execute(frame, target, delay, fill, cfg)
        trades["variant"] = name
        all_trades.append(trades)
        navs[name] = nav
        summaries.append({"variant": name, "smoothing": smoothing, "exit": exit_kind, "fill": fill, "delay_days": delay, "full": metrics(nav, benchmark, cfg, cfg["study"]["start"], str(frame.index[-1].date()), trades), "dev": metrics(nav, benchmark, cfg, cfg["study"]["start"], cfg["study"]["dev_end"], trades), "oos": metrics(nav, benchmark, cfg, "2024-01-01", str(frame.index[-1].date()), trades)})
    navs["buy_hold"] = benchmark
    REPORTS.mkdir(exist_ok=True)
    stem = cfg["study"].get("output_stem", "onchainmind_composite_fng")
    (REPORTS / f"{stem}_metrics.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    pd.concat(all_trades, ignore_index=True).to_csv(REPORTS / f"{stem}_trades.csv", index=False)
    navs.to_csv(REPORTS / f"{stem}_nav.csv")
    manifest = {"config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(), "config": str(config_path), "fg_file": str(fg_path), "fg_sha256": hashlib.sha256(fg_path.read_bytes()).hexdigest(), "price_file": str(price_path), "price_sha256": hashlib.sha256(price_path.read_bytes()).hexdigest(), "rows": len(frame), "start": str(frame.index[0]), "end": str(frame.index[-1]), "self_check": "passed"}
    (REPORTS / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("self-check passed")
    else:
        run(args.config)
