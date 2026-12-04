"""In-sample search for rules that mimic a published terminal-return claim.

This script is deliberately not an alpha test: its selection target is the claim.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/onchainmind_composite_fng_reverse_engineering_frozen.yaml"
RAW = ROOT / "data/raw"
REPORTS = ROOT / "reports"


def load_panel(config: dict) -> pd.DataFrame:
    fg = pd.DataFrame(json.loads((RAW / "onchainmind_fng_20261120.json").read_text(encoding="utf-8"))["data"])
    fg["date"] = pd.to_datetime(pd.to_numeric(fg.timestamp), unit="s", utc=True).dt.normalize()
    fg = fg.set_index("date").value.astype(float).rename("fg")
    price = pd.read_csv(RAW / "onchainmind_binance_spot_btcusdt_20261120.csv")
    price["date"] = pd.to_datetime(price.open_time_ms, unit="ms", utc=True).dt.normalize()
    for column in ("open", "close"):
        price[column] = price[column].astype(float)
    panel = price.set_index("date")[["open", "close"]].join(fg, how="left")
    start = pd.Timestamp(config["study"]["start"], tz="UTC")
    end = pd.Timestamp(config["study"]["end_exclusive"], tz="UTC") - pd.Timedelta("1D")
    panel = panel.loc[start:end].copy()
    assert panel.fg.isna().sum() == 1
    panel["fg"] = panel.fg.interpolate(limit=1, limit_area="inside")
    return panel


def target(panel: pd.DataFrame, lag: int, smooth_days: int, smoothing: str, ema_days: int,
           fg_min: int, cross: int, entry_mode: str, exit_kind: str, exit_level: int) -> pd.Series:
    cadence = panel.fg - panel.fg.shift(lag)
    smooth = cadence.rolling(smooth_days, min_periods=smooth_days).mean() if smoothing == "sma" else cadence.ewm(span=smooth_days, adjust=False, min_periods=smooth_days).mean()
    trend = pd.Series(True, index=panel.index) if not ema_days else panel.close.gt(panel.close.ewm(span=ema_days, adjust=False, min_periods=ema_days).mean())
    exiting = (cadence if exit_kind == "raw" else smooth).lt(exit_level)
    entry = smooth.gt(cross) & trend & panel.fg.gt(fg_min) & ~exiting
    if entry_mode == "cross":
        entry &= smooth.shift().le(cross)
    state = pd.Series(np.nan, index=panel.index)
    state[entry] = 1
    state[exiting] = 0
    return state.ffill().fillna(0).astype(int)


def ideal_multiple(panel: pd.DataFrame, state: pd.Series, execution: str) -> tuple[float, int, float, float]:
    close, open_ = panel.close.to_numpy(), panel.open.to_numpy()
    current = state.shift().fillna(0).to_numpy(dtype=float)
    desired = state.to_numpy(dtype=float)
    if execution == "same_close":
        factors = np.r_[1.0, 1 + current[1:] * (close[1:] / close[:-1] - 1)]
    else:
        factors = np.r_[1.0, np.where(current[1:] > 0, open_[1:] / close[:-1], 1.0) * np.where(desired[1:] > 0, close[1:] / open_[1:], 1.0)]
    nav = np.cumprod(factors)
    drawdown = nav / np.maximum.accumulate(nav) - 1
    actions = int(np.count_nonzero(desired[1:] != desired[:-1]))
    return float(nav[-1]), actions, float(desired.mean()), float(drawdown.min())


def retail_multiple(panel: pd.DataFrame, state: pd.Series, execution: str, costs: dict) -> float:
    fee, slip = costs["fee_bp_per_side"] / 10_000, costs["slippage_bp_per_side"] / 10_000
    cash_rate = (1 + costs["cash_apr"]) ** (1 / 365) - 1
    cash, btc, held = 1.0, 0.0, 0
    for i, (_, row) in enumerate(panel.iterrows()):
        cash *= 1 + cash_rate
        desired = int(state.iloc[i]) if execution == "same_close" else (int(state.iloc[i - 1]) if i else 0)
        price = row.close if execution == "same_close" else row.open
        if desired != held:
            if desired:
                gross = cash / (1 + fee)
                btc, cash = gross / (price * (1 + slip)), cash - gross * (1 + fee)
            else:
                cash, btc = cash + btc * price * (1 - slip) * (1 - fee), 0.0
            held = desired
    return float(cash + btc * panel.close.iloc[-1] * (1 - slip) * (1 - fee))


def signal_log(panel: pd.DataFrame, state: pd.Series, execution: str) -> pd.DataFrame:
    records = []
    for i in np.flatnonzero(state.to_numpy()[1:] != state.to_numpy()[:-1]) + 1:
        fill_i = min(i + 1, len(panel) - 1) if execution == "next_open" else i
        records.append({"signal_date": panel.index[i].date().isoformat(), "fill_date": panel.index[fill_i].date().isoformat(), "side": "buy" if state.iloc[i] else "sell", "fill_price": panel.open.iloc[fill_i] if execution == "next_open" else panel.close.iloc[fill_i]})
    return pd.DataFrame(records)


def main(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    panel, grid = load_panel(config), config["grid"]
    rows = []
    names = list(grid)
    for values in itertools.product(*(grid[name] for name in names)):
        params = dict(zip(names, values))
        state = target(panel, params["cadence_lag_days"], params["smoothing_days"], params["smoothing"], params["ema_filter_days"], params["fear_greed_min"], params["entry_cross_level"], params.get("entry_mode", "cross"), params["exit"], params["exit_level"])
        multiple, actions, exposure, drawdown = ideal_multiple(panel, state, params["execution"])
        score = abs(math.log(multiple / config["study"]["target_terminal_multiple"])) + 0.10 * abs(actions - config["study"]["target_signal_actions"])
        rows.append({**params, "terminal_multiple_article_style": multiple, "signal_actions": actions, "exposure": exposure, "max_drawdown": drawdown, "fit_score": score})
    result = pd.DataFrame(rows).sort_values(["fit_score", "terminal_multiple_article_style"], kind="stable").reset_index(drop=True)
    top_n = config["selection"]["report_top_n"]
    for i in result.index[:top_n]:
        p = result.loc[i]
        state = target(panel, *[p[k] for k in ["cadence_lag_days", "smoothing_days", "smoothing", "ema_filter_days", "fear_greed_min", "entry_cross_level"]], p.get("entry_mode", "cross"), *[p[k] for k in ["exit", "exit_level"]])
        result.loc[i, "terminal_multiple_retail_recheck"] = retail_multiple(panel, state, p.execution, config["retail_recheck"])
    stem = config["study"]["output_stem"]
    REPORTS.mkdir(exist_ok=True)
    result.to_csv(REPORTS / f"{stem}_grid.csv", index=False)
    result.head(top_n).to_csv(REPORTS / f"{stem}_top.csv", index=False)
    for label, row in {"best_fit": result.iloc[0], "max_multiple": result.loc[result.terminal_multiple_article_style.idxmax()]}.items():
        args = [row[k] for k in ["cadence_lag_days", "smoothing_days", "smoothing", "ema_filter_days", "fear_greed_min", "entry_cross_level"]]
        state = target(panel, *args, row.get("entry_mode", "cross"), row.exit, row.exit_level)
        signal_log(panel, state, row.execution).to_csv(REPORTS / f"{stem}_{label}_signals.csv", index=False)
    manifest = {"config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(), "input_fng_sha256": hashlib.sha256((RAW / "onchainmind_fng_20261120.json").read_bytes()).hexdigest(), "input_price_sha256": hashlib.sha256((RAW / "onchainmind_binance_spot_btcusdt_20261120.csv").read_bytes()).hexdigest(), "grid_rows": len(result), "article_target_multiple": config["study"]["target_terminal_multiple"], "not_a_validation": True}
    (REPORTS / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(result.head(top_n).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    main(parser.parse_args().config)
