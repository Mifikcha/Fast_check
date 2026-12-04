"""Independent reconciliation for the primary Composite Fear & Greed backtest."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/onchainmind_composite_fng_frozen.yaml"


def main(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw = ROOT / "data/raw"
    report = ROOT / "reports"
    fng = pd.DataFrame(json.loads((raw / "onchainmind_fng_20261120.json").read_text(encoding="utf-8"))["data"])
    fng["date"] = pd.to_datetime(pd.to_numeric(fng.timestamp), unit="s", utc=True).dt.normalize()
    fng = fng.set_index("date").value.astype(float).rename("fg")
    price = pd.read_csv(raw / "onchainmind_binance_spot_btcusdt_20261120.csv")
    price["date"] = pd.to_datetime(price.open_time_ms, unit="ms", utc=True).dt.normalize()
    price = price.set_index("date")
    for col in ("open", "close"):
        price[col] = price[col].astype(float)
    panel = price[["open", "close"]].join(fng, how="left").loc["2019-01-01":"2026-11-19"]
    missing_dates = [x.date().isoformat() for x in panel.index[panel.fg.isna()]]
    if config["data"]["missing_fear_greed_policy"].startswith("linear interpolate"):
        panel["fg"] = panel.fg.interpolate(limit=1, limit_area="inside")
    cadence = panel.fg - panel.fg.shift(90)
    smooth = cadence.rolling(60, min_periods=60).mean() if config["signal"]["smoothing_primary"] == "sma" else cadence.ewm(span=60, adjust=False, min_periods=60).mean()
    ema = panel.close.ewm(span=200, adjust=False, min_periods=200).mean()
    entry = smooth.gt(0) & smooth.shift().le(0) & panel.close.gt(ema) & panel.fg.gt(20)
    target = pd.Series(np.nan, index=panel.index)
    target[entry] = 1
    target[smooth.lt(0) if config["signal"]["exit_primary"].startswith("smoothed") else cadence.lt(0)] = 0
    if config["data"]["missing_fear_greed_policy"].startswith("force cash"):
        target[panel.fg.isna() | cadence.isna() | smooth.isna() | ema.isna()] = 0
    target = target.ffill().fillna(0).astype(int)

    fee, slip = 0.001, 0.0002
    daily_cash = 1.05 ** (1 / 365) - 1
    cash, btc, held = 1.0, 0.0, 0
    nav, actions = [], []
    for i, (date, row) in enumerate(panel.iterrows()):
        cash *= 1 + daily_cash
        desired = int(target.iloc[i - 1]) if i else 0
        if desired != held:
            if desired:
                gross = cash / (1 + fee)
                btc = gross / (row.open * (1 + slip))
                cash -= gross * (1 + fee)
                actions.append((date.date().isoformat(), "buy"))
            else:
                cash += btc * row.open * (1 - slip) * (1 - fee)
                btc = 0.0
                actions.append((date.date().isoformat(), "sell"))
            held = desired
        nav.append(cash + btc * row.close)
    if btc:
        cash += btc * panel.close.iloc[-1] * (1 - slip) * (1 - fee)
        nav[-1] = cash
        actions.append((panel.index[-1].date().isoformat(), "terminal_sell"))

    stem = config["study"].get("output_stem", "onchainmind_composite_fng")
    primary = f"primary_{config['signal']['smoothing_primary']}60_{config['signal']['exit_primary'].split()[0]}_exit_next_open"
    recorded_nav = pd.read_csv(report / f"{stem}_nav.csv", index_col=0)[primary].to_numpy()
    recorded_actions = pd.read_csv(report / f"{stem}_trades.csv")
    recorded_actions = recorded_actions[recorded_actions.variant.eq(primary)][["date", "side"]]
    expected_actions = pd.DataFrame(actions, columns=["date", "side"])
    checks = {
        "daily_price_calendar_complete": bool(panel.index.to_series().diff().dropna().dt.days.eq(1).all()),
        "fear_greed_missing_dates_in_raw_input": missing_dates,
        "calendar_lag_check": bool(cadence.loc["2020-02-01"] == panel.fg.loc["2020-02-01"] - panel.fg.loc["2019-11-03"]),
        "primary_actions_match_independent_engine": bool(expected_actions.equals(recorded_actions.reset_index(drop=True))),
        "primary_nav_max_abs_error": float(np.max(np.abs(np.asarray(nav) - recorded_nav))),
        "terminal_nav_matches": bool(abs(nav[-1] - recorded_nav[-1]) < 1e-12),
    }
    assert checks["daily_price_calendar_complete"]
    assert checks["fear_greed_missing_dates_in_raw_input"] == ["2024-10-26"]
    assert checks["calendar_lag_check"]
    assert checks["primary_actions_match_independent_engine"]
    assert checks["terminal_nav_matches"]
    (report / f"{stem}_verification.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    main(parser.parse_args().config)
