"""Fixed-rule crypto check of the 14-session intraday noise-band strategy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/clean"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
FEE_BP = 5.5  # Existing Bybit VIP0 assumption in configs/stageF1_frozen.yaml.
SLIP_BP = 1.0


def trade_day(bars: pd.DataFrame, band: np.ndarray, previous_close: float,
              funding_times: np.ndarray, funding_rates: np.ndarray,
              fee_bp: float = FEE_BP, slip_bp: float = SLIP_BP,
              bar_minutes: int = 1) -> list[dict]:
    """Signals use completed candles; all fills occur at the next minute open."""
    op = bars.open.to_numpy()
    cl = bars.close.to_numpy()
    vol = bars.volume.to_numpy() if "volume" in bars else bars.turnover.to_numpy() / ((bars.high + bars.low + bars.close).to_numpy() / 3)
    upper = max(op[0], previous_close) * (1 + band)
    lower = min(op[0], previous_close) * (1 - band)
    vwap = np.cumsum(vol * (bars.high.to_numpy() + bars.low.to_numpy() + cl) / 3) / np.cumsum(vol)
    ts = bars.ts.to_numpy(dtype="datetime64[ns]")
    trades = []
    side = 0
    entry = 0.0
    entered = np.datetime64("NaT", "ns")
    assert 390 % bar_minutes == 0 and 30 % bar_minutes == 0 and len(bars) == 390 // bar_minutes
    for minute in range(30 // bar_minutes, 390 // bar_minutes, 30 // bar_minutes):
        fill = minute + 1
        price = op[fill]
        signal = int(cl[minute] > max(upper[minute], vwap[minute])) - int(cl[minute] < min(lower[minute], vwap[minute]))
        if signal == side:
            continue
        if side:
            trades.append((entered, ts[fill], side, entry, price))
        side = signal
        if side:
            entered, entry = ts[fill], price
    if side:
        trades.append((entered, ts[-1] + np.timedelta64(bar_minutes, "m"), side, entry, cl[-1]))
    out = []
    for start, end, direction, buy, sell in trades:
        lo = np.searchsorted(funding_times, start, side="left")
        hi = np.searchsorted(funding_times, end, side="left")
        funding_bp = -direction * funding_rates[lo:hi].sum() * 10_000
        gross_bp = direction * (sell / buy - 1) * 10_000
        out.append({"entry": str(start), "exit": str(end), "side": direction,
                    "gross_bp": gross_bp, "funding_bp": funding_bp,
                    "net_bp": gross_bp + funding_bp - 2 * (fee_bp + slip_bp)})
    return out


def run_symbol(symbol: str) -> tuple[pd.DataFrame, dict]:
    bars = pd.read_parquet(DATA / f"kline/last/{symbol}.parquet")
    bars = bars.sort_values("ts").reset_index(drop=True)
    assert len(bars) == 822_240 and np.all(np.diff(bars.ts.to_numpy(dtype="datetime64[ns]")) == np.timedelta64(1, "m"))
    assert bars[["open", "high", "low", "close", "turnover"]].notna().all().all()
    local = bars.ts.dt.tz_convert("America/New_York")
    mask = local.dt.dayofweek.lt(5) & (local.dt.hour * 60 + local.dt.minute).between(570, 959)
    sessions = []
    for _, day in bars[mask].groupby(local[mask].dt.date, sort=True):
        if len(day) == 390:
            sessions.append(day.reset_index(drop=True))
    funding = pd.read_parquet(DATA / "funding.parquet")
    funding = funding[funding.symbol.eq(symbol)].sort_values("ts")
    ft = funding.ts.to_numpy(dtype="datetime64[ns]")
    fr = funding.rate.to_numpy(dtype=float)
    moves = np.stack([abs(day.close.to_numpy() / day.open.iloc[0] - 1) for day in sessions])
    records = []
    for i in range(14, len(sessions)):
        day = sessions[i]
        band = moves[i - 14:i].mean(axis=0)
        for record in trade_day(day, band, sessions[i - 1].close.iloc[-1], ft, fr):
            record["symbol"] = symbol
            record["session"] = str(day.ts.iloc[0].tz_convert("America/New_York").date())
            records.append(record)
    trades = pd.DataFrame.from_records(records)
    return trades, {"symbol": symbol, "data_start": str(bars.ts.iloc[0]),
                    "data_end": str(bars.ts.iloc[-1]), "minutes": len(bars),
                    "sessions": len(sessions), "tested_sessions": len(sessions) - 14,
                    "funding_rows": len(funding), "trades": len(trades)}


def self_check() -> None:
    t = pd.date_range("2026-01-01 14:30", periods=391, freq="min", tz="UTC")
    p = np.full(391, 100.0)
    p[30:61] = 102.0
    p[31] = 102.0
    p[60] = 100.0
    bars = pd.DataFrame({"ts": t[:390], "open": p[:390], "high": p[:390],
                         "low": p[:390], "close": p[:390], "turnover": np.ones(390)})
    bars.loc[30, "close"] = 102.0
    bars.loc[60, "close"] = 100.0
    bars.loc[61, "open"] = 100.0
    result = trade_day(bars, np.full(390, 0.01), 100.0,
                       np.array([], dtype="datetime64[ns]"), np.array([]))
    assert len(result) == 1 and result[0]["entry"] == str(t[31].to_datetime64())
    assert result[0]["exit"] == str(t[61].to_datetime64())
    assert abs(result[0]["gross_bp"] - (100 / 102 - 1) * 10_000) < 1e-9
    assert abs(result[0]["net_bp"] - (result[0]["gross_bp"] - 13.0)) < 1e-9
    bars.loc[40, "close"] = 99.0
    assert trade_day(bars, np.full(390, 0.01), 100.0,
                     np.array([], dtype="datetime64[ns]"), np.array([]))[0]["exit"] == str(t[61].to_datetime64())
    bars.loc[30, "close"] = 101.5
    bars.loc[30, ["high", "low"]] = 103.0
    bars.loc[30, "turnover"] = 1000.0
    assert not trade_day(bars, np.full(390, 0.01), 100.0,
                         np.array([], dtype="datetime64[ns]"), np.array([]))
    five = pd.DataFrame({"ts": pd.date_range("2026-01-01 14:30", periods=78, freq="5min", tz="UTC"),
                         "open": np.full(78, 100.0), "high": np.full(78, 100.0),
                         "low": np.full(78, 100.0), "close": np.full(78, 100.0),
                         "volume": np.ones(78), "turnover": np.full(78, 100.0)})
    five.loc[6, ["high", "close"]] = 102.0
    five.loc[7, ["open", "high"]] = 102.0
    result = trade_day(five, np.full(78, 0.01), 100.0,
                       np.array([], dtype="datetime64[ns]"), np.array([]), bar_minutes=5)
    assert len(result) == 1 and result[0]["entry"] == str(five.ts.iloc[7].to_datetime64())
    assert result[0]["exit"] == str(five.ts.iloc[13].to_datetime64())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("self-check passed")
        raise SystemExit
    all_trades, quality = [], []
    for sym in SYMBOLS:
        trades, q = run_symbol(sym)
        all_trades.append(trades)
        quality.append(q)
    out = ROOT / "reports"
    trades = pd.concat(all_trades, ignore_index=True)
    trades.to_csv(out / "noise_band_crypto_paper_trades.csv", index=False)
    (out / "noise_band_crypto_paper_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    for sym, group in trades.groupby("symbol"):
        print(sym, "trades", len(group), "gross bp/trade", round(group.gross_bp.mean(), 2),
              "net bp/trade", round(group.net_bp.mean(), 2), "sum net bp", round(group.net_bp.sum(), 1),
              "win rate", round(group.net_bp.gt(0).mean(), 3))
        print(group.assign(year=group.session.str[:4]).groupby("year").net_bp.agg(["count", "mean", "sum"]).round(2).to_string())
