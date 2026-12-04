"""Fixed noise-band check on index ETFs and multi-year index/metal/FX quotes."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from noise_band_crypto import ROOT, trade_day


RAW = ROOT / "data/raw"
ETFS = ("SPY", "QQQ", "IWM")
ETF_5M = ("SPY_W5", "QQQ_W5", "IWM_W5")
QUOTES = ("SP500", "NQ", "XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY")
YAHOO = ("SPY_Y", "QQQ_Y", "IWM_Y", "GLD_Y", "SLV_Y")
EARLY_CLOSE = {"2024-07-03", "2024-11-29", "2024-12-24",
               "2025-07-03", "2025-11-28", "2025-12-24"}


def dividends(symbol: str) -> dict[str, float]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=5y&interval=1d&events=div"
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as response:
        events = json.load(response)["chart"]["result"][0]["events"].get("dividends", {})
    return {str(pd.Timestamp(event["date"], unit="s", tz="UTC").tz_convert("America/New_York").date()): event["amount"]
            for event in events.values()}


def load(symbol: str) -> tuple[pd.DataFrame, int, float, dict[str, float]]:
    if symbol in ETF_5M:
        ticker = symbol.removesuffix("_W5")
        bars = pd.read_csv(RAW / f"wrds_{ticker}_5min.csv").rename(columns={"datetime": "ts"})
        bars["ts"] = pd.to_datetime(bars.ts).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        bars["turnover"] = bars.volume * (bars.high + bars.low + bars.close) / 3
        return bars, 5, 2 * 0.0045 / bars.close.median() * 10_000, dividends(ticker)
    if symbol in YAHOO:
        ticker = symbol.removesuffix("_Y")
        data = json.loads((RAW / f"yahoo_{ticker}_5m_60d.json").read_text(encoding="utf-8"))["chart"]["result"][0]
        quote = data["indicators"]["quote"][0]
        bars = pd.DataFrame({"ts": pd.to_datetime(data["timestamp"], unit="s", utc=True),
                             **{column: quote[column] for column in ("open", "high", "low", "close", "volume")}})
        bars["turnover"] = bars.volume * (bars.high + bars.low + bars.close) / 3
        events = data.get("events", {}).get("dividends", {})
        divs = {str(pd.Timestamp(event["date"], unit="s", tz="UTC").tz_convert("America/New_York").date()): event["amount"]
                for event in events.values()}
        # Half a one-cent spread plus the authors' per-share commission per side.
        cost = 2 * (0.005 + 0.0035) / bars.close.median() * 10_000
        return bars, 5, cost, divs
    if symbol in ETFS:
        path = RAW / f"wrds_{symbol}_1min.csv"
        bars = pd.read_csv(path)
        bars = bars.rename(columns={"datetime": "ts"})
        bars["ts"] = pd.to_datetime(bars.ts).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        bars["turnover"] = bars.volume * (bars.high + bars.low + bars.close) / 3
        price = bars.close.median()
        cost = 2 * 0.0045 / price * 10_000
        return bars, 1, cost, dividends(symbol)
    frames = []
    for year in range(2020, 2026):
        with gzip.open(RAW / f"ev_{symbol}_M5_{year}.json.gz", "rt") as source:
            frames.append(pd.DataFrame(json.load(source)))
    source = pd.concat(frames, ignore_index=True)
    bars = pd.DataFrame({"ts": pd.to_datetime(source.ts, unit="s", utc=True),
                         "open": (source.o + source.ao) / 2,
                         "high": (source.h + source.ah) / 2,
                         "low": (source.l + source.al) / 2,
                         "close": (source.c + source.ac) / 2,
                         "volume": source.v})
    bars["bid_open"], bars["ask_open"] = source.o, source.ao
    bars["bid_close"], bars["ask_close"] = source.c, source.ac
    bars["turnover"] = bars.volume * (bars.high + bars.low + bars.close) / 3
    local = bars.ts.dt.tz_convert("America/New_York")
    ny_hours = local.dt.dayofweek.lt(5) & (local.dt.hour * 60 + local.dt.minute).between(570, 955)
    spread = ((source.ao - source.o) / bars.open * 10_000)[ny_hours].median()
    return bars, 5, spread, {}


def run(symbol: str) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    bars, bar_minutes, roundtrip_cost, divs = load(symbol)
    bars = bars.sort_values("ts").reset_index(drop=True)
    missing_bars = int(bars[["open", "high", "low", "close", "volume"]].isna().any(axis=1).sum())
    bars = bars.dropna(subset=["open", "high", "low", "close", "volume"])
    assert bars.ts.is_unique and bars[["open", "high", "low", "close", "volume"]].notna().all().all()
    local = bars.ts.dt.tz_convert("America/New_York")
    minute = local.dt.hour * 60 + local.dt.minute
    bars = bars[local.dt.dayofweek.lt(5) & minute.between(570, 960 - bar_minutes)].copy()
    bars["date"] = bars.ts.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    session_close = bars.groupby("date").close.last()
    if symbol not in QUOTES:
        ny = bars.ts.dt.tz_convert("America/New_York")
        early = bars[bars.date.isin(EARLY_CLOSE) & (ny.dt.hour < 13)]
        session_close.update(early.groupby("date").close.last())
    previous_close = session_close.shift(1)
    sessions = []
    skipped = []
    for date, day in bars.groupby("date", sort=True):
        if (len(day) != 390 // bar_minutes or (date in EARLY_CLOSE and symbol not in QUOTES) or
                not np.all(np.diff(day.ts.to_numpy(dtype="datetime64[ns]")) == np.timedelta64(bar_minutes, "m"))):
            skipped.append(date)
            continue
        sessions.append(day.reset_index(drop=True))
    moves = np.stack([abs(day.close.to_numpy() / day.open.iloc[0] - 1) for day in sessions])
    records = []
    daily = []
    empty_times = np.array([], dtype="datetime64[ns]")
    for i in range(14, len(sessions)):
        day = sessions[i]
        date = day.date.iloc[0]
        trades = trade_day(day, moves[i - 14:i].mean(axis=0), previous_close.loc[date] - divs.get(date, 0),
                           empty_times, np.array([]), fee_bp=0 if symbol in QUOTES else roundtrip_cost / 2, slip_bp=0,
                           bar_minutes=bar_minutes)
        if symbol in QUOTES:
            quotes = day.set_index("ts")
            end_of_day = day.ts.iloc[-1] + pd.Timedelta(minutes=bar_minutes)
            for record in trades:
                entry = quotes.loc[pd.Timestamp(record["entry"], tz="UTC")]
                exit_time = pd.Timestamp(record["exit"], tz="UTC")
                exit_row = day.iloc[-1] if exit_time == end_of_day else quotes.loc[exit_time]
                side = record["side"]
                entry_price = entry.ask_open if side == 1 else entry.bid_open
                exit_price = (exit_row.bid_close if side == 1 else exit_row.ask_close) if exit_time == end_of_day else (
                    exit_row.bid_open if side == 1 else exit_row.ask_open)
                record["net_bp"] = side * (exit_price / entry_price - 1) * 10_000
        for record in trades:
            record.update(symbol=symbol, session=date)
            records.append(record)
        daily.append({"symbol": symbol, "session": date,
                      "net_bp": sum(record["net_bp"] for record in trades),
                      "gross_bp": sum(record["gross_bp"] for record in trades)})
    trades = pd.DataFrame.from_records(records)
    days = pd.DataFrame(daily)
    quality = {"symbol": symbol, "source": "Yahoo Finance 5m" if symbol in YAHOO else
               "WRDS TAQ GitHub ETF 5m" if symbol in ETF_5M else
               "WRDS TAQ GitHub ETF" if symbol in ETFS else "EV Trading Labs Dukascopy M5",
               "bar_minutes": bar_minutes, "valid_bars": len(bars), "complete_sessions": len(sessions),
               "missing_bars": missing_bars,
               "skipped_sessions": len(skipped), "tested_sessions": len(daily),
               "first_test": daily[0]["session"], "last_test": daily[-1]["session"],
               "trades": len(trades), "roundtrip_cost_bp": roundtrip_cost,
               "outlier_bars_range_over_3pct": int(((bars.high - bars.low) / bars.close > 0.03).sum()),
               "dividend_dates": {d: v for d, v in divs.items() if daily[0]["session"] <= d <= daily[-1]["session"]}}
    return trades, quality, days


if __name__ == "__main__":
    all_trades, all_quality, all_days = [], [], []
    for symbol in ETFS + ETF_5M + QUOTES + YAHOO:
        trades, quality, days = run(symbol)
        all_trades.append(trades)
        all_quality.append(quality)
        all_days.append(days)
        print(symbol, quality["tested_sessions"], quality["trades"],
              round(trades.net_bp.mean(), 2), round((np.prod(1 + days.net_bp / 10_000) - 1) * 100, 2),
              flush=True)
    report = ROOT / "reports"
    pd.concat(all_trades, ignore_index=True).to_csv(report / "noise_band_cross_market_trades.csv", index=False)
    pd.concat(all_days, ignore_index=True).to_csv(report / "noise_band_cross_market_daily.csv", index=False)
    (report / "noise_band_cross_market_quality.json").write_text(json.dumps(all_quality, indent=2), encoding="utf-8")
