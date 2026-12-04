"""Run the fixed noise-band rule on longer Binance USD-M minute history."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from download_noise_band_history import FUNDING, RAW, ROOT, SYMBOLS
from noise_band_crypto import trade_day


def read_month(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        data = archive.read(archive.namelist()[0])
    bars = pd.read_csv(io.BytesIO(data), header=None, usecols=[0, 1, 2, 3, 4, 5, 7],
                       names=["ts", "open", "high", "low", "close", "volume", "turnover"],
                       dtype=str, low_memory=False)
    bars["ts"] = pd.to_numeric(bars.ts, errors="coerce")
    bars = bars[bars.ts.notna()].copy()
    assert len(bars) > 0, path
    ts = bars.ts.astype("int64")
    if ts.iloc[0] > 10**14:
        ts //= 1000
    bars["ts"] = pd.to_datetime(ts, unit="ms", utc=True)
    for column in ("open", "high", "low", "close", "volume", "turnover"):
        bars[column] = pd.to_numeric(bars[column], errors="raise")
    local = bars.ts.dt.tz_convert("America/New_York")
    minutes = local.dt.hour * 60 + local.dt.minute
    return bars[local.dt.dayofweek.lt(5) & minutes.between(570, 959)]


def read_funding(symbol: str) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for path in sorted((FUNDING / symbol).glob("*-fundingRate-*.zip")):
        with zipfile.ZipFile(path) as archive:
            rows.append(pd.read_csv(archive.open(archive.namelist()[0]),
                                    usecols=["calc_time", "last_funding_rate"]))
    funding = pd.concat(rows, ignore_index=True).sort_values("calc_time")
    assert funding.calc_time.max() > 1_700_000_000_000
    return (pd.to_datetime(funding.calc_time, unit="ms", utc=True).to_numpy(dtype="datetime64[ns]"),
            funding.last_funding_rate.to_numpy(dtype=float))


def run(symbol: str) -> tuple[pd.DataFrame, dict]:
    archives = sorted(RAW.glob(f"binance_um_1m_{symbol}_*.zip"))
    assert archives, symbol
    frames = [read_month(path) for path in archives]
    bars = pd.concat(frames, ignore_index=True).sort_values("ts").reset_index(drop=True)
    assert bars.ts.is_unique and bars[["open", "high", "low", "close", "volume", "turnover"]].notna().all().all()
    local = bars.ts.dt.tz_convert("America/New_York")
    sessions = []
    incomplete = 0
    for _, day in bars.groupby(local.dt.date, sort=True):
        if len(day) == 390 and np.all(np.diff(day.ts.to_numpy(dtype="datetime64[ns]")) == np.timedelta64(1, "m")):
            sessions.append(day.reset_index(drop=True))
        else:
            incomplete += 1
    ft, fr = read_funding(symbol)
    moves = np.stack([abs(day.close.to_numpy() / day.open.iloc[0] - 1) for day in sessions])
    records = []
    for i in range(14, len(sessions)):
        day = sessions[i]
        band = moves[i - 14:i].mean(axis=0)
        for record in trade_day(day, band, sessions[i - 1].close.iloc[-1], ft, fr, fee_bp=5, slip_bp=1):
            record["symbol"] = symbol
            record["session"] = str(day.ts.iloc[0].tz_convert("America/New_York").date())
            records.append(record)
    trades = pd.DataFrame.from_records(records)
    quality = {"symbol": symbol, "archive_months": len(archives), "first_month": archives[0].stem[-7:],
               "last_month": archives[-1].stem[-7:], "minutes_in_us_hours": len(bars),
               "complete_sessions": len(sessions), "incomplete_sessions": incomplete,
               "tested_sessions": len(sessions) - 14, "trades": len(trades),
               "funding_events": len(ft)}
    return trades, quality


if __name__ == "__main__":
    all_trades = []
    quality = []
    for symbol in SYMBOLS:
        trades, check = run(symbol)
        all_trades.append(trades)
        quality.append(check)
        print(symbol, check["complete_sessions"], check["trades"], round(trades.net_bp.mean(), 2), flush=True)
    report = ROOT / "reports"
    pd.concat(all_trades, ignore_index=True).to_csv(report / "noise_band_binance_paper_trades.csv", index=False)
    (report / "noise_band_binance_paper_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
