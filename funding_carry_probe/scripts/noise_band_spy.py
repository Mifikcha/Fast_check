"""Control the noise-band rule on the public 2022H2 SPY minute sample."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from noise_band_crypto import ROOT, trade_day


SOURCE = ROOT / "data/raw/spy_stocks_sample_2022H2.zip"


def run() -> tuple[pd.DataFrame, dict]:
    with zipfile.ZipFile(SOURCE) as archive:
        raw = pd.read_csv(archive.open("minute_by_symbol/SPY_minute.csv"), low_memory=False)
    assert raw.timestamp.is_unique
    dividend = raw[raw.dividend.notna()].set_index(raw[raw.dividend.notna()].timestamp.str[:10]).dividend.to_dict()
    regular = raw[raw.session.eq("reg")].copy()
    regular["date"] = regular.timestamp.str[:10]
    previous_daily_close = regular.groupby("date").close.last().shift(1)
    sessions = []
    incomplete = []
    for date, day in regular.groupby("date", sort=True):
        if len(day) != 390 or day.timestamp.iloc[0][11:] != "09:30:00" or day.timestamp.iloc[-1][11:] != "15:59:00":
            incomplete.append(date)
            continue
        day = day.reset_index(drop=True)
        day["ts"] = pd.to_datetime(day.timestamp).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        day["turnover"] = day.volume * (day.high + day.low + day.close) / 3
        assert day[["open", "high", "low", "close", "volume", "ts"]].notna().all().all()
        assert np.all(np.diff(day.ts.to_numpy(dtype="datetime64[ns]")) == np.timedelta64(1, "m"))
        sessions.append(day)
    moves = np.stack([abs(day.close.to_numpy() / day.open.iloc[0] - 1) for day in sessions])
    records = []
    for i in range(14, len(sessions)):
        day = sessions[i]
        date = day.date.iloc[0]
        previous_close = previous_daily_close.loc[date] - dividend.get(date, 0)
        for record in trade_day(day, moves[i - 14:i].mean(axis=0), previous_close,
                                np.array([], dtype="datetime64[ns]"), np.array([]), fee_bp=0.09, slip_bp=0.03):
            record["session"] = date
            records.append(record)
    trades = pd.DataFrame.from_records(records)
    quality = {"source": str(SOURCE), "source_dates": [raw.timestamp.iloc[0][:10], raw.timestamp.iloc[-1][:10]],
               "complete_sessions": len(sessions), "skipped_sessions": incomplete,
               "tested_sessions": len(sessions) - 14, "first_test_date": sessions[14].date.iloc[0],
               "last_test_date": sessions[-1].date.iloc[0], "trades": len(trades),
               "dividend_dates": dividend, "cost_bp_roundtrip": 0.24}
    return trades, quality


if __name__ == "__main__":
    trades, quality = run()
    out = ROOT / "reports"
    trades.to_csv(out / "noise_band_spy_2022H2_trades.csv", index=False)
    (out / "noise_band_spy_2022H2_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(quality)
    print(trades[["gross_bp", "net_bp"]].agg(["count", "mean", "sum"]).to_string())
    print(trades.assign(month=trades.session.str[:7]).groupby("month")[["gross_bp", "net_bp"]].sum().round(2).to_string())
