"""MOEX session windows (MSK) and the continuous minute grid used by the ceiling.

Grid rows are consecutive MSK minutes. `missing` is True outside the session windows and before the first trade
of a window, so any move that would cross a clearing, the night or a contract switch (always at midnight) is
rejected by `screening_analysis.move_points` (every minute of [t, t+h] must be present).
Inside a window a minute without trades keeps the last traded price (no trade = no new price).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MINUTE_MS = 60_000


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def window_of(ts: pd.DatetimeIndex, windows: list[list[str]]) -> np.ndarray:
    """Index of the session window containing each minute, -1 outside all windows. Windows are [start, end)."""
    mod = np.asarray(ts.hour * 60 + ts.minute)
    out = np.full(len(ts), -1)
    for i, (a, b) in enumerate(windows):
        out[(mod >= _minutes(a)) & (mod < _minutes(b))] = i
    return out


def minute_grid(candles: pd.DataFrame, windows: list[list[str]]) -> pd.DataFrame:
    """candles: begin (MSK, naive), close, volume, secid. Returns start_ms, close, missing, traded, volume, segment."""
    c = candles.set_index("begin")
    idx = pd.date_range(c.index.min().normalize(), c.index.max().normalize() + pd.Timedelta(days=1), freq="min",
                        inclusive="left")
    win = window_of(idx, windows)
    grid = pd.DataFrame({"close": c["close"].reindex(idx), "volume": c["volume"].reindex(idx).fillna(0.0),
                         "secid": c["secid"].reindex(idx)}, index=idx)
    grid["traded"] = grid["close"].notna() & (win >= 0)
    segment = np.where(win >= 0, (idx.normalize().asi8 // MINUTE_MS) * 10 + win, -1)
    grid["segment"] = segment
    inside = win >= 0
    grid.loc[~inside, ["close", "secid"]] = np.nan
    grid[["close", "secid"]] = grid[["close", "secid"]].groupby(segment).ffill()
    grid.loc[~inside, ["close", "secid"]] = np.nan          # segment -1 groups all outside minutes together
    grid["missing"] = grid["close"].isna()
    grid["start_ms"] = idx.asi8 // 1_000_000
    return grid.reset_index(names="begin")


def segment_returns(grid: pd.DataFrame) -> np.ndarray:
    """1-min log returns; NaN where either minute is missing or the two minutes are in different segments."""
    close = grid["close"].to_numpy(float)
    seg = grid["segment"].to_numpy()
    r = np.full(len(close), np.nan)
    r[1:] = np.log(close[1:] / close[:-1])
    r[1:][seg[1:] != seg[:-1]] = np.nan
    return r
