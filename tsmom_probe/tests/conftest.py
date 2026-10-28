import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()[0]


def synth(prices: dict[str, np.ndarray], start="2020-01-01", funding: dict[str, list] | None = None) -> dict[str, pd.DataFrame]:
    """Hourly panels from hourly price paths (NaN = not trading); daily close = last traded close of the day."""
    n = len(next(iter(prices.values())))
    idx = pd.date_range(start, periods=n, freq="h", tz="UTC")
    close = pd.DataFrame(prices, index=idx)
    open_ = close.shift(1).fillna(close).where(close.notna())
    day = idx.floor("D")
    close_d = close.groupby(day).last()
    qv_d = close.notna().groupby(day).sum().astype(float).mul(1e6).where(lambda x: x > 0)
    f = pd.DataFrame(funding or [], columns=["symbol", "ts", "rate"]) if funding else pd.DataFrame(columns=["symbol", "ts", "rate"])
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    f["ts_h"] = f["ts"].dt.floor("h")
    f["rate"] = f["rate"].astype(float)
    return {"open_h": open_, "close_h": close, "close_d": close_d.where(qv_d > 0), "qv_d": qv_d, "funding": f}
