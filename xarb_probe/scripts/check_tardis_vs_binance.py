"""Test: Tardis quotes vs Binance's own bookTicker archive (USD-M BTCUSDT, ETHUSDT) on dev days. Best prices must match.

Run from xarb_probe/ after the days are processed: python scripts/check_tardis_vs_binance.py 2023-01-01 2023-06-01
For every archive update (by transaction time) the Tardis as-of quote at the same time is compared; writes
reports/tardis_vs_binance.csv. Archive zips go to data/raw/binance_archive/ (this stage's raw folder).
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xarb import common as C  # noqa: E402
from xarb.core import asof  # noqa: E402
from xarb.day import load  # noqa: E402

URL = "https://data.binance.vision/data/futures/um/daily/bookTicker/{s}/{s}-bookTicker-{d}.zip"


def main(days: list[str]) -> None:
    rows = []
    for d in days:
        for s in ("BTCUSDT", "ETHUSDT"):
            z = C.RAW / "binance_archive" / f"{s}-bookTicker-{d}.zip"
            if not z.exists():
                z.parent.mkdir(parents=True, exist_ok=True)
                z.write_bytes(urllib.request.urlopen(URL.format(s=s, d=d), timeout=300).read())
            with zipfile.ZipFile(z) as zf:
                b = pd.read_csv(io.BytesIO(zf.read(zf.namelist()[0])))
            tp = C.raw_path(d, "binance-futures", "quotes", s.lower())
            if not tp.exists():
                C.fetch(d, "binance-futures", "quotes", s.lower())
            t = load(tp, 1.0)
            tt = b.transaction_time.to_numpy(float)
            i, ok = asof(t["t"], tt, 60_000)
            same = ok & (t["bid"][i] == b.best_bid_price.to_numpy()) & (t["ask"][i] == b.best_ask_price.to_numpy())
            rows.append({"day": d, "symbol": s, "archive_rows": len(b), "tardis_rows": len(t["t"]),
                         "share_same_best": float(same.mean())})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(C.REPORTS / "tardis_vs_binance.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
