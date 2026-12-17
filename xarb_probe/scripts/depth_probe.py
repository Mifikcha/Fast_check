"""Capacity check (config `depth`): cost of a market order in the 25-level book, BTC and ETH, 6 dev days, once a minute.
Run from xarb_probe/: python scripts/depth_probe.py. Writes reports/depth_probe.csv (median over the day's minutes).
slip_<usd>_bp = average price of a $usd market buy vs the mid; NaN when 25 levels do not hold that size.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xarb import common as C  # noqa: E402
from xarb.day import venue_table  # noqa: E402

SIZES = [1_000, 10_000, 100_000]


def one(day: str, venue: str, symbol: str, mult: float) -> dict | None:
    p = C.fetch(day, venue, "book_snapshot_25", symbol)
    if p is None or not p.exists():
        return None
    cols = ["timestamp"] + [f"asks[{i}].{f}" for i in range(25) for f in ("price", "amount")] + ["bids[0].price"]
    last, rows = -1, []
    try:
        for ch in pd.read_csv(p, usecols=lambda c: c in cols, chunksize=200_000, dtype=np.float64):
            m = (ch.timestamp // 60_000_000).to_numpy()
            ch = ch[np.r_[m[0] != last, m[1:] != m[:-1]]]         # first snapshot of each minute
            last = m[-1]
            rows.append(ch)
    except pd.errors.EmptyDataError:
        return None
    if not rows:
        return None
    d = pd.concat(rows)
    pa = d[[f"asks[{i}].price" for i in range(25) if f"asks[{i}].price" in d]].to_numpy()
    q = d[[f"asks[{i}].amount" for i in range(25) if f"asks[{i}].amount" in d]].to_numpy() * mult
    mid = (pa[:, 0] + d["bids[0].price"].to_numpy()) / 2
    notional = np.nancumsum(pa * q, axis=1)
    out = {"day": day, "venue": venue, "symbol": symbol, "minutes": len(d)}
    for usd in SIZES:
        take = np.clip(np.diff(np.c_[np.zeros(len(d)), np.minimum(notional, usd)], axis=1), 0, None)
        got = take.sum(axis=1)
        qty = np.nansum(take / pa, axis=1)
        slip = (got / qty / mid - 1) * 1e4
        out[f"slip_{usd}_bp"] = float(np.nanmedian(np.where(got >= usd * (1 - 1e-9), slip, np.nan))) if (got >= usd * (1 - 1e-9)).any() else np.nan
        out[f"share_filled_{usd}"] = float((got >= usd * (1 - 1e-9)).mean())
    return out


def main() -> None:
    cfg, _ = C.check_frozen()
    sym = pd.read_csv(C.ROOT / cfg["symbols_table"])
    mult = json.loads((C.RAW / "multipliers.json").read_text(encoding="utf-8"))
    jobs = [(str(d), r.venue, r.symbol, mult.get(r.venue, {}).get(r.symbol, 1.0)) for d in cfg["depth"]["days"]
            for c in cfg["depth"]["coins"] for r in venue_table(cfg, sym, c, str(d)).itertuples()]
    with ThreadPoolExecutor(3) as ex:
        res = [r for r in ex.map(lambda j: one(*j), jobs) if r]
    pd.DataFrame(res).to_csv(C.REPORTS / "depth_probe.csv", index=False)
    print(len(res), "of", len(jobs))


if __name__ == "__main__":
    main()
