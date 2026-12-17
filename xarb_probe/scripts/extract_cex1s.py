"""For H-C2: 1 s as-of grid of best bid/ask (USDT, USD venues converted) for BTC and ETH on a few CEX, kept in derived
so the AMM comparison does not need raw files that the disk rule may delete. Run from xarb_probe/: python scripts/extract_cex1s.py
Skips days whose raw files are gone or already extracted; writes data/derived/<day>/cex1s_<coin>.csv.gz.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xarb import common as C  # noqa: E402
from xarb.core import asof  # noqa: E402
from xarb.day import load, quote_is_usd  # noqa: E402

VENUES = ["binance", "bybit-spot", "okex", "gate-io", "kucoin", "coinbase"]


def main() -> None:
    cfg, _ = C.check_frozen()
    sym = pd.read_csv(C.ROOT / cfg["symbols_table"])
    for day in cfg["days"]["dev"] + cfg["days"]["ceiling"] + (cfg["days"]["holdout"] if C.holdout_open() else []):
        done = (C.DERIVED / day / "DONE").exists() or day in cfg["days"]["holdout"]    # holdout days are partial by design
        if not (C.RAW / day).exists() or not done:   # only fully downloaded days
            continue
        d0 = pd.Timestamp(day, tz="UTC").value / 1e6
        grid = d0 + np.arange(86_400) * 1000.0
        rp = C.raw_path(day, cfg["usd_rate"]["venue"], "quotes", cfg["usd_rate"]["symbol"])
        rate = load(rp, 1.0) if rp.exists() else None
        rout = C.DERIVED / day / "cex1s_rate.csv.gz"            # USD per USDT, for USDC-quoted AMM pools (USDC = USD)
        if not rout.exists() and rate is not None and len(rate["t"]) >= 10:
            j, okr = asof(rate["t"], grid, cfg["grid"]["rate_stale_ms"])
            pd.DataFrame({"t_ms": grid, "usd_per_usdt": np.where(okr, (rate["bid"][j] + rate["ask"][j]) / 2, np.nan)}).to_csv(
                rout, index=False)
        for coin in ("BTC", "ETH"):
            out = C.DERIVED / day / f"cex1s_{coin}.csv.gz"
            if out.exists():
                continue
            cols = {"t_ms": grid}
            for r in sym[(sym.coin == coin) & sym.venue.isin(VENUES)].itertuples():
                p = C.raw_path(day, r.venue, "quotes", r.symbol)
                if not p.exists():
                    continue
                q = load(p, 1.0)
                if len(q["t"]) < 10:
                    continue
                i, ok = asof(q["t"], grid, cfg["grid"]["stale_ms"])
                bid, ask = np.where(ok, q["bid"][i], np.nan), np.where(ok, q["ask"][i], np.nan)
                if quote_is_usd(r.venue, r.symbol):
                    if rate is None or len(rate["t"]) < 10:
                        continue
                    j, okr = asof(rate["t"], grid, cfg["grid"]["rate_stale_ms"])
                    rr = np.where(okr, (rate["bid"][j] + rate["ask"][j]) / 2, np.nan)
                    bid, ask = bid / rr, ask / rr
                cols[f"{r.venue}_bid"], cols[f"{r.venue}_ask"] = bid, ask
            (C.DERIVED / day).mkdir(parents=True, exist_ok=True)
            pd.DataFrame(cols).to_csv(out, index=False)
            print(day, coin, len(cols) // 2, flush=True)


if __name__ == "__main__":
    main()
