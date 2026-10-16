"""Exploratory (post-holdout) H6 breakdown: maker P&L per symbol under several fee tiers.

Reuses the stored simulated orders of a Stage 5 run; nothing is re-simulated. Per filled order (conservative fill):
  gross_mid   = d * (mid(t+60 s) - p) / p        exit at mid                     (frozen H6 definition)
  gross_touch = d * (near touch(t+60 s) - p) / p  exit by taker at bid/ask        (frozen H6 definition)
  gross_far   = 2 * gross_mid - gross_touch       exit passively at the far touch, assumed filled (upper bound)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.stage5_hypotheses import nw  # noqa: E402

TIERS = {"VIP0": (2.0, 5.5), "VIP5": (1.0, 3.2), "Supreme": (0.0, 3.0)}   # (maker, taker) bps per side
FROZEN_MT = 2.0 + 5.5                                                     # fee inside the stored maker_taker net


def table(run: Path) -> pd.DataFrame:
    ticks = pd.read_csv(PROJECT / "runs/screening/20261015T140624Z/universe.csv").set_index("symbol")["tick_size"]
    rows = []
    for period in ("dev", "holdout"):
        o = pd.read_parquet(run / "parts" / f"h6_orders_{period}.parquet")
        stats = pd.read_csv(run / "parts" / f"day_stats_{period}.csv").groupby("symbol")["spread_ticks_median"].median()
        f = o[o["filled_cons"]].copy()
        f["gross_mid"] = f["cons_mo60_vs_price"]
        f["gross_touch"] = f["cons_net_maker_taker"] + FROZEN_MT
        f["gross_far"] = 2 * f["gross_mid"] - f["gross_touch"]
        for (symbol, kind), g in f.groupby(["symbol", "kind"]):
            orders = o[(o["symbol"] == symbol) & (o["kind"] == kind)]
            row = {"period": period, "symbol": symbol, "kind": kind, "orders": len(orders), "fill_rate": len(g) / len(orders),
                   "spread_bps": float(stats.get(symbol, np.nan) * ticks[symbol] / orders["price"].median() * 1e4),
                   "markout_1s_vs_price": g["cons_mo1_vs_price"].mean(), "markout_60s_vs_mid": g["cons_mo60_vs_mid"].mean(),
                   "gross_exit_mid": g["gross_mid"].mean(), "gross_exit_taker": g["gross_touch"].mean(),
                   "gross_exit_far_touch": g["gross_far"].mean()}
            for tier, (mk, tk) in TIERS.items():
                for scen, gross, fee in (("mm_mid", "gross_mid", 2 * mk), ("mm_far", "gross_far", 2 * mk),
                                         ("mt", "gross_touch", mk + tk)):
                    daily = (g[gross] - fee).groupby(g["day"]).mean()
                    r = nw(daily.to_numpy(), 5)
                    row[f"{tier}_{scen}"] = float((g[gross] - fee).mean())
                    row[f"{tier}_{scen}_t"] = r["t"]
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    out = table(run)
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else run / "h6_by_symbol_fee_tiers.csv"
    out.to_csv(target, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["period", "symbol", "kind", "fill_rate", "spread_bps", "markout_1s_vs_price", "gross_exit_mid", "gross_exit_far_touch",
            "VIP0_mm_mid", "Supreme_mm_mid", "Supreme_mm_mid_t", "Supreme_mm_far", "Supreme_mm_far_t", "Supreme_mt"]
    print(out[cols].round(2).to_string(index=False))
    print(target)
