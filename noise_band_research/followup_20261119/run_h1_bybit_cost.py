"""User-requested Bybit VIP0 cost sensitivity on frozen Binance H1 signals."""
from pathlib import Path

import pandas as pd

import common


def main() -> None:
    rows = []
    for latency, source_scenario, label in [(1, "standard", "bybit_vip0"), (5, "standard_stress", "bybit_vip0_stress")]:
        stem = common.PARENT / f"v2_binance_BTCUSDT_TOKYO_MON_rvol_L{latency}"
        trades = common.add_pnl(pd.read_csv(stem.with_name(stem.name + "_trades.csv")), "bybit")
        sessions = pd.read_csv(stem.with_name(stem.name + "_daily.csv"))
        periods = ["full", *map(str, range(2020, 2027))]
        for period in periods:
            t = trades if period == "full" else trades[trades.date.str[:4] == period]
            d = sessions if period == "full" else sessions[sessions.date.str[:4] == period]
            if d.empty:
                continue
            metrics = common.compounded_metrics(t, d, f"pnl_{source_scenario}_bp")
            metrics.update({"period": period, "latency": latency, "scenario": label})
            rows.append(metrics)
    common.write_csv("h1_bybit_vip0_sensitivity.csv", pd.DataFrame(rows))
    print(pd.DataFrame(rows)[lambda x: x.period.isin(["full", "2025", "2026"])][["period", "scenario", "trades", "total_pct", "sharpe", "maxdd_pct", "bp_per_turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
