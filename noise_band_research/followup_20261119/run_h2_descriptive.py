"""Prespecified descriptive H2 outcomes outside the primary multiplicity family."""
from __future__ import annotations

import numpy as np
import pandas as pd

import common


def window(frame, year, end):
    return frame[frame.date.between(f"{year}-04-22", f"{year}-{end}")].copy()


def add_decision_fields(frame):
    x = frame[frame.breakout_side.ne(0)].copy()
    x["vwap_cross_minutes_censored"] = x.minutes_to_vwap_cross.fillna(x.session_minutes - x.elapsed)
    x["inside_minutes_censored"] = x.minutes_to_inside_band.fillna(x.session_minutes - x.elapsed)
    x["direction_to_rv"] = x.followthrough_60_bp / (x.realized_volatility * 1e4)
    x["vwap_cross_60"] = x.minutes_to_vwap_cross.le(60).astype(float)
    x["inside_60"] = x.minutes_to_inside_band.le(60).astype(float)
    return x


def main():
    rows = []
    for venue, end in [("binance", "09-30"), ("bybit", "10-23")]:
        for symbol in ["ETHUSDT", "BTCUSDT"]:
            decisions = pd.read_parquet(common.HERE / f"h2_{venue}_{symbol}_decisions.parquet")
            trades = pd.read_parquet(common.HERE / f"h2_{venue}_{symbol}_trades_enriched.parquet")
            d = add_decision_fields(decisions)
            for source, frame, specs in [
                ("breakout", d, [
                    ("positive_duration_minutes", "positive_duration_minutes", "mean"),
                    ("vwap_cross_minutes_censored", "vwap_cross_minutes_censored", "mean"),
                    ("inside_minutes_censored", "inside_minutes_censored", "mean"),
                    ("direction_to_rv", "direction_to_rv", "mean"),
                    ("vwap_cross_within_60_rate", "vwap_cross_60", "rate"),
                    ("inside_within_60_rate", "inside_60", "rate"),
                ]),
                ("trade", trades, [
                    ("gross_bp", "gross_bp", "mean"),
                    ("standard_net_bp", "pnl_standard_bp", "mean"),
                    ("winner_standard_bp", "pnl_standard_bp", "winner"),
                    ("loser_standard_bp", "pnl_standard_bp", "loser"),
                    ("hold_minutes", "hold_minutes", "mean"),
                    ("vwap_exit_trigger_rate", "vwap_exit_trigger", "rate"),
                ]),
            ]:
                y25, y26 = window(frame, 2025, end), window(frame, 2026, end)
                for metric, value, stat in specs:
                    a, b = y25, y26
                    if stat == "winner":
                        a, b, stat = a[a[value] > 0], b[b[value] > 0], "mean"
                    elif stat == "loser":
                        a, b, stat = a[a[value] <= 0], b[b[value] <= 0], "mean"
                    a, b = a.dropna(subset=[value]), b.dropna(subset=[value])
                    diff, lo, hi, p = common.bootstrap_difference(a, b, value, "rate" if stat == "rate" else "mean")
                    rows.append({"venue": venue, "symbol": symbol, "source": source, "metric": metric,
                                 "n_2025": len(a), "n_2026": len(b), "mean_2025": a[value].mean(), "mean_2026": b[value].mean(),
                                 "difference_2026_minus_2025": diff, "ci_lo": lo, "ci_hi": hi, "p_descriptive": p})
            sessions = decisions.drop_duplicates("date")
            for metric, transform in [
                ("multiple_reversal_session_rate", lambda x: x.session_reversals.gt(1).astype(float)),
                ("any_reversal_session_rate", lambda x: x.session_reversals.gt(0).astype(float)),
            ]:
                a, b = window(sessions, 2025, end), window(sessions, 2026, end)
                a = a.assign(value=transform(a)); b = b.assign(value=transform(b))
                diff, lo, hi, p = common.bootstrap_difference(a, b, "value", "rate")
                rows.append({"venue": venue, "symbol": symbol, "source": "session", "metric": metric,
                             "n_2025": len(a), "n_2026": len(b), "mean_2025": a.value.mean(), "mean_2026": b.value.mean(),
                             "difference_2026_minus_2025": diff, "ci_lo": lo, "ci_hi": hi, "p_descriptive": p})
    out = pd.DataFrame(rows)
    common.write_csv("h2_descriptive_2025_2026.csv", out)

    # Pinpoint the apparent Bybit 2025 advantage relative to the 2026 observation cutoff.
    trades = pd.read_parquet(common.HERE / "h2_bybit_ETHUSDT_trades_enriched.parquet")
    daily = pd.read_csv(common.PARENT / "v2_bybit_ETHUSDT_US_base_L1_daily.csv")
    segments = []
    for name, start, end in [("matched_through_oct23", "2025-04-22", "2025-10-23"),
                             ("late_2025_after_oct23", "2025-10-24", "2025-12-31")]:
        t, d = trades[trades.date.between(start, end)], daily[daily.date.between(start, end)]
        for scenario in ["gross", "standard", "zero_fee"]:
            segments.append({"segment": name, "start": start, "end": end, "scenario": scenario,
                             **common.compounded_metrics(t, d, f"pnl_{scenario}_bp")})
    common.write_csv("h2_bybit_2025_cutoff_decomposition.csv", pd.DataFrame(segments))
    print(out[(out.symbol == "ETHUSDT")][["venue", "metric", "mean_2025", "mean_2026", "difference_2026_minus_2025", "ci_lo", "ci_hi", "p_descriptive"]].to_string(index=False))
    print("\n2025 cutoff\n", pd.DataFrame(segments).to_string(index=False))


if __name__ == "__main__":
    main()
