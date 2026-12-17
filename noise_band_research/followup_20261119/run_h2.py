"""H2: ETH US degradation, trend structure and prespecified model gate."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common
from run_h1 import summaries

FEATURES = ["realized_volatility", "kaufman_er_30", "adx_14", "relative_volume", "breakout_amplitude_bp"]


def load_run(venue, symbol, latency):
    stem = common.PARENT / f"v2_{venue}_{symbol}_US_base_L{latency}"
    trades = common.add_pnl(pd.read_csv(stem.with_name(stem.name + "_trades.csv")), venue)
    daily = pd.read_csv(stem.with_name(stem.name + "_daily.csv"))
    return trades, daily


def select_window(frame, year, end_month_day):
    start, end = f"{year}-04-22", f"{year}-{end_month_day}"
    return frame[frame.date.between(start, end)].copy()


def decision_metric_frame(decisions):
    b = decisions[decisions.breakout_side.ne(0)].copy()
    b["vwap_cross_frequency"] = b.minutes_to_vwap_cross.notna().astype(float)
    b["inside_time_censored"] = b.minutes_to_inside_band.fillna(b.session_minutes - b.elapsed)
    b["direction_to_rv"] = b.followthrough_60_bp / (b.realized_volatility * 1e4)
    return b


def difference_rows(venue, symbol, decisions, end_month_day):
    b = decision_metric_frame(decisions)
    y25, y26 = select_window(b, 2025, end_month_day), select_window(b, 2026, end_month_day)
    sessions = decisions.drop_duplicates("date").copy()
    s25, s26 = select_window(sessions, 2025, end_month_day), select_window(sessions, 2026, end_month_day)
    specs = [
        ("kaufman_er_30", "kaufman_er_30", "mean", y25, y26),
        ("adx_14", "adx_14", "mean", y25, y26),
        ("realized_volatility", "realized_volatility", "mean", y25, y26),
        ("false_breakout_60", "false_60", "rate", y25, y26),
        ("followthrough_60_bp", "followthrough_60_bp", "mean", y25, y26),
        ("vwap_cross_frequency", "vwap_cross_frequency", "rate", y25, y26),
        ("session_reversals", "session_reversals", "session_mean", s25, s26),
        ("inside_time_censored", "inside_time_censored", "mean", y25, y26),
    ]
    rows = []
    for name, value, stat, left, right in specs:
        clean_left, clean_right = left.dropna(subset=[value]), right.dropna(subset=[value])
        diff, lo, hi, p = common.bootstrap_difference(clean_left, clean_right, value, stat)
        rows.append({"venue": venue, "symbol": symbol, "metric": name, "n_2025": len(clean_left), "n_2026": len(clean_right),
                     "mean_2025": clean_left[value].mean(), "mean_2026": clean_right[value].mean(),
                     "difference_2026_minus_2025": diff, "ci_lo": lo, "ci_hi": hi, "p_two_sided": p})
    return rows


def trade_window_rows(venue, symbol, enriched, daily, end_month_day):
    rows = []
    for year in [2025, 2026]:
        t, d = select_window(enriched, year, end_month_day), select_window(daily, year, end_month_day)
        for scenario in ["gross", "standard", "zero_fee"]:
            m = common.compounded_metrics(t, d, f"pnl_{scenario}_bp")
            m.update({"venue": venue, "symbol": symbol, "year": year, "scenario": scenario,
                      "start": d.date.min(), "end": d.date.max(), "avg_hold_minutes": t.hold_minutes.mean(),
                      "vwap_exit_rate": t.vwap_exit_trigger.mean(), "mean_winner_bp": t.loc[t[f"pnl_{scenario}_bp"] > 0, f"pnl_{scenario}_bp"].mean(),
                      "mean_loser_bp": t.loc[t[f"pnl_{scenario}_bp"] <= 0, f"pnl_{scenario}_bp"].mean()})
            rows.append(m)
    return rows


def block_association(trades):
    x = trades.dropna(subset=FEATURES).sort_values(["date", "entry"]).reset_index(drop=True).copy()
    y = x.pnl_standard_bp.gt(0).to_numpy().astype(float)
    dates = pd.to_datetime(x.date)
    starts = [0]
    boundary = dates.iloc[0] + pd.Timedelta(days=14)
    for i, date in enumerate(dates):
        if date >= boundary:
            starts.append(i)
            boundary = date + pd.Timedelta(days=14)
    starts = np.array(starts[1:], dtype=int)
    if len(starts) < 2:
        raise AssertionError("Not enough 14-day shifts")
    rng = np.random.default_rng(common.SEED)
    shifts = rng.choice(starts, common.REPS, replace=True)
    rows, raw_p = [], []
    for feature in FEATURES:
        z = (x[feature].to_numpy() - x[feature].mean()) / x[feature].std(ddof=1)
        observed = z[y == 1].mean() - z[y == 0].mean()
        null = np.empty(common.REPS)
        for i, shift in enumerate(shifts):
            yp = np.roll(y, shift)
            null[i] = z[yp == 1].mean() - z[yp == 0].mean()
        p = (1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (common.REPS + 1)
        early = x.date.lt("2025")
        recent = ~early
        def diff(mask):
            return z[mask & (y == 1)].mean() - z[mask & (y == 0)].mean()
        rows.append({"feature": feature, "n": len(x), "standardized_difference": observed,
                     "difference_2020_2024": diff(early.to_numpy()), "difference_2025_2026": diff(recent.to_numpy()),
                     "null_lo": np.quantile(null, .025), "null_hi": np.quantile(null, .975), "p_two_sided": p})
        raw_p.append(p)
    adjusted = common.stats.holm(np.asarray(raw_p))
    for row, p in zip(rows, adjusted):
        row["p_holm"] = p
        row["same_sign"] = np.sign(row["difference_2020_2024"]) == np.sign(row["difference_2025_2026"])
        row["model_gate"] = bool(p < .05 and row["same_sign"])
    return pd.DataFrame(rows)


def run_model(binance, bybit, gate):
    if not gate.model_gate.any():
        common.save_json("h2_model_gate.json", {"opened": False, "reason": "No pre-entry feature passed Holm p<0.05 with stable sign"})
        return
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", random_state=common.SEED))
    train = binance[binance.date.lt("2024")].dropna(subset=FEATURES).copy()
    model.fit(train[FEATURES], train.pnl_standard_bp.gt(0))
    rows = []
    for label, frame, venue in [
        ("validation_2024", binance[binance.date.str[:4].eq("2024")], "binance"),
        ("seen_2025_2026", binance[binance.date.ge("2025")], "binance"),
        ("bybit_replication", bybit, "bybit"),
    ]:
        x = frame.dropna(subset=FEATURES).copy()
        p = model.predict_proba(x[FEATURES])[:, 1]
        x["admit"] = p >= .5
        for strategy, subset in [("original", x), ("regime_filter", x[x.admit])]:
            dates = pd.DataFrame({"date": sorted(x.date.unique())})
            metrics = common.compounded_metrics(subset, dates, "pnl_standard_bp")
            rows.append({"period": label, "venue": venue, "strategy": strategy, "auc": roc_auc_score(x.pnl_standard_bp.gt(0), p),
                         "admit_rate": x.admit.mean(), **metrics})
        x[["date", "entry", "admit"] + FEATURES].to_parquet(common.HERE / f"h2_model_{label}_predictions.parquet", index=False)
    common.write_csv("h2_model_results.csv", pd.DataFrame(rows))
    common.save_json("h2_model_gate.json", {"opened": True, "features": FEATURES,
        "train": "Binance 2020-2023", "model": "standardized L2 logistic C=1 threshold=0.5"})


def main():
    period_rows, difference, trade_windows = [], [], []
    enriched_runs = {}
    for venue in ["binance", "bybit"]:
        for symbol in ["ETHUSDT", "BTCUSDT"]:
            bars, _, _ = common.engine.load(venue, symbol)
            days, missing = common.engine.sessions(bars, "US")
            decisions = common.session_decisions(days, "base")
            decisions.to_parquet(common.HERE / f"h2_{venue}_{symbol}_decisions.parquet", index=False)
            for latency in [1, 5]:
                trades, daily = load_run(venue, symbol, latency)
                batch = pd.DataFrame(summaries(trades, daily, "base", latency))
                batch["venue"], batch["symbol"] = venue, symbol
                period_rows += batch.to_dict("records")
                if latency == 1:
                    enriched = common.join_entry_features(trades, decisions)
                    enriched = common.add_exit_diagnostics(enriched, decisions)
                    enriched.to_parquet(common.HERE / f"h2_{venue}_{symbol}_trades_enriched.parquet", index=False)
                    enriched_runs[(venue, symbol)] = (enriched, daily, decisions)
                    end = "09-30" if venue == "binance" else "10-23"
                    trade_windows += trade_window_rows(venue, symbol, enriched, daily, end)
            difference += difference_rows(venue, symbol, decisions, "09-30" if venue == "binance" else "10-23")
            common.save_json(f"h2_{venue}_{symbol}_quality.json", {"sessions": len(days), "missing_sessions": missing,
                "decisions": len(decisions), "breakouts": int(decisions.breakout_side.ne(0).sum())})

    summary = pd.DataFrame(period_rows)
    common.write_csv("h2_period_summary.csv", summary)
    diffs = pd.DataFrame(difference)
    primary = diffs[diffs.symbol.eq("ETHUSDT")].copy()
    primary["p_holm"] = common.stats.holm(primary.p_two_sided.to_numpy())
    diffs = diffs.merge(primary[["venue", "symbol", "metric", "p_holm"]], how="left")
    common.write_csv("h2_2025_2026_differences.csv", diffs)
    common.write_csv("h2_trade_window_comparison.csv", pd.DataFrame(trade_windows))

    association = block_association(enriched_runs[("binance", "ETHUSDT")][0])
    common.write_csv("h2_pre_entry_associations.csv", association)
    run_model(enriched_runs[("binance", "ETHUSDT")][0], enriched_runs[("bybit", "ETHUSDT")][0], association)

    print("\nETH primary differences\n", diffs[diffs.symbol.eq("ETHUSDT")][
        ["venue", "metric", "mean_2025", "mean_2026", "difference_2026_minus_2025", "ci_lo", "ci_hi", "p_holm"]].to_string(index=False))
    print("\nPre-entry associations\n", association.to_string(index=False))
    print("\nTrade windows\n", pd.DataFrame(trade_windows).query("symbol == 'ETHUSDT'")[
        ["venue", "year", "scenario", "trades", "total_pct", "sharpe", "maxdd_pct", "bp_per_turnover", "vwap_exit_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
