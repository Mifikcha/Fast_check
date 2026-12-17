"""H1: BTC Tokyo Monday + RVOL decomposition and matched controls."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common


SCENARIOS = ["gross", "standard", "zero_fee"]
FEATURES = ["realized_volatility", "kaufman_er_30", "adx_14", "relative_volume", "breakout_amplitude_bp"]


def load_variant(variant: str, latency: int):
    stem = common.PARENT / f"v2_binance_BTCUSDT_TOKYO_MON_{variant}_L{latency}"
    trades = common.add_pnl(pd.read_csv(stem.with_name(stem.name + "_trades.csv")), "binance")
    daily = pd.read_csv(stem.with_name(stem.name + "_daily.csv"))
    return trades, daily


def summaries(trades, daily, variant, latency):
    rows = []
    periods = [("full", None), *[(str(y), str(y)) for y in range(2020, 2027)]]
    quarters = sorted(pd.PeriodIndex(pd.to_datetime(daily.date), freq="Q").astype(str).unique())
    periods += [(q, q) for q in quarters]
    execution_scenarios = SCENARIOS if latency == 1 else ["standard_stress", "zero_fee_stress"]
    for label, key in periods:
        if label == "full":
            t, d = trades, daily
        elif "Q" in label:
            tq = pd.PeriodIndex(pd.to_datetime(trades.date), freq="Q").astype(str)
            dq = pd.PeriodIndex(pd.to_datetime(daily.date), freq="Q").astype(str)
            t, d = trades[tq == label], daily[dq == label]
        else:
            t, d = trades[trades.date.str[:4] == label], daily[daily.date.str[:4] == label]
        if d.empty:
            continue
        for scenario in execution_scenarios:
            pnl_col = f"pnl_{scenario}_bp"
            metrics = common.compounded_metrics(t, d, pnl_col)
            metrics.update({"variant": variant, "latency": latency, "period": label, "scenario": scenario,
                            "gross_sum_bp": t.gross_bp.sum(), "funding_sum_bp": t.funding_bp.sum()})
            rows.append(metrics)
    return rows


def tail_stress(trades, daily):
    rows = []
    pnl = "pnl_standard_bp"
    calendar = pd.date_range(daily.date.min(), daily.date.max(), freq="D")
    base_daily = trades.groupby("date")[pnl].sum().reindex(calendar.strftime("%Y-%m-%d"), fill_value=0)
    for unit in ["trade", "day"]:
        values = trades[pnl] if unit == "trade" else base_daily
        full = float(values.sum())
        for n in [5, 10, 20]:
            removed = values.nlargest(n)
            remaining = values.drop(index=removed.index)
            rows.append({"unit": unit, "top_n": n, "full_sum_bp": full, "top_sum_bp": float(removed.sum()),
                         "top_share_of_profit": float(removed.sum() / full), "without_top_sum_bp": float(remaining.sum()),
                         "without_top_mean_bp": float(remaining.mean())})
    return pd.DataFrame(rows)


def matched_control(base, rvol):
    b, r = base.copy(), rvol.copy()
    for x in [b, r]:
        x["stratum"] = pd.PeriodIndex(pd.to_datetime(x.date), freq="Q").astype(str) + "_" + x.side.astype(str)
    rng = np.random.default_rng(common.SEED)
    picks = []
    for stratum, target in r.groupby("stratum").size().items():
        candidates = b.index[b.stratum.eq(stratum)].to_numpy()
        if len(candidates) < target:
            raise AssertionError(f"Matched control shortage {stratum}: {len(candidates)} < {target}")
        picks.append(np.stack([rng.choice(candidates, target, replace=False) for _ in range(common.REPS)]))
    pick = np.concatenate(picks, axis=1)
    gross = b.gross_bp.to_numpy()[pick]
    net = b.pnl_standard_bp.to_numpy()[pick]
    turnover = b.turnover.to_numpy()[pick]
    null = {
        "gross_bp_per_trade": gross.mean(1),
        "net_bp_per_trade": net.mean(1),
        "gross_bp_per_turnover": gross.sum(1) / turnover.sum(1),
        "net_total_bp": net.sum(1),
    }
    all_dates = pd.date_range(min(b.date.min(), r.date.min()), max(b.date.max(), r.date.max()), freq="D")
    date_codes = pd.Categorical(pd.to_datetime(b.date).dt.strftime("%Y-%m-%d"), categories=all_dates.strftime("%Y-%m-%d")).codes
    sharpes = np.empty(common.REPS)
    for i in range(common.REPS):
        d = np.bincount(date_codes[pick[i]], weights=net[i] / 1e4, minlength=len(all_dates))
        sharpes[i] = common.stats.sharpe(d)
    null["daily_sharpe"] = sharpes
    obs_dates = pd.Categorical(pd.to_datetime(r.date).dt.strftime("%Y-%m-%d"), categories=all_dates.strftime("%Y-%m-%d")).codes
    obs_daily = np.bincount(obs_dates, weights=r.pnl_standard_bp / 1e4, minlength=len(all_dates))
    observed = {
        "gross_bp_per_trade": r.gross_bp.mean(),
        "net_bp_per_trade": r.pnl_standard_bp.mean(),
        "gross_bp_per_turnover": r.gross_bp.sum() / r.turnover.sum(),
        "net_total_bp": r.pnl_standard_bp.sum(),
        "daily_sharpe": common.stats.sharpe(obs_daily),
    }
    rows = []
    raw_p = []
    for metric, values in null.items():
        p = (1 + np.count_nonzero(values >= observed[metric])) / (common.REPS + 1)
        raw_p.append(p)
        rows.append({"metric": metric, "observed_rvol": observed[metric], "null_mean": values.mean(),
                     "null_lo": np.quantile(values, .025), "null_hi": np.quantile(values, .975), "p_one_sided": p})
    adjusted = common.stats.holm(np.asarray(raw_p))
    for row, p in zip(rows, adjusted):
        row["p_holm"] = p
    return pd.DataFrame(rows)


def regime_table(enriched):
    rows = []
    for feature in FEATURES:
        valid = enriched.dropna(subset=[feature]).copy()
        valid["tercile"] = pd.qcut(valid[feature].rank(method="first"), 3, labels=["low", "middle", "high"])
        for tercile, group in valid.groupby("tercile", observed=True):
            for scenario in ["standard", "zero_fee"]:
                pnl = group[f"pnl_{scenario}_bp"]
                rows.append({"feature": feature, "tercile": str(tercile), "scenario": scenario, "trades": len(group),
                             "feature_min": group[feature].min(), "feature_max": group[feature].max(),
                             "mean_pnl_bp": pnl.mean(), "sum_pnl_bp": pnl.sum(), "win_rate": pnl.gt(0).mean(),
                             "gross_bp_per_turnover": group.gross_bp.sum() / group.turnover.sum(),
                             "net_bp_per_turnover": pnl.sum() / group.turnover.sum()})
    return pd.DataFrame(rows)


def main():
    bars, _, _ = common.engine.load("binance", "BTCUSDT")
    days, missing = common.engine.sessions(bars, "TOKYO_MON")
    base_decisions = common.session_decisions(days, "base")
    rvol_decisions = common.session_decisions(days, "rvol")
    base_decisions.to_parquet(common.HERE / "h1_base_decisions.parquet", index=False)
    rvol_decisions.to_parquet(common.HERE / "h1_rvol_decisions.parquet", index=False)

    all_summaries = []
    variants = {}
    for variant in ["base", "rvol"]:
        for latency in [1, 5]:
            trades, daily = load_variant(variant, latency)
            variants[(variant, latency)] = (trades, daily)
            all_summaries += summaries(trades, daily, variant, latency)
    summary = pd.DataFrame(all_summaries)
    full_standard = summary[(summary.period == "full") & (summary.scenario == "standard")]
    for variant in ["base", "rvol"]:
        denom = full_standard.loc[full_standard.variant.eq(variant), "sum_bp"].iloc[0]
        mask = (summary.variant == variant) & (summary.scenario == "standard") & summary.period.str.match(r"^\d{4}(Q\d)?$")
        summary.loc[mask, "contribution_to_full_sum"] = summary.loc[mask, "sum_bp"] / denom
    common.write_csv("h1_period_summary.csv", summary)

    rvol, rvol_daily = variants[("rvol", 1)]
    base, _ = variants[("base", 1)]
    enriched = common.join_entry_features(rvol, rvol_decisions)
    enriched.to_parquet(common.HERE / "h1_rvol_trades_enriched.parquet", index=False)
    common.write_csv("h1_tail_stress.csv", tail_stress(rvol, rvol_daily))
    common.write_csv("h1_matched_control.csv", matched_control(base, rvol))
    common.write_csv("h1_regime_terciles.csv", regime_table(enriched))
    common.save_json("h1_quality.json", {"status": "complete", "tested_sessions": len(days), "missing_sessions": missing,
        "base_trades": len(base), "rvol_trades": len(rvol), "decision_rows": len(rvol_decisions),
        "feature_null_rates": enriched[FEATURES].isna().mean().to_dict(),
        "source_sha256": {f.name: common.sha256(f) for f in [common.PARENT / "v2_binance_BTCUSDT_TOKYO_MON_base_L1_trades.csv",
                                                               common.PARENT / "v2_binance_BTCUSDT_TOKYO_MON_rvol_L1_trades.csv"]}})
    print(summary[(summary.variant == "rvol") & summary.period.isin(["full", "2024", "2025", "2026"]) & summary.scenario.isin(["standard", "zero_fee"])][
        ["period", "scenario", "trades", "total_pct", "sharpe", "maxdd_pct", "bp_per_turnover"]].to_string(index=False))
    print("\nMatched control\n", pd.read_csv(common.HERE / "h1_matched_control.csv").to_string(index=False))


if __name__ == "__main__":
    main()
