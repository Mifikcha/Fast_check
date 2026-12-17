"""Shared, read-only adapters for the frozen Noise Band v2 engine."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = PARENT.parent
VAULT = ROOT.parent / "Fast_test_vault/Агент"
CFG = json.loads((HERE / "preregister.json").read_text(encoding="utf-8"))
SEED = 4824172
REPS = 10_000

sys.path.insert(0, str(PARENT))
import research as engine

_stats_spec = importlib.util.spec_from_file_location(
    "existing_stats", ROOT / ".worktrees/stageF2/target_choice_probe/src/stats.py"
)
stats = importlib.util.module_from_spec(_stats_spec)
_stats_spec.loader.exec_module(stats)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(name: str, value) -> None:
    path = HERE / name
    if path.exists():
        raise FileExistsError(f"Preserve experiment output: {path}")
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_csv(name: str, frame: pd.DataFrame) -> None:
    path = HERE / name
    if path.exists():
        raise FileExistsError(f"Preserve experiment output: {path}")
    frame.to_csv(path, index=False)


def block_indices(dates, reps: int = REPS, block: int = 14, seed: int = SEED):
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    calendar = pd.date_range(dates.min(), dates.max(), freq="D")
    return calendar, stats.block_boot_days(len(calendar), block, reps, np.random.default_rng(seed))


def bootstrap_mean_by_day(frame: pd.DataFrame, value: str, reps=REPS, block=14, seed=SEED):
    daily = frame.groupby("date")[value].agg(["sum", "count"])
    daily.index = pd.to_datetime(daily.index)
    calendar, idx = block_indices(daily.index, reps, block, seed)
    daily = daily.reindex(calendar, fill_value=0)
    sums, counts = daily["sum"].to_numpy(), daily["count"].to_numpy()
    boot = sums[idx].sum(1) / np.maximum(counts[idx].sum(1), 1)
    observed = sums.sum() / counts.sum()
    centered = boot - observed
    p_pos = (1 + np.count_nonzero(centered >= observed)) / (reps + 1)
    return observed, float(np.quantile(boot, .025)), float(np.quantile(boot, .975)), float(p_pos)


def bootstrap_difference(
    left: pd.DataFrame,
    right: pd.DataFrame,
    value: str,
    statistic="mean",
    reps=REPS,
    block=14,
    seed=SEED,
):
    """right - left with independent calendar-block resamples within each period."""
    def daily(frame):
        if statistic == "mean":
            x = frame.groupby("date")[value].agg(["sum", "count"])
        elif statistic == "rate":
            x = frame.groupby("date")[value].agg(["sum", "count"])
        elif statistic == "session_mean":
            x = frame.groupby("date")[value].mean().to_frame("sum")
            x["count"] = 1
        else:
            raise ValueError(statistic)
        x.index = pd.to_datetime(x.index)
        calendar = pd.date_range(x.index.min(), x.index.max(), freq="D")
        return x.reindex(calendar, fill_value=0), calendar

    a, ad = daily(left)
    b, bd = daily(right)
    ai = stats.block_boot_days(len(a), block, reps, np.random.default_rng(seed))
    bi = stats.block_boot_days(len(b), block, reps, np.random.default_rng(seed + 1))
    am = a["sum"].to_numpy()[ai].sum(1) / np.maximum(a["count"].to_numpy()[ai].sum(1), 1)
    bm = b["sum"].to_numpy()[bi].sum(1) / np.maximum(b["count"].to_numpy()[bi].sum(1), 1)
    boot = bm - am
    observed = b["sum"].sum() / b["count"].sum() - a["sum"].sum() / a["count"].sum()
    centered = boot - observed
    p = (1 + np.count_nonzero(np.abs(centered) >= abs(observed))) / (reps + 1)
    return observed, float(np.quantile(boot, .025)), float(np.quantile(boot, .975)), float(p)


def cost_rate(venue: str, scenario: str) -> float:
    fee = 5.0 if venue == "binance" else 5.5
    return {
        "gross": 0.0,
        "standard": fee + 1.5,
        "zero_fee": 1.5,
        "standard_stress": fee + 3.0,
        "zero_fee_stress": 3.0,
    }[scenario]


def add_pnl(trades: pd.DataFrame, venue: str) -> pd.DataFrame:
    out = trades.copy()
    for scenario in ["gross", "standard", "zero_fee", "standard_stress", "zero_fee_stress"]:
        funding = 0 if scenario == "gross" else out.funding_bp
        out[f"pnl_{scenario}_bp"] = out.gross_bp + funding - cost_rate(venue, scenario) * out.turnover
    return out


def compounded_metrics(trades: pd.DataFrame, sessions: pd.DataFrame, pnl_col: str) -> dict:
    dates = pd.date_range(sessions.date.min(), sessions.date.max(), freq="D")
    daily = trades.groupby("date")[pnl_col].sum().reindex(dates.strftime("%Y-%m-%d"), fill_value=0) / 1e4
    equity = np.cumprod(1 + daily.to_numpy())
    peak = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    t = trades[pnl_col]
    wins, losses = t[t > 0], t[t <= 0]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() < 0 else np.inf
    return {
        "calendar_days": len(daily),
        "sessions": len(sessions),
        "trades": len(trades),
        "sum_bp": float(t.sum()),
        "total_pct": float((equity[-1] - 1) * 100),
        "sharpe": float(stats.sharpe(daily.to_numpy())),
        "maxdd_pct": float(np.max(1 - equity / peak) * 100),
        "profit_factor": float(pf),
        "win_rate": float(t.gt(0).mean()),
        "avg_win_bp": float(wins.mean()),
        "avg_loss_bp": float(losses.mean()),
        "turnover": float(trades.turnover.sum()),
        "bp_per_turnover": float(t.sum() / trades.turnover.sum()),
        "breakeven_side_bp": float((trades.gross_bp.sum() + trades.funding_bp.sum()) / trades.turnover.sum()),
    }


def wilder_adx(frame: pd.DataFrame, period=14) -> np.ndarray:
    high, low, close = frame.high, frame.low, frame.close
    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=frame.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=frame.index)
    tr = pd.concat([(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    minus = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    dx = 100 * (plus - minus).abs() / (plus + minus)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().to_numpy()


def session_decisions(days: list[dict], variant: str = "base") -> pd.DataFrame:
    rows = []
    for d in days:
        x, ts, n = d["x"], d["ts"], len(d["x"]) - 1
        bars = pd.DataFrame(x[:-1], columns=["open", "high", "low", "close", "volume"])
        adx = wilder_adx(bars)
        lr = np.log(bars.close).diff()
        session_rv = np.sqrt(lr.pow(2).cumsum()).to_numpy()
        er = np.full(n, np.nan)
        for j in range(30, n):
            denom = np.abs(np.diff(bars.close.to_numpy()[j - 30:j + 1])).sum()
            er[j] = abs(bars.close.iloc[j] - bars.close.iloc[j - 30]) / denom if denom > 0 else 0.0
        upper, lower = engine.bounds(d, "base")
        side = 0
        targets = []
        for elapsed in range(30, n, 30):
            j = elapsed - 1
            p = x[j, 3]
            breakout = int(p > upper[j]) - int(p < lower[j]) if np.isfinite(upper[j]) else 0
            confirmed = int(p > max(upper[j], d["vwap"][j])) - int(p < min(lower[j], d["vwap"][j])) if np.isfinite(upper[j]) else 0
            target = confirmed
            if variant == "rvol" and target != side and not d["rvol"][j] > 1.5:
                target = 0
            amp = np.nan
            if breakout == 1:
                amp = (p / upper[j] - 1) * 1e4
            elif breakout == -1:
                amp = (lower[j] / p - 1) * 1e4
            follow = {}
            for h in (30, 60, 120):
                follow[h] = np.log(x[j + h, 3] / p) * breakout * 1e4 if breakout and j + h < n else np.nan
            duration = np.nan
            vwap_cross = np.nan
            inside = np.nan
            if breakout:
                limit = min(n - 1, j + 120)
                duration = limit - j
                for k in range(j + 1, limit + 1):
                    if breakout * np.log(x[k, 3] / p) <= 0:
                        duration = k - j
                        break
                for k in range(j + 1, n):
                    if (breakout == 1 and x[k, 3] <= d["vwap"][k]) or (breakout == -1 and x[k, 3] >= d["vwap"][k]):
                        vwap_cross = k - j
                        break
                for k in range(j + 1, n):
                    if np.isfinite(upper[k]) and lower[k] <= x[k, 3] <= upper[k]:
                        inside = k - j
                        break
            action = "hold" if target == side else ("entry" if side == 0 and target else "exit" if target == 0 else "reversal")
            rows.append({
                "date": d["date"], "elapsed": elapsed, "signal_ts": str(ts[j] + np.timedelta64(1, "m")),
                "fill_ts_l1": str(ts[elapsed + 1]) if elapsed + 1 < n else None,
                "close_price": p, "vwap_price": d["vwap"][j], "upper_band": upper[j], "lower_band": lower[j],
                "previous_target": side, "target": target, "breakout_side": breakout, "confirmed_side": confirmed,
                "action": action, "realized_volatility": session_rv[j], "kaufman_er_30": er[j], "adx_14": adx[j],
                "relative_volume": d["rvol"][j], "breakout_amplitude_bp": amp,
                "followthrough_30_bp": follow[30], "followthrough_60_bp": follow[60], "followthrough_120_bp": follow[120],
                "false_30": float(follow[30] <= 0) if np.isfinite(follow[30]) else np.nan,
                "false_60": float(follow[60] <= 0) if np.isfinite(follow[60]) else np.nan,
                "false_120": float(follow[120] <= 0) if np.isfinite(follow[120]) else np.nan,
                "positive_duration_minutes": duration, "minutes_to_vwap_cross": vwap_cross,
                "minutes_to_inside_band": inside, "session_minutes": n,
            })
            side = target
            targets.append(target)
        if rows:
            reversals = sum(a * b == -1 for a, b in zip(targets, targets[1:]))
            for row in rows[-len(targets):]:
                row["session_reversals"] = reversals
    return pd.DataFrame(rows)


def join_entry_features(trades: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    features = [
        "realized_volatility", "kaufman_er_30", "adx_14", "relative_volume", "breakout_amplitude_bp",
        "followthrough_30_bp", "followthrough_60_bp", "followthrough_120_bp", "false_30", "false_60", "false_120",
        "positive_duration_minutes", "minutes_to_vwap_cross", "minutes_to_inside_band", "session_reversals",
    ]
    lookup = decisions[decisions.target.ne(0) & decisions.action.isin(["entry", "reversal"])].set_index("fill_ts_l1")
    out = trades.copy()
    joined = lookup.reindex(out.entry)
    if joined[features[:5]].isna().all(axis=1).any():
        missing = out.loc[joined[features[:5]].isna().all(axis=1), "entry"].tolist()[:5]
        raise AssertionError(f"Missing entry features: {missing}")
    for feature in features:
        out[feature] = joined[feature].to_numpy()
    return out


def add_exit_diagnostics(trades: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    lookup = decisions.set_index("fill_ts_l1")
    out = trades.copy()
    reasons, vwap_triggers = [], []
    for row in out.itertuples():
        if row.exit not in lookup.index:
            reasons.append("session_end")
            vwap_triggers.append(False)
            continue
        decision = lookup.loc[row.exit]
        if isinstance(decision, pd.DataFrame):
            decision = decision.iloc[0]
        if int(decision.target) == -int(row.side):
            reasons.append("reversal")
        elif int(decision.target) == 0:
            reasons.append("flat_signal")
        else:
            reasons.append("other")
        crossed = (row.side == 1 and decision.close_price <= decision.vwap_price) or (
            row.side == -1 and decision.close_price >= decision.vwap_price
        )
        vwap_triggers.append(bool(crossed))
    out["exit_reason"] = reasons
    out["vwap_exit_trigger"] = vwap_triggers
    return out


def verify_parent() -> dict:
    parent_cfg = PARENT / "preregister.json"
    verification = json.loads((PARENT / "verification.json").read_text(encoding="utf-8"))
    assert sha256(parent_cfg) == CFG["parent_config_sha256"] == verification["config_sha256"]
    assert sha256(PARENT / "research.py") == verification["research_sha256"]
    engine.self_check()
    checks = []
    for venue, symbol, session, variant, latency in [
        ("binance", "BTCUSDT", "TOKYO_MON", "base", 1),
        ("binance", "BTCUSDT", "TOKYO_MON", "rvol", 1),
        ("binance", "ETHUSDT", "US", "base", 1),
        ("bybit", "ETHUSDT", "US", "base", 1),
    ]:
        bars, ft, fr = engine.load(venue, symbol)
        days, _ = engine.sessions(bars, session)
        actual, daily = engine.backtest(days, ft, fr, bars, variant, latency)
        stem = PARENT / f"v2_{venue}_{symbol}_{session}_{variant}_L{latency}"
        expected = pd.read_csv(stem.with_name(stem.name + "_trades.csv"))
        expected_daily = pd.read_csv(stem.with_name(stem.name + "_daily.csv"))
        for col in ["gross_bp", "funding_bp", "turnover", "entry_price", "exit_price"]:
            np.testing.assert_allclose(actual[col], expected[col], rtol=1e-11, atol=1e-8)
        for col in ["gross_bp", "funding_bp", "turnover"]:
            np.testing.assert_allclose(daily[col], expected_daily[col], rtol=1e-11, atol=1e-8)
        checks.append({"venue": venue, "symbol": symbol, "session": session, "variant": variant, "latency": latency,
                       "trades": len(actual), "gross_bp": actual.gross_bp.sum(), "funding_bp": actual.funding_bp.sum()})
    return {"status": "passed", "parent_config_sha256": sha256(parent_cfg),
            "parent_research_sha256": sha256(PARENT / "research.py"), "checks": checks}
