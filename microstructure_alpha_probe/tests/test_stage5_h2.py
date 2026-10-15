from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.h2_test import evaluate_pair, run_h2, signals, summarize_pair
from src.screening_data import MINUTE_MS, to_ms


def _grid(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    start = to_ms("2026-01-01T00:00:00Z")
    return 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n))), start + np.arange(n) * MINUTE_MS


def test_signals_use_only_data_up_to_entry() -> None:
    close, ms = _grid(600)
    funding = pd.DataFrame({"ts_ms": [ms[100] + MINUTE_MS, ms[400]], "value": [0.0001, -0.0002]})
    oi = pd.DataFrame({"ts_ms": ms[::5], "value": np.arange(len(ms[::5]), dtype=float)})
    base = signals(close, ms, btc_close=close, funding=funding, oi=oi, oi_lag_min=5)
    future = close.copy()
    future[301:] *= 1.3
    changed = signals(future, ms, btc_close=future, funding=funding, oi=oi, oi_lag_min=5)
    for name in base:
        np.testing.assert_array_equal(base[name][:301], changed[name][:301])
    assert base["funding_contrarian"][100] == -1 and np.isnan(base["funding_contrarian"][99])
    assert base["mom_60"][300] == np.sign(np.log(close[300] / close[240])) == -base["rev_60"][300]
    assert np.isnan(base["mom_240"][239])


def test_trades_skip_missing_minutes_count_zero_moves_as_wrong_and_pay_cost() -> None:
    close, ms = _grid(400)
    close[[150, 151]] = close[149]          # zero move into minute 151 for an entry at 150 (h = 1 below)
    close[300] = np.nan
    signal = np.ones(400)
    trades = evaluate_pair(close, ms, signal, np.ones(400, bool), horizon=10, cost_bps=11.0,
                           period=(int(ms[0]), int(ms[-1]), int(ms[200])), max_phases=60)
    entries = (trades["start_ms"] - ms[0]) // MINUTE_MS
    assert not entries.between(290, 300).any()
    assert (np.diff(np.sort(trades.loc[trades["phase"] == 0, "start_ms"])) >= 10 * MINUTE_MS).all()
    one = evaluate_pair(close, ms, signal, np.ones(400, bool), horizon=1, cost_bps=11.0,
                        period=(int(ms[150]), int(ms[151]), int(ms[151])), max_phases=60)
    assert len(one) == 1 and not one["correct"].iloc[0] and one["net_bps"].iloc[0] == pytest.approx(-11.0)
    summary = summarize_pair(trades)
    assert summary["days"] == 1 and np.isnan(summary["p_value"])    # < 3 days: no test


def test_refuses_to_run_before_the_period_is_complete(tmp_path) -> None:
    with pytest.raises(ValueError, match="not complete"):
        run_h2(root=tmp_path, runs_root=tmp_path / "runs", fetch=False,
               now=datetime(2026, 10, 29, 12, tzinfo=timezone.utc))
    assert not (tmp_path / "runs").exists()


def test_h1_signals_are_causal_and_targets_need_clean_paths() -> None:
    import json as _json
    from src.h1_pilot import evaluate, symbol_frame
    n = 40_000
    rng = np.random.default_rng(1)
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    ticks = pd.DataFrame({"second_utc_ms": np.arange(n) * 1000, "bid": mid - 0.01, "ask": mid + 0.01,
                          "bid_size": rng.uniform(1, 3, n), "ask_size": rng.uniform(1, 3, n)})
    book = _json.dumps({"result": {"b": [["99", "3"]] * 5, "a": [["101", "1"]] * 5}})
    grid = symbol_frame(ticks, pd.DataFrame({"received_utc_ms": [500_500], "raw": [book]}), 0, n - 1)
    assert np.isnan(grid.loc[500, "obi5"]) and grid.loc[501, "obi5"] == pytest.approx(0.5)   # received at 500.5 s
    assert np.isnan(grid.loc[591, "obi5"])                                                    # older than 90 s
    changed = symbol_frame(ticks.assign(bid_size=np.where(np.arange(n) > 20_000, 9.0, ticks["bid_size"])),
                           pd.DataFrame(columns=["received_utc_ms", "raw"]), 0, n - 1)
    pd.testing.assert_series_equal(grid["l1_imbalance_60s"].iloc[:20_001], changed["l1_imbalance_60s"].iloc[:20_001])
    count = lambda g: sum(r["n_median"] for r in evaluate(g, 900, entry_grid_s=60, coverage=0.98,
                                                          high=pd.Series(dtype=bool), cost_bps=0.0)
                          if r["regime"] == "all" and r["signal"] == "l1_imbalance")
    full = count(grid)
    gap = grid.copy()
    gap.iloc[10_000:10_600, gap.columns.get_loc("mid")] = np.nan   # 10 min hole removes every path through it
    assert count(gap) < full
