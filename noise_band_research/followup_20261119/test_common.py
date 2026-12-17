"""Independent synthetic contracts for continuation-only diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd

import common


def feature_day(prices):
    n = len(prices)
    x = np.column_stack([prices, prices + .1, prices - .1, prices, np.ones(n)])
    return {
        "date": "2024-01-08", "x": x, "ts": pd.date_range("2024-01-08", periods=n, freq="min").to_numpy(),
        "mean": np.full(n - 1, .001), "q80": np.full(n - 1, .001), "prevclose": prices[0], "rv": .01,
        "vwap": np.full(n - 1, prices[0]), "rvol": np.full(n - 1, 2.0),
    }


def straight_er_exceeds_choppy():
    straight = feature_day(np.linspace(100, 110, 121))
    choppy = feature_day(100 + np.tile([0, 1], 61)[:121])
    a = common.session_decisions([straight])
    b = common.session_decisions([choppy])
    assert np.isclose(a.loc[a.elapsed.eq(60), "kaufman_er_30"].iloc[0], 1.0)
    assert b.loc[b.elapsed.eq(60), "kaufman_er_30"].iloc[0] < .1


def completed_bars_only():
    day = feature_day(np.linspace(100, 110, 121))
    before = common.session_decisions([day])
    day["x"][60:, :4] *= 9
    after = common.session_decisions([day])
    cols = ["realized_volatility", "kaufman_er_30", "adx_14", "relative_volume", "breakout_amplitude_bp"]
    np.testing.assert_allclose(before.loc[before.elapsed.eq(30), cols], after.loc[after.elapsed.eq(30), cols], equal_nan=True)


def adx_distinguishes_trend():
    straight = feature_day(np.linspace(100, 110, 121))
    choppy = feature_day(100 + np.sin(np.arange(121) * np.pi / 2))
    a = common.session_decisions([straight]).loc[lambda x: x.elapsed.eq(60), "adx_14"].iloc[0]
    b = common.session_decisions([choppy]).loc[lambda x: x.elapsed.eq(60), "adx_14"].iloc[0]
    assert a > b and a > 80


def cost_cashflows_reconcile():
    tr = pd.DataFrame({"gross_bp": [20., -10.], "funding_bp": [-1., 2.], "turnover": [2., 1.9]})
    x = common.add_pnl(tr, "binance")
    np.testing.assert_allclose(x.pnl_standard_bp, tr.gross_bp + tr.funding_bp - 6.5 * tr.turnover)
    np.testing.assert_allclose(x.pnl_zero_fee_bp, tr.gross_bp + tr.funding_bp - 1.5 * tr.turnover)


def exit_diagnostics_identify_vwap():
    tr = pd.DataFrame({"exit": ["2024-01-01T00:31:00.000000000"], "side": [1]})
    decisions = pd.DataFrame({"fill_ts_l1": tr.exit, "target": [0], "close_price": [99.], "vwap_price": [100.]})
    out = common.add_exit_diagnostics(tr, decisions)
    assert out.exit_reason.iloc[0] == "flat_signal" and bool(out.vwap_exit_trigger.iloc[0])


def difference_sign_and_interval():
    left = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=60).strftime("%Y-%m-%d"), "x": np.zeros(60)})
    right = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=60).strftime("%Y-%m-%d"), "x": np.ones(60)})
    diff, lo, hi, p = common.bootstrap_difference(left, right, "x", reps=1000)
    assert diff == lo == hi == 1 and p < .01


if __name__ == "__main__":
    tests = [straight_er_exceeds_choppy, completed_bars_only, adx_distinguishes_trend, cost_cashflows_reconcile,
             exit_diagnostics_identify_vwap, difference_sign_and_interval]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)}/{len(tests)} continuation checks passed")
