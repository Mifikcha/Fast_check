import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import core  # noqa: E402
from core import ET, window, next_open, bound_path, beta, passes_filter, price_at, mde, n_needed  # noqa: E402


def et(*a):
    return datetime(*a, tzinfo=ET).astimezone(timezone.utc)


def test_windows_basic_and_dst():
    assert window(et(2026, 3, 9, 16, 5)) == "W1"          # Mon after DST start (Mar 8)
    assert window(et(2026, 3, 9, 7, 0)) == "W3"
    assert window(et(2026, 3, 9, 2, 0)) == "W2"
    assert window(et(2026, 11, 2, 16, 5)) == "W1"         # Mon after DST end (Nov 1)
    assert window(et(2026, 11, 1, 1, 30)) == "W4"         # Sunday 01:30 ambiguous hour -> weekend
    # same UTC hour lands in different ET windows across DST: 20:30 UTC
    assert window(datetime(2026, 3, 6, 20, 30, tzinfo=timezone.utc)) == "RTH"  # EST 15:30
    assert window(datetime(2026, 3, 10, 20, 30, tzinfo=timezone.utc)) == "W1"  # EDT 16:30


def test_weekend_and_sunday_shift():
    assert window(et(2026, 11, 6, 20, 1)) == "W4"         # Fri 20:01
    assert window(et(2026, 11, 7, 12, 0)) == "W4"         # Sat
    assert window(et(2026, 11, 8, 20, 2)) == "W4"         # Sun 20:02 after 2026-08-13 shift -> still internal
    assert window(et(2026, 11, 8, 20, 6)) == "W2"
    assert window(et(2026, 3, 8, 20, 2)) == "W2"          # before the shift internal ended 20:00


def test_holidays():
    assert window(et(2026, 11, 26, 12, 0)) == "W4"        # Thanksgiving
    assert window(et(2026, 11, 25, 21, 0)) == "W4"        # night before holiday
    assert window(et(2026, 11, 26, 21, 0)) == "W2"        # holiday evening, BOATS resumes
    assert window(et(2026, 4, 2, 20, 30)) == "W4"         # Thu before Good Friday
    assert window(et(2026, 7, 3, 21, 0)) == "W4"          # Fri holiday evening -> weekend
    assert next_open(et(2026, 11, 25, 16, 5)) == et(2026, 11, 27, 9, 30)
    assert next_open(et(2026, 4, 2, 16, 5)) == et(2026, 4, 6, 9, 30)
    assert next_open(et(2026, 3, 9, 7, 0)) == et(2026, 3, 9, 9, 30)


def test_bounds_match_docs_example():
    # trade.xyz WTIOIL example: ref 100, +-5%, 2 resets, trigger 90% -> cap 115.76
    path = bound_path(100.0, 0.05, 2, [104.6, 109.8, 130.0])
    assert np.isclose(path[0][1], 110.25) and np.isclose(path[0][0], 99.75)
    assert np.isclose(path[1][1], 115.7625)
    assert np.isclose(path[2][1], 115.7625)               # hard cap
    assert np.isclose(bound_path(100.0, 0.05, 0, [200.0])[0][1], 105.0)  # zero resets = static bound


def test_beta_recovers_known_beta():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-04-01", periods=24 * 40, freq="h", tz="UTC")
    f = rng.normal(0, 0.003, len(idx))
    s = 1.7 * f + rng.normal(0, 0.001, len(idx))
    fb = pd.DataFrame({"c": 100 * np.exp(np.cumsum(f))}, index=idx)
    sb = pd.DataFrame({"c": 50 * np.exp(np.cumsum(s))}, index=idx)
    assert abs(beta(sb, fb, idx[-1]) - 1.7) < 0.05


def test_causality_future_prices_do_not_change_inputs():
    idx = pd.date_range("2026-04-01", periods=24 * 40, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    c = pd.DataFrame({"c": 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(idx))))}, index=idx)
    t0 = idx[24 * 35]
    d = pd.DataFrame({"c": c.c.resample("D").last(), "v": 1e5}).dropna()
    b1, f1 = beta(c, c, t0), passes_filter(d, t0)
    c2, d2 = c.copy(), d.copy()
    c2.loc[c2.index >= t0, "c"] *= 3
    d2.loc[d2.index >= t0.normalize(), ["c", "v"]] *= 10
    assert beta(c2, c2, t0) == b1 and passes_filter(d2, t0) == f1


def test_filter_listing_and_adv():
    idx = pd.date_range("2026-01-01", periods=60, freq="D", tz="UTC")
    d = pd.DataFrame({"c": 100.0, "v": 2e4}, index=idx)         # $2M/day
    assert passes_filter(d, idx[40] + pd.Timedelta(hours=21))[0]
    assert not passes_filter(d, idx[20])[0]                     # listed < 30 days
    d.v = 5e3                                                   # $0.5M/day
    assert not passes_filter(d, idx[40])[0]


def test_price_at_bar_containing_t():
    idx = pd.date_range("2026-04-01", periods=3, freq="h", tz="UTC")
    b = pd.DataFrame({"c": [1.0, 2.0, 3.0]}, index=idx)
    assert price_at(b, idx[1] + pd.Timedelta(minutes=5)) == 2.0
    assert np.isnan(price_at(b, idx[2] + pd.Timedelta(hours=2)))


def test_mde_and_n_needed_consistent():
    m = mde(0.04, 100)
    assert np.isclose(m, 2.486 * 0.004, rtol=1e-3)
    assert n_needed(0.04, m) in (100, 101)


def test_event_selection_independent_of_prices():
    import events
    ev1 = events.build(price_seed=None)
    ev2 = events.build(price_seed=123)        # permuted candle closes
    assert ev1[["sym", "t0"]].equals(ev2[["sym", "t0"]])
