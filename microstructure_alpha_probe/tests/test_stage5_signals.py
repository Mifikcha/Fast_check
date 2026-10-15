import numpy as np
import pandas as pd

from src.features import ofi_event
from src.stage5_archive import BOOK_COLUMNS, LEVELS, day_seconds
from src.stage5_signals import build_grid, event_targets, expanding_residual, level_ofi, spearman


DAY = "2026-06-02"
T0 = int(day_seconds(DAY)[0] - 1) * 1000


def section(buffers=(0, 250), clock=(1,), events=(1, 2, 3)):
    return {"features": {"obi_levels": [1, 5], "ofi_levels": [1, 5], "ofi_windows_s": [1, 5], "depth_norm_window_s": 30,
                         "vol_window_s": 60, "orthogonalize_vs_past_return": True},
            "max_book_age_s": 60, "latency_buffers_ms": list(buffers), "base_latency_buffer_ms": buffers[-1],
            "horizons": {"clock_s": list(clock), "event_mid_changes": list(events)}}


def book(ts_ms, mids, seed=0):
    rng = np.random.default_rng(seed)
    n = len(ts_ms)
    rows = {"ts": np.asarray(ts_ms, np.int64), "cts": np.asarray(ts_ms, np.int64), "u": np.arange(n), "seq": np.arange(n),
            "kind": np.ones(n, np.int8), "valid": np.ones(n, bool)}
    for i in range(1, LEVELS + 1):
        rows[f"bp{i}"] = np.asarray(mids) - 0.05 - 0.1 * (i - 1)
        rows[f"bs{i}"] = rng.uniform(1, 5, n)
        rows[f"ap{i}"] = np.asarray(mids) + 0.05 + 0.1 * (i - 1)
        rows[f"as{i}"] = rng.uniform(1, 5, n)
    return pd.DataFrame(rows)[BOOK_COLUMNS]


def test_ofi_matches_cont_kukanov_stoikov():
    # rows: (bid price, bid size, ask price, ask size)
    states = np.array([[100.0, 5, 101.0, 4],
                       [100.5, 2, 101.0, 6],    # bid price up: +2 ; ask same: +2 -> 0
                       [100.5, 3, 101.5, 1],    # bid same: +1 ; ask price up: -6 -> +7
                       [100.0, 9, 101.0, 2],    # bid price down: -3 ; ask price down: +2 -> -5
                       [100.0, 9, 101.0, 2]])
    eb, ea = level_ofi(states[:, [0]], states[:, [1]], states[:, [2]], states[:, [3]], np.ones(5, bool))
    ofi = (eb - ea)[:, 0]
    assert ofi.tolist() == [0, 0, 7, -5, 0]
    for k in range(1, 5):
        assert ofi[k] == ofi_event(*states[k - 1], *states[k])
    assert eb[:, 0].tolist() == [0, 2, 1, -3, 0] and ea[:, 0].tolist() == [0, 2, -6, 2, 0]


def test_latency_buffer_kills_peeking_signal():
    rng = np.random.default_rng(1)
    ts = T0 + 100 * np.arange(1, 7200 * 10)                       # 2 h of 100 ms updates
    mids = 1000 + 0.1 * np.cumsum(rng.choice([-1, 1], len(ts)))
    grid, _ = build_grid(book(ts, mids), None, DAY, section(buffers=(0, 250)))
    t_ms = grid["t"].to_numpy() * 1000
    idx = np.searchsorted(ts, t_ms, side="right") - 1
    ahead = np.searchsorted(ts, t_ms + 200, side="right") - 1      # mid 200 ms in the future: a leak
    ok = (idx >= 0) & (ahead < len(ts)) & (t_ms < ts[-1])
    peek = np.full(len(grid), np.nan)
    peek[ok] = mids[ahead[ok]] - mids[idx[ok]]
    ic0, _ = spearman(peek, grid["y_b0_1s"].to_numpy(float))
    ic250, _ = spearman(peek, grid["y_b250_1s"].to_numpy(float))
    assert ic0 > 0.3
    assert abs(ic250) < 0.03


def test_features_are_causal():
    rng = np.random.default_rng(2)
    ts = T0 + 100 * np.arange(1, 3600 * 10)
    mids = 1000 + 0.1 * np.cumsum(rng.choice([-1, 0, 1], len(ts)))
    b = book(ts, mids)
    g1, c1 = build_grid(b, None, DAY, section())
    cut = T0 + 1800 * 1000
    b2 = b.copy()
    late = b2["ts"] > cut
    for i in range(1, LEVELS + 1):
        b2.loc[late, f"bs{i}"] *= 7
        b2.loc[late, f"bp{i}"] += 3
        b2.loc[late, f"ap{i}"] += 3
    g2, _ = build_grid(b2, None, DAY, section())
    past = g1["t"].to_numpy() * 1000 <= cut
    features = [c for c in g1 if c.startswith(("obi_", "ofi_", "bidf_", "askf_", "ret_", "sigma"))]
    assert any(c.endswith("_orth") for c in features) and any(c.endswith("_dn") for c in features)
    pd.testing.assert_frame_equal(g1.loc[past, features], g2.loc[past, features])
    assert not np.allclose(g1.loc[~past, "ofi_l5_w5_dn"].fillna(0), g2.loc[~past, "ofi_l5_w5_dn"].fillna(0))


def test_expanding_residual_uses_only_earlier_points():
    rng = np.random.default_rng(3)
    r = rng.standard_normal(500)
    x = 2 * r + rng.standard_normal(500)
    res1, carry = expanding_residual(x, r, None)
    x2 = x.copy()
    x2[300:] += 100
    res2, _ = expanding_residual(x2, r, None)
    np.testing.assert_allclose(res1[:300], res2[:300], equal_nan=True)
    assert np.isclose(res2[300] - res1[300], 100)          # coefficients at 300 come from points 0..299 only
    assert carry["n"] == 500
    res3, _ = expanding_residual(x[:10], r[:10], carry)                  # carried sums -> fitted from start
    assert np.isfinite(res3).all()


def test_event_horizons_count_mid_changes():
    ts = T0 + np.array([500, 1200, 1500, 2500, 3000, 4000])
    mids = np.array([100.0, 100.0, 101.0, 101.0, 102.0, 101.0])
    change = np.flatnonzero(np.r_[False, mids[1:] != mids[:-1]])
    start = np.array([T0 + 1000])
    for k, (mid, el) in {1: (101, 0.5), 2: (102, 2.0), 3: (101, 3.0)}.items():
        y, elapsed, _ = event_targets(ts[change], mids[change], start, np.array([100.0]), k)
        assert np.isclose(y[0], 1e4 * np.log(mid / 100)) and np.isclose(elapsed[0], el)
    y, _, _ = event_targets(ts[change], mids[change], start, np.array([100.0]), 4)
    assert np.isnan(y[0])
    grid, _ = build_grid(book(ts, mids), None, DAY, section(buffers=(0,)))
    first = grid.iloc[0]
    assert np.isclose(first["y_b0_2ev"], 1e4 * np.log(102 / 100)) and np.isclose(first["elapsed_2ev"], 2.0)
