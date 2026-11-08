"""Stage M3 tests on synthetic data: time alignment, causality, Si/CR cross, funding nights, liquidation, oracle, locks."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import m3, m3_model as M  # noqa: E402
from src.common import ROOT, HoldoutLocked  # noqa: E402

WIN = [["07:00", "10:00"], ["10:00", "14:00"], ["14:05", "18:50"], ["19:00", "23:50"]]


def _candles(start_msk, n, price=100.0, secid="GDZ4", step=0.0):
    t = pd.date_range(start_msk, periods=n, freq="min")
    px = price + step * np.arange(n)
    return pd.DataFrame({"begin": t, "open": px, "close": px, "high": px, "low": px, "volume": 1.0, "secid": secid})


def test_time_alignment_msk_to_utc_and_closed_side():
    m = M.moex_minutes(_candles("2024-01-10 10:00", 30), WIN)
    assert m.index[0] == pd.Timestamp("2024-01-10 07:00")              # 10:00 MSK = 07:00 UTC
    ext_idx = pd.date_range("2024-01-10 06:50", "2024-01-13 08:00", freq="min")   # through Saturday
    ext = pd.DataFrame({"close": 100.0, "high": 100.0, "low": 100.0, "volume": 1.0}, index=ext_idx)
    p = M.panel(m, ext)
    assert not p.loc["2024-01-10 06:55", "common"]                     # MOEX not yet open
    assert p.loc["2024-01-10 07:05", "common"]
    assert not p.loc["2024-01-13 07:05", "common"]                     # Saturday: external only
    on = M.utc_session_open(pd.DatetimeIndex(["2024-01-10 03:59", "2024-01-10 04:00", "2024-01-10 11:02",
                                              "2024-01-10 20:50"]), WIN)
    assert on.tolist() == [False, True, False, False]                  # 14:02 MSK = clearing, 23:50 MSK = closed


def _synthetic_common(days=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex([pd.Timestamp("2024-01-01 07:00") + pd.Timedelta(days=d, minutes=m)
                            for d in range(days) for m in range(0, 600, 10)])
    s = rng.normal(0, 5, len(idx)) + 20
    p = pd.DataFrame({"common": True, "s": s, "m_secid": "GDZ4", "m_day": (idx + M.MSK).normalize(),
                      "m_close": 100 * np.exp(s / 1e4), "e_close": 100.0}, index=idx)
    return p


def test_deviation_is_causal():
    cfg = {"window_days": 20, "min_days_same_segment": 5}
    p = _synthetic_common()
    c1 = M.deviation(p, cfg, "median")
    p2 = p.copy()
    cut = pd.Timestamp("2024-01-25")
    p2.loc[p2.index >= cut, "s"] += 500.0                              # change only the future
    c2 = M.deviation(p2, cfg, "median")
    before = c1.index < cut
    assert np.allclose(c1.loc[before, "d"].fillna(-1), c2.loc[before, "d"].fillna(-1))
    assert np.allclose(c1.loc[before, "sigma"].fillna(-1), c2.loc[before, "sigma"].fillna(-1))
    day = pd.Timestamp("2024-01-25")                                   # the norm of a day uses only earlier days
    n = M.daily_norm(p["s"], p["m_day"], p["m_secid"], 20, 5)
    prev = p[(p["m_day"] < day) & (p["m_day"] >= day - pd.Timedelta(days=20))]["s"]
    assert n.loc[n["day"] == day, "norm"].iloc[0] == pytest.approx(prev.median())


def test_norm_restarts_at_roll():
    p = _synthetic_common(30)
    p.loc[p.index >= "2024-01-20", "m_secid"] = "GDH5"
    n = M.daily_norm(p["s"], p["m_day"], p["m_secid"], 20, 5)
    new = n[n["seg"] == "GDH5"]
    assert new["day"].min() == pd.Timestamp("2024-01-25")             # 5 days of the new contract first


def test_cross_rate_si_cr_same_expiry_only():
    idx = pd.date_range("2024-03-01 07:00", periods=3, freq="min")
    si = pd.DataFrame({"close": [90000.0, 90000.0, 91000.0], "traded": True, "secid": ["SiM4", "SiM4", "SiU4"],
                       "day": idx.normalize()}, index=idx)
    cr = pd.DataFrame({"close": [12.5, 12.5, 12.6], "traded": True, "secid": ["CRM4", "CRH4", "CRM4"],
                       "day": idx.normalize()}, index=idx)
    x = M.cross_usdcny(si, cr)
    assert len(x) == 1 and x["close"].iloc[0] == pytest.approx(90000 / 12500)


def test_theoretical_carry_term():
    idx = pd.DatetimeIndex(["2024-01-01 12:00"])
    r = pd.Series([5.0], index=[pd.Timestamp("2023-12-29")])
    c = M.carry_theo(idx, pd.Series(["GDH4"], index=idx), {"GDH4": pd.Timestamp("2024-07-01 12:00")}, r)
    assert c.iloc[0] == pytest.approx(1e4 * 0.05 * 182 / 365)


def test_funding_every_payment_including_weekend():
    f = pd.Series(0.0001, index=pd.date_range("2024-01-01", "2024-01-31", freq="8h"))
    # Friday 2024-01-05 12:00 -> Monday 2024-01-08 12:00 = 9 payments (3 per day incl. Sat, Sun)
    assert M.funding_bps(f, pd.Timestamp("2024-01-05 12:00"), pd.Timestamp("2024-01-08 12:00")) == pytest.approx(9.0)


def _liq_panel(ext_jump):
    idx = pd.date_range("2024-01-10 07:00", periods=10, freq="min")
    p = pd.DataFrame({"m_close": 100.0, "m_high": 100.0, "m_low": 100.0, "e_close": 100.0, "e_high": 100.0,
                      "e_low": 100.0}, index=idx)
    p.iloc[5:, p.columns.get_loc("e_high")] = 100 * (1 + ext_jump)
    p.iloc[5:, p.columns.get_loc("e_close")] = 100 * (1 + ext_jump)
    p.iloc[5:, p.columns.get_loc("m_close")] = 100 * (1 + ext_jump)    # MOEX leg gains the same: no transfer possible
    return p


def test_liquidation_closes_both_legs_without_margin_transfer():
    p = _liq_panel(0.25)
    leg = M.Leg(0.0, 0.0, 0.08, pd.Series(dtype=float))
    hit = M.liquidation(p, p.index[0], p.index[-1], +1, 0.08, 5)     # long MOEX, short external at L = 5
    assert hit == (p.index[5], "external")
    row = M._close(p, p.index[0], hit[0], +1, leg, liq_leg="external", L=5)
    assert row["liquidated"]
    # external loses exactly its margin (20%), MOEX leg is closed at the same minute at +25%: net +5%, both closed
    assert row["price_bps"] == pytest.approx(1e4 * (0.25 - 0.20))
    assert row["exit_utc"] == p.index[5]
    assert M.liquidation(_liq_panel(0.15), p.index[0], p.index[-1], +1, 0.08, 5) is None
    assert M.liquidation(_liq_panel(0.15), p.index[0], p.index[-1], +1, 0.08, 10)[1] == "external"


def test_oracle_matches_brute_force():
    rng = np.random.default_rng(3)
    s = np.cumsum(rng.normal(0, 3, 7))
    seg = np.array(["a"] * 4 + ["b"] * 3)
    pnl, pos = M.oracle(s, seg, 1.0, 1)
    best = -np.inf
    for path in itertools.product([-1, 0, 1], repeat=6):               # position held over (i, i+1]
        if path[3] != 0:                                               # flat over (3, 4]: the a -> b boundary
            continue
        pth = np.array(path)
        v = float(np.sum(pth * np.diff(s))) - np.abs(np.diff(np.r_[0, pth, 0])).sum()
        best = max(best, v)
    assert pnl == pytest.approx(best)
    assert pos[3] == 0


def test_control_lock(tmp_path, monkeypatch):
    cfg = {"periods": {"control": ["2025-07-01", "2026-11-07"]}}
    with pytest.raises(HoldoutLocked):
        m3.control_guard("2025-07-01", cfg)
    m3.control_guard("2025-06-30", cfg)
    f = tmp_path / "opened.json"
    f.write_text("{}")
    monkeypatch.setattr(m3, "HOLDOUT_M3", f)
    with pytest.raises(HoldoutLocked):
        m3.open_holdout_once()


def test_m1_m2_files_unchanged():
    before = ROOT / "logs" / "m1m2_hashes_before_M3_normalized.json"
    if not before.exists():
        pytest.skip("no snapshot")
    h = json.loads(before.read_text(encoding="utf-8"))
    norm = lambda b: b.replace(b"\r\n", b"\n").replace(b"\r", b"")  # git autocrlf rewrites line endings
    changed = [f for f, v in h.items() if hashlib.sha256(norm((ROOT / f).read_bytes())).hexdigest() != v]
    assert changed == []


def test_zero_volume_external_minute_is_not_common():
    m = M.moex_minutes(_candles("2024-01-10 10:00", 3), WIN)
    ext = pd.DataFrame({"close": 100.0, "high": 100.0, "low": 100.0, "volume": [1.0, 0.0, 2.0]}, index=m.index[:3])
    assert M.panel(m, ext)["common"].iloc[:3].tolist() == [True, False, True]
