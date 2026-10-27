import copy

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src import black76
from src import smile as sm

T0 = pd.Timestamp("2023-05-05 08:00", tz="UTC")
E0 = T0 + pd.Timedelta(days=7)


def flat_smile(F, t, sigma, E=E0):
    return sm.Smile(F, (E - t).total_seconds() / (365 * 86400), (sigma, 0.0, 0.0), 0.0, 99, {})


def fake_market(cfg, asset="BTC", trades=None, perp=None, funding=None):
    m = object.__new__(bt.Market)
    m.asset, m.cfg, m.tick, m.lot = asset, cfg, cfg["costs"]["tick_size"][asset], cfg["assets"][asset]["lot"]
    tr = trades if trades is not None else pd.DataFrame(columns=["ts", "expiry", "strike", "cp", "iv", "amount", "index_price", "mark_price", "block"])
    m.by_exp = {e: g.reset_index(drop=True) for e, g in tr.groupby("expiry")}
    m.first_seen = {e: g.groupby("strike")["ts"].min() for e, g in m.by_exp.items()}
    m.delivery = pd.Series(dtype=float)
    m.perp_open = perp if perp is not None else pd.Series(dtype=float)
    m.funding = funding if funding is not None else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    return m


def spread_entry(S_T, F=30000.0, sigma=0.6):
    return {"F": F, "T": 7 / 365, "S_T": S_T, "K_s": 28500.0, "K_l": 27000.0, "smile": flat_smile(F, T0, sigma)}


BASE = {"hs_mult": 1.0, "maker": False, "measured": None}


@pytest.mark.parametrize("S_T", [31000.0, 27800.0, 25000.0])
def test_put_spread_pnl_by_hand(cfg, S_T):
    m = fake_market(cfg)
    e = spread_entry(S_T)
    u = bt.spread_unit(e, BASE, m)
    s = e["smile"]
    fs, fl = s.fair(28500, False), s.fair(27000, False)
    ds, dl = float(s.delta(28500, False)), float(s.delta(27000, False))
    hs_s = 0.05 if abs(ds) >= 0.15 else 0.08
    hs_l = 0.08 if abs(dl) < 0.15 else 0.05
    fill_s, fill_l = fs - max(hs_s * fs, 5.0), fl + max(hs_l * fl, 5.0)
    fee = min(3e-4 * 30000, 0.07 * fill_s) + min(3e-4 * 30000, 0.07 * fill_l)
    ints, intl = max(28500 - S_T, 0), max(27000 - S_T, 0)
    deliv = (min(1.5e-4 * S_T, 0.125 * ints) if ints else 0) + (min(1.5e-4 * S_T, 0.125 * intl) if intl else 0)
    expect = (fill_s - fill_l) - (ints - intl) - fee - deliv
    assert u["pnl"] == pytest.approx(expect, rel=1e-12)
    if S_T > 28500:
        assert u["pnl"] == pytest.approx(u["credit"] - u["fees"])
    assert -u["pnl"] <= u["max_loss"] + 1e-9
    if S_T < 27000:                                      # full loss: only the delivery bound separates them
        assert u["max_loss"] + u["pnl"] == pytest.approx(2 * 1.5e-4 * 28500 - deliv)


def test_risk_budget_and_min_lot(cfg):
    m = fake_market(cfg)
    u = bt.spread_unit(spread_entry(25000.0), BASE, m)
    for C in (1000, 10_000, 100_000, 1_000_000):
        for B in cfg["capital"]["ladder_steps"]:
            r = bt.size({"BTC": u}, C, B, cfg)
            assert r["q"]["BTC"] * u["max_loss"] <= B / 2 * C + 1e-6
            assert r["pnl"] >= -B / 2 * C - 1e-6                   # worst case of the cycle within the budget
    assert bt.size({"BTC": u}, 100, 0.15, cfg)["q"]["BTC"] == 0      # below_min_lot


def test_ladder_scales_proportionally(cfg):
    m = fake_market(cfg)
    u = bt.spread_unit(spread_entry(27800.0), BASE, m)
    big = 1e9
    cfg2 = copy.deepcopy(cfg)
    cfg2["capital"]["margin_headroom"] = -0.999                       # margin never binds here: test the scaling only
    p15 = bt.size({"BTC": u}, big, 0.15, cfg2)["pnl"]
    p30 = bt.size({"BTC": u}, big, 0.30, cfg2)["pnl"]
    assert p30 / p15 == pytest.approx(2.0, rel=1e-4)


def _zero_cost(cfg):
    c = copy.deepcopy(cfg)
    c["costs"].update(perp_cost_bp=0.0, taker_fee_rate=0.0, delivery_fee_rate=0.0,
                      half_spread_prior=[{"max_abs_delta": 1.01, "hs": 0.0}])
    c["strategy"]["hedge_rebalance_band"] = 0.0
    return c


def _hedged_straddle_pnl(cfg, sigma_iv, sigma_rv, n=3000, seed=1):
    rng = np.random.default_rng(seed)
    days = [T0 + pd.Timedelta(days=k) for k in range(8)]
    out, prem = [], None
    for _ in range(n):
        z = rng.standard_normal(7 * 24)                            # hourly path, hedge only daily
        S = 30000 * np.exp(np.cumsum(np.r_[0, sigma_rv * np.sqrt(1 / (365 * 24)) * z - 0.5 * sigma_rv ** 2 / (365 * 24)]))
        perp = pd.Series(S[::24], index=days)
        m = fake_market(cfg, perp=perp)
        m.smile_at = lambda E, t, fallback=False, m=m: flat_smile(float(m.perp_open[t]), t, sigma_iv)
        e = {"F": 30000.0, "T": 7 / 365, "S_T": S[-1], "t": T0, "expiry": E0, "smile": flat_smile(30000.0, T0, sigma_iv)}
        r = bt.naked_unit(e, [(30000.0, False, -1), (30000.0, True, -1)], BASE, m)
        out.append(r["pnl"])
        prem = r["premium_fair"]
    x = np.array(out)
    return x.mean(), x.std(ddof=1) / np.sqrt(n), prem


def test_hedged_sale_zero_when_iv_equals_rv_positive_when_iv_above(cfg):
    c = _zero_cost(cfg)
    mean, se, prem = _hedged_straddle_pnl(c, 0.6, 0.6)
    assert abs(mean) < max(3.5 * se, 0.03 * prem)
    mean2, se2, _ = _hedged_straddle_pnl(c, 0.8, 0.5)
    assert mean2 > 5 * se2 and mean2 > 0.2 * prem


def test_funding_sign_short_hedge_receives(cfg):
    c = _zero_cost(cfg)
    days = [T0 + pd.Timedelta(days=k) for k in range(8)]
    perp = pd.Series(30000.0, index=days + [T0 + pd.Timedelta(hours=16)])
    fund = pd.Series([0.001], index=[T0 + pd.Timedelta(hours=16)])
    m = fake_market(c, perp=perp, funding=fund)
    m.smile_at = lambda E, t, fallback=False: flat_smile(30000.0, t, 0.6)
    hp = bt.hedge_path(m, {"t": T0, "expiry": E0}, [(28500.0, False, -1)], [-0.25])
    assert hp["h0"] == pytest.approx(-0.25)                         # short put -> short perp
    assert hp["hedge_funding"] == pytest.approx(0.25 * 30000 * 0.001)   # short receives when f > 0


def test_entry_is_causal(cfg):
    rng = np.random.default_rng(3)
    n = 80
    ts = T0 + pd.to_timedelta(rng.uniform(-3500, 3500, n), unit="s")     # half before, half after entry
    K = rng.choice(np.arange(24000, 34001, 500, dtype=float), n)
    tr = pd.DataFrame({"ts": ts, "expiry": E0, "strike": K, "cp": np.where(K < 30000, "P", "C"),
                       "iv": 60 + 20 * np.log(K / 30000) ** 2 * 100 + rng.normal(0, 1, n), "amount": 1.0,
                       "index_price": 30000 + rng.normal(0, 50, n), "mark_price": 0.01, "block": False})
    m = fake_market(cfg, trades=tr)
    m.delivery = pd.Series([29000.0], index=[E0])
    a = bt.entry(m, T0.normalize())
    after = tr["ts"] > T0
    tr2 = tr.copy()
    tr2.loc[after, "iv"] *= 3
    tr2.loc[after, "index_price"] *= 1.2
    tr2.loc[after, "strike"] = 10000.0                                   # even new strikes after t must not be listed
    m2 = fake_market(cfg, trades=tr2)
    m2.delivery = m.delivery
    b = bt.entry(m2, T0.normalize())
    assert a["status"] == b["status"] == "ok"
    for k in ("F", "K_s", "K_l", "K_atm", "atm_iv"):
        assert a[k] == b[k]
    assert a["smile"].fair(a["K_s"], False) == b["smile"].fair(b["K_s"], False)
