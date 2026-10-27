import numpy as np
import pandas as pd
import pytest

from src import black76, costs
from src import smile as sm


def test_black76_table_and_parity():
    # F = K = 100, T = 1, sigma = 20%: call = put = 100 (2 N(0.1) - 1) = 7.9656
    assert float(black76.price(100, 100, 1, 0.2, True)) == pytest.approx(7.96557, abs=1e-4)
    assert float(black76.price(100, 100, 1, 0.2, False)) == pytest.approx(7.96557, abs=1e-4)
    F, T, s = 30000.0, 7 / 365, 0.6
    for K in (24000, 28000, 30000, 33000):
        c, p = float(black76.price(F, K, T, s, True)), float(black76.price(F, K, T, s, False))
        assert c - p == pytest.approx(F - K, abs=1e-6)


def test_delta_vega_numeric_and_iv_inverse():
    F, K, T, s, h = 2500.0, 2300.0, 7 / 365, 0.7, 1e-3
    for call in (True, False):
        num = (black76.price(F + h, K, T, s, call) - black76.price(F - h, K, T, s, call)) / (2 * h)
        assert float(black76.delta(F, K, T, s, call)) == pytest.approx(float(num), abs=1e-6)
        assert black76.implied_vol(float(black76.price(F, K, T, s, call)), F, K, T, call) == pytest.approx(s, abs=1e-8)
    nv = (black76.price(F, K, T, s + 1e-5, True) - black76.price(F, K, T, s - 1e-5, True)) / 2e-5
    assert float(black76.vega(F, K, T, s)) == pytest.approx(float(nv), rel=1e-5)


def _trades(F, coef, t, n=60, seed=0, noise=0.01):
    rng = np.random.default_rng(seed)
    K = rng.choice(np.arange(0.8, 1.2, 0.025) * F, n)
    k = np.log(K / F)
    iv = (coef[0] + coef[1] * k + coef[2] * k * k + rng.normal(0, noise, n)) * 100
    return pd.DataFrame({"strike": K, "cp": np.where(K < F, "P", "C"), "iv": iv, "amount": rng.uniform(0.1, 5, n),
                         "index_price": F, "mark_price": 0.01, "ts": t - pd.to_timedelta(rng.uniform(0, 3500, n), unit="s"),
                         "block": False})


def test_smile_recovers_quadratic_and_picks_by_delta(cfg):
    t = pd.Timestamp("2023-05-05 08:00", tz="UTC")
    E = t + pd.Timedelta(days=7)
    coef = (0.55, -0.4, 2.0)
    s = sm.fit(_trades(30000.0, coef, t), t, E, cfg)
    assert s.coef is not None
    assert np.allclose(s.coef, coef, atol=[0.01, 0.06, 0.6])
    listed = np.arange(20000, 40001, 500, dtype=float)
    Ks = sm.pick(s, listed, -0.25)
    d = s.delta(listed, False)
    assert Ks == listed[np.argmin(np.abs(d + 0.25))]
    Kl = sm.pick(s, listed, -0.10, below=Ks)
    assert Kl < Ks and abs(float(s.delta(Kl, False)) + 0.10) < 0.05


def test_smile_needs_strikes_below_forward(cfg):
    t = pd.Timestamp("2023-05-05 08:00", tz="UTC")
    tr = _trades(30000.0, (0.5, 0, 0), t)
    tr = tr[tr["strike"] >= 30000]                    # nothing below F -> fallback quotes, not a smile
    s = sm.fit(tr, t, t + pd.Timedelta(days=7), cfg)
    assert s is not None and s.coef is None and s.quotes
    K = next(iter(s.quotes))
    assert np.ndim(s.delta(K, False)) == 0 and s.delta(np.array(list(s.quotes)), False).shape == (len(s.quotes),)
    assert sm.pick(s, np.array([]), -0.25) in s.quotes                  # fallback prices only quoted strikes


def test_fee_caps():
    assert costs.option_fee(100.0, 30000, 0.0003, 0.07) == pytest.approx(7.0)       # 7% of price binds (9 > 7)
    assert costs.option_fee(1000.0, 30000, 0.0003, 0.07) == pytest.approx(9.0)      # 0.03% of index binds
    assert costs.delivery_fee(0.0, 30000, 0.00015, 0.125) == 0.0                     # OTM: no delivery fee
    assert costs.delivery_fee(10.0, 30000, 0.00015, 0.125) == pytest.approx(1.25)   # 12.5% of intrinsic binds
    assert costs.delivery_fee(1000.0, 30000, 0.00015, 0.125) == pytest.approx(4.5)
    assert costs.fill(100.0, 0.05, 5.0, -1) == pytest.approx(95.0)
    assert costs.fill(20.0, 0.05, 5.0, -1) == pytest.approx(15.0)                    # one-tick floor
    assert costs.fill(3.0, 0.05, 5.0, -1) == 0.0                                     # never pay to sell


def test_strikes_limited_to_traded_range_and_flat_outside(cfg):
    t = pd.Timestamp("2023-10-20 08:00", tz="UTC")
    s = sm.fit(_trades(1600.0, (0.3, -0.5, 3.0), t), t, t + pd.Timedelta(days=7), cfg)
    lo, hi = s.k_range
    listed = np.array([1000.0, 1300.0, 1500.0, 1600.0, 1800.0, 2600.0])
    K = s.strikes(listed)
    assert 1000.0 not in K and 2600.0 not in K and 1500.0 in K
    assert float(s.sigma(1000.0)) == pytest.approx(float(s.sigma(1600.0 * np.exp(lo))))
    assert sm.pick(s, listed, -0.10) >= 1600.0 * np.exp(lo)
