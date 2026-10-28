import numpy as np
import pandas as pd
import pytest

from conftest import synth
from src import backtest, clean, signals
from src.costs import CostModel

D = pd.Timedelta(days=1)


def daily(prices: dict[str, list[float]], start="2020-01-01"):
    idx = pd.date_range(start, periods=len(next(iter(prices.values()))), freq="D", tz="UTC")
    return pd.DataFrame(prices, index=idx, dtype=float)


def test_signal_by_hand_and_no_lookahead():
    p = daily({"A": np.exp(np.r_[np.zeros(100), np.linspace(0, 1, 10)]), "B": np.exp(np.linspace(1, 0, 110))})
    t = p.index[-1] + D                                   # Monday after the last candle: P_t = last close
    s = signals.tsmom_signal(p, t, ["A", "B"], [7, 28, 84])
    assert s["A"] == 1 and s["B"] == -1
    q = pd.concat([p, pd.DataFrame({"A": [1e-6, 1e6], "B": [1e6, 1e-6]}, index=[t, t + D])])
    assert signals.tsmom_signal(q, t, ["A", "B"], [7, 28, 84]).equals(s)
    mix = signals.tsmom_signal(daily({"A": np.r_[np.full(80, 2.0), np.full(20, 1.0), np.linspace(1, 1.5, 10)]}),
                               t, ["A"], [7, 28, 84])
    assert mix["A"] == pytest.approx(1 / 3)               # 7 d up, 28 d up, 84 d down


def test_cov_and_sigma_use_past_only():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0, 0.02, (400, 2)), index=pd.date_range("2020-01-01", periods=400, tz="UTC"), columns=["A", "B"])
    t = r.index[300]
    c1 = signals.ewma_cov(r, t, ["A", "B"], 60, 730)
    r2 = r.copy()
    r2.loc[t:] *= 50
    assert np.allclose(c1, signals.ewma_cov(r2, t, ["A", "B"], 60, 730))


def test_vol_target_and_caps(cfg):
    st = cfg["strategy"]
    sig = np.array([0.4, 0.8])
    cov = pd.DataFrame(np.diag(sig ** 2), index=["A", "B"], columns=["A", "B"])
    w, info = signals.target_weights(pd.Series([1.0, -1.0], index=["A", "B"]), cov, st, 0.20)
    # equal risk: |w_A| sigma_A == |w_B| sigma_B, predicted vol == 20%
    assert abs(w["A"]) * 0.4 == pytest.approx(abs(w["B"]) * 0.8)
    assert np.sqrt(w.to_numpy() @ cov.to_numpy() @ w.to_numpy()) == pytest.approx(0.20)
    # very low vol -> per-asset and gross caps bind
    low = pd.DataFrame(np.diag(np.full(10, 0.01 ** 2)), index=list("abcdefghij"), columns=list("abcdefghij"))
    w, _ = signals.target_weights(pd.Series(1.0, index=low.index), low, st, 0.20)
    assert w.abs().max() <= st["max_abs_weight"] + 1e-12 and w.abs().sum() == pytest.approx(st["max_gross"])


def test_no_trade_zone():
    assert signals.no_trade(0.40, 0.35, 0.25, 0.02)       # |0.05| <= 0.10
    assert not signals.no_trade(0.40, 0.25, 0.25, 0.02)   # |0.15| > 0.10
    assert signals.no_trade(0.0, 0.004, 0.25, 0.02)       # floor 0.02 -> zone 0.005
    assert not signals.no_trade(0.0, 0.006, 0.25, 0.02)


def test_universe_by_past_turnover_and_listing_age(cfg):
    days = pd.date_range("2020-01-01", periods=200, freq="D", tz="UTC")
    qv = pd.DataFrame({"BTCUSDT": 1e9, "ETHUSDT": 1e8, "OLD": 5e8, "NEW": 1e10}, index=days)
    qv.loc[: days[149], "NEW"] = np.nan                   # NEW listed on day 150
    close = qv.notna().astype(float).where(qv.notna())
    t = days[160] + D
    c = {**cfg, "universe": {**cfg["universe"], "top_n": 2}}
    u = clean.universe(c, {"qv_d": qv, "close_d": close}, pd.DatetimeIndex([t]))[t]
    assert "NEW" not in u and u[:2] == ["BTCUSDT", "OLD"] and "ETHUSDT" in u
    qv2 = qv.copy()
    qv2.loc[t:, "OLD"] = 1.0                              # future turnover must not matter
    assert clean.universe(c, {"qv_d": qv2, "close_d": close}, pd.DatetimeIndex([t]))[t] == u


def _one_asset_run(cfg, prices, funding=None, w=1.0, **kw):
    data = synth(prices, funding=funding)
    mk = backtest.Market(data)
    t = pd.Timestamp("2020-01-06", tz="UTC")
    pre = {t: {"members": ["BTCUSDT"], "sign": {}, "cov": None, "btc_26w": np.nan}}
    spec = backtest.Spec("B1", benchmark="btc")
    return backtest.run(cfg, mk, pre, spec, CostModel(cfg), **kw)


def test_funding_sign_and_intervals(cfg):
    n = 24 * 20
    p = np.full(n, 100.0)
    for interval in (8, 4, 1):
        ts = pd.date_range("2020-01-06 01:00", "2020-01-13 01:00", freq=f"{interval}h", tz="UTC")[1:]   # (e, e_next]
        fund = [("BTCUSDT", x, 0.0001 * interval / 8) for x in ts]
        tot, rows = _one_asset_run(cfg, {"BTCUSDT": p}, fund, maker=True)
        assert rows["n_fund"].iloc[0] == len(ts) == 7 * 24 // interval
        assert tot["funding"].iloc[0] == pytest.approx(-21 * 0.0001)      # long pays the same per day for any interval
    fund = [("BTCUSDT", "2020-01-06 08:00", -0.001)]
    tot, _ = _one_asset_run(cfg, {"BTCUSDT": p}, fund, maker=True)
    assert tot["funding"].iloc[0] == pytest.approx(0.001)                 # negative rate: the long receives


def test_delisting_closes_at_last_price_with_double_cost(cfg):
    n = 24 * 20
    p = np.full(n, 100.0)
    p[24 * 5 + 1: 24 * 5 + 5] = 90.0                                      # 2020-01-06 01:00..04:59 trades at 90
    p[24 * 5 + 5:] = np.nan                                               # stops trading inside the week
    tot, rows = _one_asset_run(cfg, {"BTCUSDT": p})
    r = rows.iloc[0]
    assert r["delisted"] == 1 and r["p1"] == 90.0
    one_side = CostModel(cfg).trade("BTCUSDT", 1.0, 1e5, 0.0)["fee"]
    assert r["fee"] == pytest.approx(one_side * (1 + 2 * 0.9 / 1.0))      # entry + 2x on the exit notional


def test_impact_grows_with_notional(cfg):
    cm = CostModel(cfg)
    for sym in ("BTCUSDT", "DOGEUSDT", "NOT_IN_STAGE4"):
        c = [cm.trade(sym, 1.0, n, 1e6)["impact"] / 1.0 for n in (500, 5e3, 3e4, 2e5)]
        assert all(b >= a for a, b in zip(c, c[1:]))
    assert cm.impact_bp(cm.row("DOGEUSDT", 0)[0], 2e5)[1]                # beyond 50 000: extrapolated, flagged


def test_lot_rounding_drops_small_positions(cfg):
    n = 24 * 20
    p = np.full(n, 50_000.0)
    lots = {"BTCUSDT": (0.001, 5.0)}
    tot, rows = _one_asset_run(cfg, {"BTCUSDT": p}, capital=40.0, lots=lots, maker=True)   # 0.0008 BTC rounds to 0.001
    assert rows["w"].iloc[0] == pytest.approx(0.001 * 50_000 / 40)
    tot, rows = _one_asset_run(cfg, {"BTCUSDT": p}, capital=20.0, lots=lots, maker=True)   # 0.0004 BTC -> 0
    assert tot["lot_dropped"].iloc[0] == 1 and rows["w"].iloc[0] == 0


def test_end_to_end_on_random_walks(cfg):
    rng = np.random.default_rng(1)
    n = 24 * 365 * 2
    syms = ["BTCUSDT", "ETHUSDT"] + [f"S{i}USDT" for i in range(25)]
    P = {s: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))) for s in syms}
    P["S5USDT"][n // 2:] = np.nan                                         # one delisting
    data = synth(P, start="2019-09-01")
    weeks = clean.mondays(cfg, "2020-01-06", "2021-06-28")
    pre = {t: v for t, v in backtest.precompute(cfg, data, clean.universe(cfg, data, weeks)).items() if v["members"]}
    tot, rows = backtest.run(cfg, backtest.Market(data), pre, backtest.specs(cfg)["T"], CostModel(cfg))
    assert tot["r"].notna().all() and len(tot) == len(pre)
    assert (rows.groupby("t")["w_target"].apply(lambda w: w.abs().sum()) <= 3 + 1e-9).all()
    assert tot["delisted"].sum() <= 1 and "S5USDT" not in set(rows.loc[rows["t"] > pd.Timestamp("2020-09-15", tz="UTC"), "symbol"])
    assert 0.08 < tot["r"].std() * np.sqrt(52) < 0.35                    # near the 20% target on independent walks
