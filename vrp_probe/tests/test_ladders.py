import numpy as np
import pandas as pd

from src import metrics as mt
from src import pipeline as pl


def _unit(pnl, max_loss=2000.0):
    return {"max_loss": max_loss, "pnl": pnl, "margin_cross": 3000.0, "margin_pm": 1200.0, "fair_s": 500.0, "fill_s": 475.0,
            "fair_l": 100.0, "fill_l": 108.0}


def test_prob_dd_extremes(cfg):
    assert mt.prob_dd(np.zeros(100), cfg)["p_dd_gt_50"] == 0.0
    assert mt.prob_dd(np.full(100, -0.1), cfg)["p_dd_gt_50"] == 1.0
    assert mt.max_dd(np.array([0.1, -0.5, 0.2])) == 0.5


def test_ladders_and_step_choice(cfg):
    rng = np.random.default_rng(0)
    days = pd.date_range("2022-01-07", periods=120, freq="7D", tz="UTC")
    units = {d: {"BTC": _unit(rng.choice([150.0, -1000.0], p=[0.92, 0.08])), "ETH": _unit(rng.choice([150.0, -1000.0], p=[0.92, 0.08]))}
             for d in days}
    lr, lc = pl.ladders(units, days, cfg, None)
    assert len(lc) == len(cfg["capital"]["ladder_usd"]) * len(cfg["capital"]["ladder_steps"])
    assert len(lr) == len(cfg["capital"]["ladder_steps"])
    big = lc[lc["capital"] == 1_000_000].set_index("step")
    assert np.allclose(big["risk_max"], big.index, rtol=0.01)            # risk budget met at large capital
    assert (lc[lc["capital"] == 100]["BTC_below_min_lot_share"] == 1.0).all()
    assert lr["p_dd_gt_50"].is_monotonic_increasing                      # more risk -> more drawdown risk
    ch = pl.choose_step(lr, cfg)
    ok = lr[lr["p_dd_gt_50"] <= 0.05]
    assert ch["chosen_step"] == (ok.loc[ok["mean_log_growth_w"].idxmax(), "step"] if len(ok) else None)
