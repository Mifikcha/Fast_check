"""Signal, EWMA volatility/covariance and target weights at each Monday 00:00 UTC (only data before the Monday)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

D = pd.Timedelta(days=1)


def tsmom_signal(close_d: pd.DataFrame, t: pd.Timestamp, syms: list[str], windows: list[int]) -> pd.Series:
    """s_i = mean_L sign(ln P_t / P_{t-L}); P_t = close of the daily candle that ends at t. NaN if any window is missing."""
    p = close_d[syms]
    now = p.loc[t - D] if t - D in p.index else pd.Series(np.nan, index=syms)
    sig = [np.sign(np.log(now / (p.loc[t - D - L * D] if t - D - L * D in p.index else np.nan))) for L in windows]
    return pd.concat(sig, axis=1).mean(axis=1, skipna=False)


def ewma_cov(logret_d: pd.DataFrame, t: pd.Timestamp, syms: list[str], com: float, lookback: int) -> pd.DataFrame:
    """Annualised EWMA covariance of daily log returns, no demeaning, pairwise over common days, days < t only."""
    x = logret_d.loc[t - lookback * D: t - D, syms]
    lam = com / (com + 1.0)
    w = lam ** np.arange(len(x))[::-1]                          # weight 1 on the last day before t
    m = x.notna().to_numpy(float)
    v = np.nan_to_num(x.to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = ((v * w[:, None]).T @ v) / ((m * w[:, None]).T @ m)
    return pd.DataFrame(cov * 365, index=syms, columns=syms)


def target_weights(s: pd.Series, cov: pd.DataFrame, cfg_s: dict[str, Any], target_vol: float,
                   equal: bool = False) -> tuple[pd.Series, dict[str, float]]:
    """w = k u, u_i = s_i (1/sigma_i) / sum_j (1/sigma_j); k sets the predicted portfolio vol to target_vol.

    Caps: |w_i| <= max_abs_weight (clip), then sum |w| <= max_gross (proportional shrink).
    `equal`: B2 benchmark, u_i = s_i / N instead of inverse-volatility.
    """
    sig = pd.Series(np.sqrt(np.diag(cov.to_numpy())), index=cov.index)
    ok = s.notna() & sig.gt(0) & np.isfinite(sig)
    s, sig = s[ok], sig[ok]
    info = {"n_valid": int(ok.sum()), "pred_vol_u": np.nan, "k": np.nan, "capped": 0.0}
    if s.empty or (s == 0).all():
        return pd.Series(0.0, index=s.index), info
    u = s / len(s) if equal else s * (1 / sig) / (1 / sig).sum()
    c = cov.loc[u.index, u.index].to_numpy()
    pv = float(np.sqrt(max(u.to_numpy() @ np.nan_to_num(c) @ u.to_numpy(), 0.0)))
    if pv <= 0:
        return u * 0.0, info
    k = target_vol / pv
    w = (k * u).clip(-cfg_s["max_abs_weight"], cfg_s["max_abs_weight"])
    gross = w.abs().sum()
    if gross > cfg_s["max_gross"]:
        w *= cfg_s["max_gross"] / gross
    info.update(pred_vol_u=pv, k=k, capped=float((w - k * u).abs().sum() > 1e-12))
    return w, info


def no_trade(w_target: float, w_cur: float, frac: float, floor: float) -> bool:
    """True = keep the current weight (the change is inside the no-trade zone)."""
    return abs(w_target - w_cur) <= frac * max(abs(w_target), floor)
