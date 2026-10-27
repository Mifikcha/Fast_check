"""Black-76 on the forward F with r = 0 (USDT-settled, 7-day options): price, delta, vega, implied vol."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1(F, K, T, s):
    return (np.log(F / K) + 0.5 * s * s * T) / (s * np.sqrt(T))


def price(F, K, T, sigma, call):
    F, K, T, sigma, call = map(np.asarray, (F, K, T, sigma, call))
    d1 = _d1(F, K, T, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    c = F * norm.cdf(d1) - K * norm.cdf(d2)
    p = K * norm.cdf(-d2) - F * norm.cdf(-d1)
    return np.where(call, c, p)


def delta(F, K, T, sigma, call):
    d = norm.cdf(_d1(np.asarray(F), np.asarray(K), np.asarray(T), np.asarray(sigma)))
    return np.where(call, d, d - 1.0)


def vega(F, K, T, sigma):
    return F * norm.pdf(_d1(F, K, T, sigma)) * np.sqrt(T)


def implied_vol(p: float, F: float, K: float, T: float, call: bool) -> float:
    intrinsic = max(F - K, 0.0) if call else max(K - F, 0.0)
    if not p > intrinsic:
        return float("nan")
    return brentq(lambda s: float(price(F, K, T, s, call)) - p, 1e-4, 10.0, xtol=1e-10)
