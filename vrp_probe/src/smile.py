"""Smile sigma(k) = a + b k + c k^2, k = ln(K/F): amount-weighted Huber fit on one expiry's trades; strikes by delta."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from . import black76


@dataclass
class Smile:
    F: float
    T: float
    coef: tuple[float, float, float] | None      # None -> fallback quotes only
    rmse_pts: float
    n: int
    quotes: dict[float, tuple[float, float]]     # fallback: strike -> (put price USD, iv) from the last trade's mark
    k_range: tuple[float, float] = (-np.inf, np.inf)   # ln(K/F) covered by the fitted trades

    def sigma(self, K) -> np.ndarray:
        """Quadratic inside the traded range, flat outside: a parabola extrapolated to untraded far strikes
        gives absurd IV (e.g. 330% at ln(K/F) = -0.46) and with it absurd deltas and prices."""
        k = np.clip(np.log(np.asarray(K, dtype=float) / self.F), *self.k_range)
        a, b, c = self.coef
        return np.maximum(a + b * k + c * k * k, 0.01)

    def iv(self, K: float) -> float:
        if self.coef is not None:
            return float(self.sigma(K))
        return self.quotes[K][1] if K in self.quotes else float("nan")

    def strikes(self, listed: np.ndarray) -> np.ndarray:
        """Strikes we can price: listed ones inside the traded ln(K/F) range with a smile, else those with a fallback quote."""
        if self.coef is None:
            return np.asarray(sorted(self.quotes), dtype=float)
        K = np.asarray(listed, dtype=float)
        k = np.log(K / self.F) if len(K) else K
        return K[(k >= self.k_range[0] - 1e-12) & (k <= self.k_range[1] + 1e-12)]

    def delta(self, K, call: bool) -> np.ndarray:
        K = np.asarray(K, dtype=float)
        iv = self.sigma(K) if self.coef is not None else np.array([self.quotes[k][1] for k in np.atleast_1d(K)]).reshape(K.shape)
        return black76.delta(self.F, K, self.T, iv, call)

    def fair(self, K: float, call: bool) -> float:
        return float(black76.price(self.F, K, self.T, self.iv(K), call))


def fit(tr: pd.DataFrame, t: pd.Timestamp, expiry: pd.Timestamp, cfg: dict[str, Any]) -> Smile | None:
    """tr: trades of this expiry already restricted to the causal window. Columns: strike, cp, iv, amount,
    index_price, mark_price, ts, block. Returns None when neither the smile nor any fallback quote exists."""
    s = cfg["smile"]
    if tr.empty:
        return None
    T = (expiry - t).total_seconds() / (365 * 86400)
    F = float(tr["index_price"].median())
    lo, hi = s["iv_bounds_pct"]
    ok = tr[(tr["iv"] > lo) & (tr["iv"] < hi)]
    if s["exclude_block_trades"]:
        ok = ok[~ok["block"]]
    strikes = ok["strike"].unique()
    if len(ok) >= s["min_trades"] and len(strikes) >= s["min_strikes"] and (strikes < F).sum() >= s["min_strikes_below_F"]:
        k = np.log(ok["strike"].to_numpy() / F)
        X = np.column_stack([k, k * k])
        y = ok["iv"].to_numpy() / 100
        w = ok["amount"].to_numpy()
        try:
            m = HuberRegressor(epsilon=s["huber_epsilon"], alpha=0.0, max_iter=500).fit(X, y, sample_weight=w)
            coef = (float(m.intercept_), float(m.coef_[0]), float(m.coef_[1]))
            res = y - m.predict(X)
            return Smile(F, T, coef, float(np.sqrt(np.average(res * res, weights=w)) * 100), len(ok), {}, (float(k.min()), float(k.max())))
        except ValueError:
            pass
    # fallback: mark of the last trade of each put instrument (calls via parity are not needed for puts)
    last = tr.sort_values("ts").groupby(["strike", "cp"]).tail(1)
    quotes = {}
    for r in last.itertuples():
        p_put = r.mark_price * r.index_price - (F - r.strike if r.cp == "C" else 0.0)   # put = call - (F - K), r = 0
        iv = black76.implied_vol(p_put, F, r.strike, T, False) if T > 0 else float("nan")
        if np.isfinite(iv):
            quotes[float(r.strike)] = (p_put, iv)
    return Smile(F, T, None, float("nan"), len(tr), quotes) if quotes else None


def pick(smile: Smile, listed: np.ndarray, target: float, call: bool = False, below: float | None = None) -> float | None:
    """Strike whose delta is closest to target; `below` keeps only strikes strictly below it."""
    K = smile.strikes(listed)
    if below is not None:
        K = K[K < below]
    if len(K) == 0:
        return None
    return float(K[np.argmin(np.abs(smile.delta(K, call) - target))])


def atm(smile: Smile, listed: np.ndarray) -> float | None:
    K = smile.strikes(listed)
    return float(K[np.argmin(np.abs(K - smile.F))]) if len(K) else None
