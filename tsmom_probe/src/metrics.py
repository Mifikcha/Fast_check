"""Weekly return metrics on capital (as vrp_probe/src/metrics.py). Newey-West t, Holm and the block bootstrap: F2 `stats.py` (read only)."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pandas as pd

from .common import REPO

_spec = importlib.util.spec_from_file_location("f2_stats", REPO / ".worktrees" / "stageF2" / "target_choice_probe" / "src" / "stats.py")
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)


def apr(r) -> float:
    r = np.asarray(r, dtype=float)
    return float(np.prod(1 + r) ** (52 / len(r)) - 1) if len(r) else np.nan


def max_dd(r) -> float:
    """Max drawdown of compounded equity, as a fraction of the running peak."""
    eq = np.cumprod(1 + np.asarray(r, dtype=float))
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return float(np.max(1 - eq / peak)) if len(eq) else np.nan


def nw_t(x, lag: int) -> float:
    x = np.asarray(x, dtype=float)
    return float(stats.nw_tstat(x[None, :], lag)[1][0]) if len(x) else np.nan


def summary(w: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, float]:
    """w: weekly totals (columns r, price, funding, fee, spread, impact, turnover)."""
    x = w["r"].to_numpy(float)
    if len(x) == 0:
        return {"n": 0}
    sd = x.std(ddof=1)
    down = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
    srt = np.sort(x)
    years = len(x) / 52
    out = {"n": len(x), "mean_w": x.mean(), "median_w": float(np.median(x)), "nw_t": nw_t(x, cfg["metrics"]["nw_lag"]),
           "apr": apr(x), "mean_log_growth_w": float(np.mean(np.log1p(np.maximum(x, -0.999999)))),
           "sharpe": x.mean() / sd * np.sqrt(52) if sd > 0 else np.nan,
           "sortino": x.mean() / down * np.sqrt(52) if down > 0 else np.nan,
           "vol": sd * np.sqrt(52), "max_dd": max_dd(x), "worst_week": x.min(),
           "worst_4w": float(np.expm1(pd.Series(np.log1p(x)).rolling(4).sum().min())) if len(x) >= 4 else np.nan,
           "share_positive_weeks": float((x > 0).mean())}
    for n in cfg["metrics"]["drop_best"]:
        out[f"apr_ex_top{n}"] = apr(srt[:-n]) if len(x) > n else np.nan
    for c in ("price", "funding", "fee", "spread", "impact"):
        out[f"{c}_pa"] = float(w[c].sum() / years)
    out["turnover_pa"] = float(w["turnover"].sum() / years)
    out["gross_mean"] = float(w["gross"].mean())
    return out


def boot_ci(x, cfg: dict[str, Any], fn=np.mean, level: float = 0.90) -> tuple[float, float]:
    mc = cfg["metrics"]
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(mc["seed"])
    idx = stats.block_boot_days(len(x), mc["boot_block_weeks"], mc["boot_reps"], rng)
    v = fn(x[idx], axis=1) if fn is np.mean else np.array([fn(x[i]) for i in idx])
    return float(np.quantile(v, (1 - level) / 2)), float(np.quantile(v, 1 - (1 - level) / 2))


def prob_dd(x, cfg: dict[str, Any], levels=(0.3, 0.5)) -> dict[str, float]:
    """P(max drawdown > level within dd_horizon_weeks), block bootstrap of weeks (fixed seed)."""
    mc = cfg["metrics"]
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(mc["seed"])
    h = mc["dd_horizon_weeks"]
    # the horizon can exceed the sample: concatenate independent resamples, cut at h weeks
    reps = np.concatenate([stats.block_boot_days(len(x), mc["boot_block_weeks"], mc["boot_reps"], rng)
                           for _ in range(int(np.ceil(h / len(x))))], 1)[:, :h]
    eq = np.cumprod(1 + x[reps], axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((len(eq), 1)), eq], 1), axis=1)[:, 1:]
    dd = np.max(1 - eq / peak, axis=1)
    return {f"p_dd_gt_{int(l * 100)}": float((dd > l).mean()) for l in levels}


def alpha_beta(y, x, lag: int) -> dict[str, float]:
    """OLS y = a + b x on weekly returns; alpha annualised x52, NW t of y - b x."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    b = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    a = y - b * x
    return {"beta": b, "corr": float(np.corrcoef(y, x)[0, 1]), "alpha_pa": float(a.mean() * 52), "alpha_nw_t": nw_t(a, lag)}


def holm(p) -> np.ndarray:
    return stats.holm(np.asarray(p, float))


def p_two_sided(t) -> np.ndarray:
    return stats.p_two_sided(np.asarray(t, float))
