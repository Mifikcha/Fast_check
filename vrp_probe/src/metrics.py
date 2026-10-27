"""Weekly return metrics on capital. Newey-West t, Holm and the block bootstrap come from F2 `stats.py` (read only)."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pandas as pd

from .common import REPO

_spec = importlib.util.spec_from_file_location("f2_stats", REPO / ".worktrees" / "stageF2" / "target_choice_probe" / "src" / "stats.py")
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)


def apr(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    return float(np.prod(1 + r) ** (52 / len(r)) - 1) if len(r) else np.nan


def max_dd(r: np.ndarray) -> float:
    """Max drawdown of compounded equity, as a fraction of the running peak."""
    eq = np.cumprod(1 + np.asarray(r, dtype=float))
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return float(np.max(1 - eq / peak)) if len(eq) else np.nan


def summary(r: pd.Series, cfg: dict[str, Any], skipped: int = 0) -> dict[str, float]:
    r = pd.Series(r, dtype=float).dropna()
    x = r.to_numpy()
    mc = cfg["metrics"]
    if len(x) == 0:
        return {"n": 0, "skipped": skipped}
    _, t = stats.nw_tstat(x[None, :], mc["nw_lag"])
    sd = x.std(ddof=1)
    down = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
    q = np.quantile(x, mc["cvar_q"])
    top = np.sort(x)[::-1]
    worst4 = pd.Series(np.log1p(x)).rolling(4).sum().min()
    return {"n": len(x), "skipped": skipped, "mean_w": x.mean(), "median_w": float(np.median(x)), "nw_t": float(t[0]),
            "apr": apr(x), "mean_log_growth_w": float(np.mean(np.log1p(np.maximum(x, -0.999999)))),
            "sharpe": x.mean() / sd * np.sqrt(52) if sd > 0 else np.nan,
            "sortino": x.mean() / down * np.sqrt(52) if down > 0 else np.nan,
            "max_dd": max_dd(x), "worst_week": x.min(), "worst_4w": float(np.expm1(worst4)) if np.isfinite(worst4) else np.nan,
            "cvar5": x[x <= q].mean(), "skew": float(pd.Series(x).skew()), "share_positive": float((x > 0).mean()),
            "apr_ex_top3": apr(np.sort(x)[:-3]) if len(x) > 3 else np.nan, "sum_ex_top3": float(top[3:].sum())}


def boot_ci(x: np.ndarray, cfg: dict[str, Any], fn=np.mean, level: float = 0.90) -> tuple[float, float]:
    mc = cfg["metrics"]
    rng = np.random.default_rng(mc["seed"])
    idx = stats.block_boot_days(len(x), mc["boot_block_weeks"], min(mc["boot_reps"], 2000), rng)
    v = np.array([fn(x[i]) for i in idx])
    return float(np.quantile(v, (1 - level) / 2)), float(np.quantile(v, 1 - (1 - level) / 2))


def prob_dd(x: np.ndarray, cfg: dict[str, Any], levels=(0.3, 0.5)) -> dict[str, float]:
    """P(max drawdown > level within dd_horizon_weeks), block bootstrap of weeks (block 4, fixed seed)."""
    mc = cfg["metrics"]
    rng = np.random.default_rng(mc["seed"])
    h = mc["dd_horizon_weeks"]
    # the horizon can exceed the sample (holdout): concatenate independent resamples, cut at h weeks
    reps = np.concatenate([stats.block_boot_days(len(x), mc["boot_block_weeks"], mc["boot_reps"], rng)
                           for _ in range(int(np.ceil(h / len(x))))], 1)[:, :h]
    eq = np.cumprod(1 + x[reps], axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((len(eq), 1)), eq], 1), axis=1)[:, 1:]
    dd = np.max(1 - eq / peak, axis=1)
    return {f"p_dd_gt_{int(l * 100)}": float((dd > l).mean()) for l in levels}
