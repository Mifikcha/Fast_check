"""H-M1: how large are moves against MOEX costs. Stage 4 code (screening_analysis.py) on the MOEX minute grid.

E|m| = mean |log move| over h minutes, non-overlapping entries per phase, median over phases (move_points /
phase_table / summarize_moves); p* = 0.5 + Cost / (2 E|m|) (move_ceiling.required_accuracy, spread inside Cost).
Volatility regime = tercile of the causal 60-min realized volatility; edges for month m use earlier months only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .common import stage_module
from .sessions import minute_grid, segment_returns


def causal_rv(grid: pd.DataFrame, cfg: dict[str, Any]) -> np.ndarray:
    c = cfg["ceiling"]
    r2 = pd.Series(segment_returns(grid) ** 2)
    return np.sqrt(r2.rolling(c["rv_lookback_min"], min_periods=c["rv_min_periods"]).sum()).to_numpy()


def monthly_edges(begin: pd.Series, rv: np.ndarray, quantiles: list[float]) -> pd.DataFrame:
    """Tercile edges per month from all strictly earlier months (NaN for the first month)."""
    month = begin.dt.to_period("M")
    rows, past = [], []
    for m, idx in pd.Series(np.arange(len(rv))).groupby(month.to_numpy()):
        hist = np.concatenate(past) if past else np.array([])
        e = np.quantile(hist, quantiles) if len(hist) >= 1000 else [np.nan, np.nan]
        rows.append({"month": m, "lo": e[0], "hi": e[1], "n_history": len(hist)})
        v = rv[idx.to_numpy()]
        past.append(v[np.isfinite(v)][::15])    # every 15th minute is enough for a quantile
    return pd.DataFrame(rows)


def regime_index(begin: pd.Series, rv: np.ndarray, edges: pd.DataFrame) -> np.ndarray:
    """0/1/2 = low/mid/high by the month's causal edges, NaN when unknown."""
    e = edges.set_index("month").reindex(begin.dt.to_period("M").to_numpy())
    lo, hi = e["lo"].to_numpy(), e["hi"].to_numpy()
    out = np.where(rv < lo, 0.0, np.where(rv < hi, 1.0, 2.0))
    return np.where(np.isfinite(rv) & np.isfinite(lo), out, np.nan)


def moves(name: str, candles: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(summary per horizon/scope/regime, monthly edges, the minute grid)."""
    sa = stage_module("microstructure_alpha_probe", "screening_analysis")
    mc = stage_module("microstructure_alpha_probe", "move_ceiling")
    c = cfg["ceiling"]
    grid = minute_grid(candles, cfg["sessions_msk"])
    rv = causal_rv(grid, cfg)
    edges = monthly_edges(grid["begin"], rv, c["regime_quantiles"])
    reg = regime_index(grid["begin"], rv, edges)
    to_ms = lambda d: pd.Timestamp(d).value // 1_000_000
    start, end = to_ms(cfg["periods"]["research"][0]), to_ms(pd.Timestamp(cfg["periods"]["research"][1]) + pd.Timedelta(days=1))
    split = to_ms(cfg["periods"]["halves_split"])
    phases = []
    for h in c["horizons_min"]:
        pts = sa.move_points(grid, h, mc.phase_offsets(h, c["max_phases"]), start_ms=start, end_ms=end, split_ms=split,
                             rv=reg, rv_edges=np.array([0.5, 1.5]))
        phases.append(sa.phase_table(pts, [0.5, 0.9]).assign(symbol=name, horizon_min=h))
    summary = sa.summarize_moves(pd.concat(phases, ignore_index=True), c["min_points_per_phase"])
    return summary, edges.assign(instrument=name), grid


def p_star_table(summary: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    mc = stage_module("microstructure_alpha_probe", "move_ceiling")
    rows = []
    for cost in costs.itertuples(index=False):
        part = summary[summary["symbol"] == cost.instrument]
        for scen in ("taker_taker", "maker_taker", "maker_maker"):
            c = getattr(cost, scen)
            p = mc.required_accuracy(part["abs_move_mean_median"], np.zeros(len(part)), c)
            rows.append(part.assign(broker=cost.broker, scenario=scen, cost_bps=c, p_star=p))
    out = pd.concat(rows, ignore_index=True).rename(columns={"symbol": "instrument", "abs_move_mean_median": "e_abs_move_bps"})
    out["unreachable"] = out["p_star"] > 1
    return out


def criterion(table: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Cells that pass p* <= 0.55 (maker-taker, broker 0.5 RUB, h <= 60, regime all) in H1 and in H2."""
    k = cfg["ceiling"]["criterion"]
    t = table[(table["scenario"] == k["scenario"]) & (table["broker"] == k["broker"]) & (table["regime"] == k["regime"])
              & (table["horizon_min"] <= k["max_horizon_min"]) & ~table["insufficient"]]
    w = t.pivot_table(index=["instrument", "horizon_min"], columns="scope", values="p_star").reset_index()
    w["pass"] = (w.get("H1") <= k["p_star_max"]) & (w.get("H2") <= k["p_star_max"])
    return w
