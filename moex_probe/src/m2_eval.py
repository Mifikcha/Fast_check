"""Stage M2: per-cell metrics (IC, accuracy vs p*, per-trade and on-capital results), Holm, candidates, G1-G4, ladders.

One unit of a cell = equal notional per leg, held as the average of h non-overlapping phases (1/h unit entered every
minute), so the daily result is the sum of (sign x return - round trip) / h over the entries of the day.
Capital per unit = 2 x initial margin of all legs (today's spec). Returns on capital are additive (no compounding).
Newey-West t, Holm and the block bootstrap come from F2 `stats.py` (read only, as tsmom_probe/src/metrics.py).
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pandas as pd

from .ceiling import monthly_edges, regime_index
from .common import REPO, ROOT
from .iss import load
from .m2_signals import back, forward, leg_return, shift, same_seg

_spec = importlib.util.spec_from_file_location("f2_stats", REPO / ".worktrees" / "stageF2" / "target_choice_probe" / "src" / "stats.py")
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)


# --------------------------------------------------------------------------- inputs

def inputs(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    run = ROOT / cfg["data"]["m1_run"]
    return pd.read_csv(run / "cost_model.csv").set_index(["instrument", "broker"]), pd.read_csv(run / "instruments.csv").set_index("name")


def round_trip_bps(costs: pd.DataFrame, legs: list[tuple[str, float]], broker: str) -> float:
    return float(sum(costs.loc[(n, broker), "taker_taker"] for n, _ in legs))


def maker_entry_bps(costs: pd.DataFrame, legs: list[tuple[str, float]], broker: str) -> float:
    """Maker entry (broker only) + taker exit (fee + broker + half spread), per leg."""
    c = [costs.loc[(n, broker)] for n, _ in legs]
    return float(sum(2 * x["broker_bps_side"] + x["taker_fee_bps"] + x["half_spread_bps"] for x in c))


def capital_frac(inst: pd.DataFrame, legs: list[tuple[str, float]]) -> float:
    return 2.0 * float(sum(inst.loc[n, "margin_frac"] for n, _ in legs))


# --------------------------------------------------------------------------- statistics

def daily_ic(date: np.ndarray, s: np.ndarray, y: np.ndarray, min_n: int = 30) -> pd.Series:
    """Spearman of s and y within each date (rank, then Pearson); NaN for days with < min_n pairs."""
    df = pd.DataFrame({"d": date, "s": s, "y": y})
    g = df.groupby("d")
    df["rs"], df["ry"] = g["s"].rank(), g["y"].rank()
    df["rs"] -= df.groupby("d")["rs"].transform("mean")
    df["ry"] -= df.groupby("d")["ry"].transform("mean")
    a = df.assign(sy=df["rs"] * df["ry"], ss=df["rs"] ** 2, yy=df["ry"] ** 2).groupby("d")[["sy", "ss", "yy"]].sum()
    n = g.size()
    with np.errstate(all="ignore"):
        ic = a["sy"] / np.sqrt(a["ss"] * a["yy"])
    return ic.where(n >= min_n)


def nw_t(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(stats.nw_tstat(x[None, :], lag)[1][0]) if len(x) >= 30 else np.nan


def max_dd(r: np.ndarray) -> float:
    return stats.max_drawdown(r) if len(r) else np.nan


def prob_dd(r: np.ndarray, level: float, days: int, block: int, reps: int, seed: int) -> float:
    """P(additive drawdown > level within `days`), non-overlapping-block bootstrap of daily returns."""
    r = np.asarray(r, float)
    if len(r) < block:
        return np.nan
    rng = np.random.default_rng(seed)
    idx = np.concatenate([stats.block_boot_days(len(r), block, reps, rng) for _ in range(int(np.ceil(days / len(r))))], 1)[:, :days]
    eq = np.cumsum(r[idx], axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.zeros((reps, 1)), eq], 1), axis=1)[:, 1:]
    return float((np.max(peak - eq, axis=1) > level).mean())


def year_fraction(days: pd.DatetimeIndex) -> float:
    return max((days.max() - days.min()).days + 1, 1) / 365.25


def capital_metrics(r: pd.Series, prefix: str = "") -> dict[str, float]:
    """r: daily return on capital (all trading days of the period, 0 without trades)."""
    if r.empty:
        return {}
    yrs = year_fraction(r.index)
    dpy = len(r) / yrs
    sd = r.std(ddof=1)
    wk = r.groupby(r.index.to_period("W")).sum()
    top = r.sort_values().iloc[:-10] if len(r) > 10 else r.iloc[:0]
    return {f"{prefix}ann_pct": 100 * r.sum() / yrs, f"{prefix}sharpe": r.mean() / sd * np.sqrt(dpy) if sd > 0 else np.nan,
            f"{prefix}vol_pct": 100 * sd * np.sqrt(dpy), f"{prefix}max_dd_pct": 100 * max_dd(r.to_numpy()),
            f"{prefix}worst_week_pct": 100 * wk.min(), f"{prefix}share_pos_weeks": float((wk > 0).mean()),
            f"{prefix}ann_ex_top10_pct": 100 * top.sum() / yrs}


# --------------------------------------------------------------------------- one cell

def trades(p: dict[str, Any], cell: dict[str, Any], days: tuple[str, str], direction: float = 1.0, delay: int = 0) -> pd.DataFrame:
    """Rows with a finite signal and forward return inside the period: date, signal s, trade sign, y (sum of legs)."""
    y = leg_return(p, cell["legs"], cell["h"], delay)
    s = direction * cell["signal"]
    d = p["date"]
    m = np.isfinite(s) & np.isfinite(y) & (d >= pd.Timestamp(days[0])) & (d <= pd.Timestamp(days[1]))
    return pd.DataFrame({"row": np.nonzero(m)[0], "date": d[m], "s": s[m], "sign": np.sign(s[m]), "y": y[m]})


def trading_days(p: dict[str, Any], legs: list[tuple[str, float]], days: tuple[str, str]) -> pd.DatetimeIndex:
    ok = np.ones(len(p["seg"]), bool)
    for n, _ in legs:
        ok &= np.isfinite(p["close"][n]) & (p["seg"] >= 0)
    d = pd.DatetimeIndex(np.unique(p["date"][ok]))
    return d[(d >= pd.Timestamp(days[0])) & (d <= pd.Timestamp(days[1]))]


def daily_net(t: pd.DataFrame, h: int, cost_bps: float, cap: float, days: pd.DatetimeIndex) -> pd.Series:
    x = t[t["sign"] != 0]
    v = (x["sign"] * x["y"] - cost_bps / 1e4) / h / cap
    return v.groupby(x["date"]).sum().reindex(days, fill_value=0.0)


def maker_fills(p: dict[str, Any], cell: dict[str, Any], t: pd.DataFrame, costs: pd.DataFrame, broker: str,
                window: int) -> tuple[float, float]:
    """(fill rate, net per filled trade, bps) for a maker entry on the first leg; single-leg cells only."""
    if len(cell["legs"]) != 1:
        return np.nan, np.nan
    n = cell["legs"][0][0]
    hs = costs.loc[(n, broker), "half_spread_bps"] / 1e4
    x = t[t["sign"] != 0]
    rows, sg = x["row"].to_numpy(), x["sign"].to_numpy()
    px = p["px"][n]
    limit = px[rows + 1] * (1 - sg * hs)
    lo, hi = np.full(len(rows), np.inf), np.full(len(rows), -np.inf)
    for k in range(1, window + 1):                       # minutes t+1 .. t+window of the same window
        ok = same_seg(p["seg"], k)[rows]
        lo = np.where(ok, np.minimum(lo, np.nan_to_num(p["low"][n][rows + k], nan=np.inf)), lo)
        hi = np.where(ok, np.maximum(hi, np.nan_to_num(p["high"][n][rows + k], nan=-np.inf)), hi)
    filled = np.where(sg > 0, lo < limit, hi > limit)
    exit_px = shift(px, 1 + cell["h"])[rows]
    net = sg * np.log(exit_px / limit) - maker_entry_bps(costs, cell["legs"], broker) / 1e4
    return float(filled.mean()), float(1e4 * np.nanmean(net[filled])) if filled.any() else np.nan


def regimes(p: dict[str, Any], n: str, cfg_m1: dict[str, Any]) -> np.ndarray:
    """Causal 60-min realized-volatility tercile (M1 ceiling): 0/1/2, NaN unknown."""
    r1 = back(p, n, 1)
    c = cfg_m1["ceiling"]
    rv = np.sqrt(pd.Series(r1 ** 2).rolling(c["rv_lookback_min"], min_periods=c["rv_min_periods"]).sum()).to_numpy()
    begin = pd.Series(p["begin"])
    return regime_index(begin, rv, monthly_edges(begin, rv, c["regime_quantiles"]))


def evaluate(p: dict[str, Any], cell: dict[str, Any], cfg: dict[str, Any], costs: pd.DataFrame, inst: pd.DataFrame,
             days: tuple[str, str], rusfar: float, reg: np.ndarray | None, direction: float = 1.0) -> tuple[dict[str, Any], pd.Series]:
    h, legs, base = cell["h"], cell["legs"], cfg["costs"]["base_broker"]
    units = slices(cell)
    lag = cfg_lag(cfg)
    t = trades(p, cell, days, direction)
    dd = trading_days(p, legs, days)
    cost = round_trip_bps(costs, legs, base)
    cap = capital_frac(inst, legs)
    row: dict[str, Any] = {"hyp": cell["hyp"], "target": cell["target"], "h": h, "direction": direction,
                           "legs": "+".join(f"{'-' if w < 0 else ''}{n}" for n, w in legs), "cost_rt_bps": cost,
                           "capital_per_notional": cap, "rusfar_pct": rusfar}
    if cell["hyp"] == "S5":
        sr = (t["sign"] * t["y"]).groupby(t["date"]).sum()          # one trade a day: daily signed return
        row |= {"ic_mean": float(sr.mean()) if len(sr) else np.nan, "ic_t": nw_t(sr.to_numpy(), lag),
                "ic_days": len(sr), "share_ic_pos": float((sr > 0).mean()) if len(sr) else np.nan, "ic_kind": "signed return"}
    else:
        ic = daily_ic(t["date"].to_numpy(), t["s"].to_numpy(), t["y"].to_numpy()).dropna()
        row |= {"ic_mean": float(ic.mean()) if len(ic) else np.nan, "ic_t": nw_t(ic.to_numpy(), lag), "ic_days": len(ic),
                "share_ic_pos": float((ic > 0).mean()) if len(ic) else np.nan, "ic_kind": "daily rank IC"}
    x = t[t["sign"] != 0]
    nz = x[x["y"] != 0]
    e_abs = float(nz["y"].abs().mean()) if len(nz) else np.nan
    row |= {"entries": len(x), "trades_per_phase": len(x) / units, "accuracy": float((nz["sign"] * nz["y"] > 0).mean()) if len(nz) else np.nan,
            "p_star": 0.5 + cost / 1e4 / (2 * e_abs) if e_abs else np.nan,
            "gross_bps": 1e4 * float((x["sign"] * x["y"]).mean()) if len(x) else np.nan}
    row["net_bps"] = row["gross_bps"] - cost
    r = daily_net(t, units, cost, cap, dd)
    row |= capital_metrics(r)
    row["ann_cost_x2_pct"] = 100 * daily_net(t, units, 2 * cost, cap, dd).sum() / year_fraction(dd) if len(dd) else np.nan
    for b in cfg["costs"]["sensitivity"]:
        row[f"net_bps_{b}"] = row["gross_bps"] - round_trip_bps(costs, legs, b)
    td = trades(p, cell, days, direction, delay=cfg["trading"]["delay_variant_min"])
    row["ann_delay1_pct"] = 100 * daily_net(td, units, cost, cap, dd).sum() / year_fraction(dd) if len(dd) else np.nan
    row["fill_rate_maker"], row["net_bps_maker_entry"] = maker_fills(p, cell, t, costs, base, cfg["trading"]["maker_entry_reference"]["window_min"])
    yrs = r.groupby(r.index.year)
    for y, part in yrs:
        row[f"ann_{y}_pct"] = 100 * part.sum() / year_fraction(part.index)
    if reg is not None and len(x):
        rg = reg[x["row"].to_numpy()]
        for k, lab in enumerate(("low", "mid", "high")):
            sel = x[rg == k]
            row[f"net_bps_vol_{lab}"] = 1e4 * float((sel["sign"] * sel["y"]).mean()) - cost if len(sel) else np.nan
    return row, r


def slices(cell: dict[str, Any]) -> int:
    """Phase averaging enters 1/h unit a minute; S5 trades once a day, so its one trade is a full unit."""
    return 1 if cell["hyp"] == "S5" else cell["h"]


def cfg_lag(cfg: dict[str, Any]) -> int:
    return int(cfg["stats"]["newey_west_lag_days"])


def continuous(p: dict[str, Any], legs: list[tuple[str, float]], signal: np.ndarray, thr: float, cost_bps: float,
               cap: float, days: tuple[str, str]) -> tuple[dict[str, Any], pd.Series]:
    """Netted position (secondary S1 variant): pos_t = sign(signal_t) while |signal_t| > thr, else flat; it earns the
    open-to-open return of minute t+1, flat at the end of every window; half a round trip per unit of position change."""
    r = leg_return(p, legs, 1)
    d = p["date"]
    inside = (d >= pd.Timestamp(days[0])) & (d <= pd.Timestamp(days[1])) & np.isfinite(r)
    pos = np.where(inside & (np.abs(np.nan_to_num(signal)) > thr), np.sign(np.nan_to_num(signal)), 0.0)
    prev = np.where(same_seg(p["seg"], -1), np.r_[0.0, pos[:-1]], 0.0)         # every window starts flat
    change = np.abs(pos - prev) + np.where(same_seg(p["seg"], 1) | (pos == 0), 0.0, np.abs(pos))   # forced exit at window end
    net = pos * np.nan_to_num(r) - change * cost_bps / 2 / 1e4
    dd = trading_days(p, legs, days)
    s = pd.Series(net / cap).groupby(d).sum().reindex(dd, fill_value=0.0)
    entries = int(((pos != 0) & (prev != pos)).sum())
    gross = float((pos * np.nan_to_num(r)).sum())
    return {"entries": entries, "gross_bps_per_entry": 1e4 * gross / entries if entries else np.nan,
            "net_bps_per_entry": 1e4 * float(net.sum()) / entries if entries else np.nan,
            "share_minutes_in_position": float((pos != 0)[inside].mean()), **capital_metrics(s)}, s


# --------------------------------------------------------------------------- decisions

def candidates(dev: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    k = cfg["stats"]["candidate"]
    dev = dev.copy()
    dev["p_two_sided"] = stats.p_two_sided(dev["ic_t"].to_numpy(float))
    dev["holm_p"] = stats.holm(np.nan_to_num(dev["p_two_sided"].to_numpy(float), nan=1.0))
    dev["candidate"] = ((dev["ic_t"] >= k["t_min"]) & (dev["holm_p"] < k["holm_p_max"])
                        & (dev["accuracy"] >= dev["p_star"] + k["accuracy_over_p_star_pp"] / 100)
                        & (dev["net_bps"] > k["net_per_trade_bps_min"]))
    return dev


def risk_scale(r: pd.Series, target_vol: float) -> float:
    """Unit exposure multiplier for a target annual volatility on capital, capped at 1 (2 x margin is the capital)."""
    vol = r.std(ddof=1) * np.sqrt(len(r) / year_fraction(r.index))
    return float(min(1.0, target_vol / vol)) if vol > 0 else 0.0


def choose_step(r_dev: pd.Series, cfg: dict[str, Any]) -> tuple[float | None, pd.DataFrame]:
    L, b = cfg["ladders"], cfg["ladders"]["bootstrap"]
    rows = []
    for tv in L["target_vol"]:
        k = risk_scale(r_dev, tv)
        x = k * r_dev
        rows.append({"target_vol": tv, "scale": k, **capital_metrics(x),
                     "p_dd50_3y": prob_dd(x.to_numpy(), 0.5, int(3 * len(x) / year_fraction(x.index)), b["block_days"], b["reps"], b["seed"])})
    t = pd.DataFrame(rows)
    ok = t[(t["worst_week_pct"] >= -100 * L["worst_week_max"]) & (t["p_dd50_3y"] <= L["dd50_3y_prob_max"])]
    return (float(ok["target_vol"].max()) if len(ok) else None), t


def capital_ladder(r_dev: pd.Series, entries_per_day: float, cell: dict[str, Any], inst: pd.DataFrame, cfg: dict[str, Any],
                   usd_rub: float, adv_contracts: float) -> pd.DataFrame:
    """Integer contracts of the first leg (other legs: equal notional, shortcut: fractional contracts, upgrade if a
    multi-leg cell becomes a candidate). Monthly broker fee is a fixed cost."""
    L = cfg["ladders"]
    n0 = cell["legs"][0][0]
    v = float(inst.loc[n0, "value_rub"])
    go = capital_frac(inst, cell["legs"]) * v                       # capital per unit = 2 x margin of all legs
    cap = capital_frac(inst, cell["legs"])
    pnl_rub = r_dev * cap * v                                       # RUB per unit per day
    dpy = len(r_dev) / year_fraction(r_dev.index)
    fee_day = cfg["costs"]["monthly_fee_rub"] * 12 / dpy
    rows = []
    for usd in L["capital_usd"]:
        c = usd * usd_rub
        for tv in L["target_vol"]:
            sd = pnl_rub.std(ddof=1) * np.sqrt(dpy)
            n = int(min(np.floor(tv * c / sd) if sd > 0 else 0, np.floor(c / go)))
            x = (n * pnl_rub - fee_day) / c
            contracts_day = n * entries_per_day / slices(cell) * 2
            rows.append({"capital_usd": usd, "capital_rub": c, "target_vol": tv, "units": n, "feasible": n > 0,
                         **capital_metrics(x), "contracts_per_day": contracts_day,
                         "adv_share": contracts_day / adv_contracts if adv_contracts else np.nan})
    return pd.DataFrame(rows)
