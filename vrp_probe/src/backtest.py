"""Weekly cycles: entry Friday 08:00 UTC, expiry next Friday 08:00, held to delivery.

Per asset and Friday an `entry` holds what is known at t (smile, strikes, deltas, fair prices) plus the outcome
(delivery price, hedge inputs). Everything after that is per *unit of underlying*; P sizes units by the risk budget.
Causality: entry uses only Deribit trades with t - 60 min < ts <= t and strikes seen at or before t.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import black76, costs
from . import smile as sm
from .bybit_hist import funding as f1_funding
from .common import CLEAN

DAY = pd.Timedelta(days=1)


class Market:
    def __init__(self, asset: str, cfg: dict[str, Any]) -> None:
        self.asset, self.cfg = asset, cfg
        a = cfg["assets"][asset]
        tr = pd.read_parquet(CLEAN / "deribit" / f"trades_{asset}.parquet")
        self.by_exp = {e: g.reset_index(drop=True) for e, g in tr.groupby("expiry")}
        self.first_seen = {e: g.groupby("strike")["ts"].min() for e, g in self.by_exp.items()}
        d = pd.read_parquet(CLEAN / "deribit" / f"delivery_{asset}.parquet")
        self.delivery = d.set_index("ts")["delivery_price"]
        p = pd.read_parquet(CLEAN / "kline" / "last" / f"{a['perp']}.parquet", columns=["ts", "open"])
        self.perp_open = p.set_index("ts")["open"]
        f = f1_funding(cfg)
        self.funding = f[f["symbol"] == a["perp"]].set_index("ts")["rate"].sort_index()
        self.tick = cfg["costs"]["tick_size"][asset]
        self.lot = a["lot"]

    def window(self, expiry: pd.Timestamp, t: pd.Timestamp, minutes: int) -> pd.DataFrame:
        g = self.by_exp.get(expiry)
        if g is None:
            return pd.DataFrame()
        return g[(g["ts"] > t - pd.Timedelta(minutes=minutes)) & (g["ts"] <= t)]

    def listed(self, expiry: pd.Timestamp, t: pd.Timestamp) -> np.ndarray:
        fs = self.first_seen.get(expiry)
        return np.array([]) if fs is None else fs[fs <= t].index.to_numpy(dtype=float)

    def smile_at(self, expiry: pd.Timestamp, t: pd.Timestamp, fallback: bool = False) -> sm.Smile | None:
        s = self.cfg["smile"]
        out = sm.fit(self.window(expiry, t, s["entry_window_min"]), t, expiry, self.cfg)
        if out is None and fallback:
            out = sm.fit(self.window(expiry, t, s["hedge_fallback_window_min"]), t, expiry, self.cfg)
        return out


def entry(m: Market, friday: pd.Timestamp) -> dict[str, Any]:
    """Everything known at Friday 08:00 for one asset, plus the delivery price. `status` != 'ok' -> skipped."""
    st = m.cfg["strategy"]
    t = friday.normalize() + pd.Timedelta(hours=st["entry_hour_utc"])
    E = t + pd.Timedelta(days=st["tenor_days"])
    e: dict[str, Any] = {"asset": m.asset, "friday": friday.normalize(), "t": t, "expiry": E, "status": "ok"}
    s = m.smile_at(E, t)
    if s is None:
        return {**e, "status": "no_data"}
    listed = m.listed(E, t)
    Ks = sm.pick(s, listed, st["short_put_delta"])
    Kl = sm.pick(s, listed, st["long_put_delta"], below=Ks) if Ks is not None else None
    Ka = sm.atm(s, listed)
    e.update(F=s.F, T=s.T, smile_mode="smile" if s.coef is not None else "fallback", smile_rmse=s.rmse_pts, smile_n=s.n,
             atm_iv=(float(s.sigma(s.F)) if s.coef is not None else (s.quotes[Ka][1] if Ka is not None else np.nan)),
             smile=s, K_s=Ks, K_l=Kl, K_atm=Ka)
    if Ks is None or Kl is None:
        e["status"] = "no_strike"
    S_T = m.delivery.get(E)
    if S_T is None or not np.isfinite(S_T):
        e["status"] = "no_delivery"
    e["S_T"] = S_T
    return e


def _leg(e: dict[str, Any], K: float, call: bool, side: int, sc: dict[str, Any], m: Market) -> dict[str, float]:
    """One leg, per unit. side -1 sold, +1 bought."""
    c, s = m.cfg["costs"], e["smile"]
    fair = s.fair(K, call)
    d = float(s.delta(K, call))
    hs = 0.0 if sc["maker"] else costs.half_spread(abs(d), m.cfg, sc["hs_mult"], sc["measured"].get(m.asset) if sc["measured"] else None)
    fill = costs.fill(fair, hs, m.tick, side)
    rate = c["maker_fee_rate"] if sc["maker"] else c["taker_fee_rate"]
    intrinsic = max(e["S_T"] - K, 0.0) if call else max(K - e["S_T"], 0.0)
    return {"K": K, "iv": s.iv(K), "delta": d, "fair": fair, "fill": fill, "hs": hs,
            "fee": costs.option_fee(fill, e["F"], rate, c["fee_cap_of_price"]),
            "payoff": intrinsic, "delivery": costs.delivery_fee(intrinsic, e["S_T"], c["delivery_fee_rate"], c["delivery_cap_of_value"])}


def margin_short_cross(asset: str, F: float, K: float, call: bool, mark: float, avg: float, cfg: dict[str, Any]) -> float:
    g = cfg["capital"]["margin"]
    otm = max(0.0, K - F) if call else max(0.0, F - K)
    im1 = max(g["max_im_factor"][asset] * F - otm, g["min_im_factor"][asset] * F) + max(avg, mark)
    mm = max(g["mm_factor"][asset] * F, g["mm_factor"][asset] * mark) + mark + g["liq_fee_rate"] * F
    return max(im1, mm)


def margin_pm(e: dict[str, Any], legs: list[tuple[float, bool, int]], cfg: dict[str, Any]) -> float:
    """Portfolio margin IM per unit: 1.2 x worst loss over Bybit's price x vol scenarios (same T)."""
    g, s = cfg["capital"]["margin"], e["smile"]
    worst = 0.0
    for dp in g["pm_price_moves"]:
        for dv in g["pm_vol_moves"]:
            pnl = sum(side * (float(black76.price(e["F"] * (1 + dp), K, e["T"], s.iv(K) * (1 + dv), call)) - s.fair(K, call))
                      for K, call, side in legs)
            worst = min(worst, pnl)
    return g["pm_risk_factor"] * -worst


def spread_unit(e: dict[str, Any], sc: dict[str, Any], m: Market) -> dict[str, float]:
    """Put spread per unit: short K_s, long K_l (P and V3)."""
    s, l = _leg(e, e["K_s"], False, -1, sc, m), _leg(e, e["K_l"], False, +1, sc, m)
    credit = s["fill"] - l["fill"]
    fee, deliv = s["fee"] + l["fee"], s["delivery"] + l["delivery"]
    payoff = s["payoff"] - l["payoff"]
    c = m.cfg["costs"]
    max_deliv = 2 * c["delivery_fee_rate"] * e["K_s"]          # both legs ITM, settle <= K_s
    return {"K_s": e["K_s"], "K_l": e["K_l"], "delta_s": s["delta"], "delta_l": l["delta"], "iv_s": s["iv"], "iv_l": l["iv"],
            "fair_s": s["fair"], "fair_l": l["fair"], "fill_s": s["fill"], "fill_l": l["fill"], "credit": credit,
            "premium_fair": s["fair"] - l["fair"], "spread_cost": (s["fair"] - s["fill"]) + (l["fill"] - l["fair"]),
            "payoff": payoff, "fees": fee, "delivery": deliv, "pnl": credit - payoff - fee - deliv,
            "max_loss": e["K_s"] - e["K_l"] - credit + fee + max_deliv,
            "margin_cross": margin_short_cross(m.asset, e["F"], e["K_s"], False, s["fair"], s["fill"], m.cfg) + l["fill"],
            "margin_pm": margin_pm(e, [(e["K_s"], False, -1), (e["K_l"], False, +1)], m.cfg) + l["fill"]}


# --------------------------------------------------------------------------- naked + daily delta hedge (V1, V2)

def hedge_path(m: Market, e: dict[str, Any], legs: list[tuple[float, bool, int]], deltas0: list[float]) -> dict[str, float]:
    """Daily 08:00 perp hedge h_d = -sum(side * delta), no-trade band, closed at 08:00 on expiry. Per unit."""
    cfg = m.cfg
    c = cfg["costs"]["perp_cost_bp"] / 1e4
    band = cfg["strategy"]["hedge_rebalance_band"]
    times = [e["t"] + k * DAY for k in range(cfg["strategy"]["tenor_days"] + 1)]
    S = [m.perp_open.get(t, np.nan) for t in times]
    if not np.all(np.isfinite(S)):
        return {"hedge_ok": False}
    h_prev, h, price_pnl, cost, fund, n_trades = 0.0, [], 0.0, 0.0, 0.0, 0
    for k in range(len(times) - 1):
        if k == 0:
            d = deltas0
        else:
            s = m.smile_at(e["expiry"], times[k], fallback=True)
            d = None
            if s is not None and all(s.coef is not None or K in s.quotes for K, _, _ in legs):
                d = [float(s.delta(K, call)) for K, call, _ in legs]
        target = -sum(side * dd for (_, _, side), dd in zip(legs, d)) if d is not None else h_prev
        hk = target if abs(target - h_prev) > band else h_prev
        if hk != h_prev:
            cost += c * abs(hk - h_prev) * S[k]
            n_trades += 1
        price_pnl += hk * (S[k + 1] - S[k])
        f = m.funding[(m.funding.index > times[k]) & (m.funding.index <= times[k + 1])]
        for ft, rate in f.items():                              # long pays when rate > 0
            fund -= hk * m.perp_open.get(ft, S[k]) * rate
        h.append(hk)
        h_prev = hk
    cost += c * abs(h_prev) * S[-1]                             # close at 08:00 on expiry
    return {"hedge_ok": True, "hedge_price": price_pnl, "hedge_cost": cost, "hedge_funding": fund, "h0": h[0], "hedge_trades": n_trades}


def naked_unit(e: dict[str, Any], legs: list[tuple[float, bool, int]], sc: dict[str, Any], m: Market) -> dict[str, float] | None:
    cfg, k = m.cfg, m.cfg["capital"]
    L = [_leg(e, K, call, side, sc, m) for K, call, side in legs]
    hp = hedge_path(m, e, legs, [x["delta"] for x in L])
    if not hp["hedge_ok"]:
        return None
    opt = sum(x["fill"] - x["payoff"] - x["fee"] - x["delivery"] for x in L)      # all legs are sold
    hedge = hp["hedge_price"] - hp["hedge_cost"] + hp["hedge_funding"]
    s = e["smile"]
    stress = 0.0
    for mv in (-k["naked_stress_move"], k["naked_stress_move"]):
        F1 = e["F"] * (1 + mv)
        loss = sum(float(black76.price(F1, K, e["T"], s.iv(K) * k["naked_stress_iv_mult"], call)) - s.fair(K, call) for K, call, _ in legs)
        stress = max(stress, loss - hp["h0"] * (F1 - e["F"]))
    im = sum(margin_short_cross(m.asset, e["F"], K, call, x["fair"], x["fill"], cfg) for (K, call, _), x in zip(legs, L))
    capital = (max(im, stress) + abs(hp["h0"]) * e["F"] * k["hedge_margin_frac"]) * (1 + k["naked_reserve"])
    return {"K": legs[0][0], "delta": L[0]["delta"], "iv": L[0]["iv"], "premium_fair": sum(x["fair"] for x in L),
            "spread_cost": sum(x["fair"] - x["fill"] for x in L), "payoff": sum(x["payoff"] for x in L),
            "fees": sum(x["fee"] for x in L), "delivery": sum(x["delivery"] for x in L),
            "option_pnl": opt, **{x: hp[x] for x in ("hedge_price", "hedge_cost", "hedge_funding", "hedge_trades", "h0")},
            "pnl": opt + hedge, "capital": capital, "ret": (opt + hedge) / capital}


# --------------------------------------------------------------------------- portfolio P and sizing

def size(units: dict[str, dict[str, float]], capital: float, step: float, cfg: dict[str, Any], depth: dict | None = None) -> dict[str, Any]:
    """Risk budget b = step/2 per asset, lots rounded down; margin (cross, else PM) must fit capital / 1.2."""
    head = 1 + cfg["capital"]["margin_headroom"]
    q = {}
    for a, u in units.items():
        lot = cfg["assets"][a]["lot"]
        q[a] = np.floor(step / 2 * capital / (lot * u["max_loss"]) + 1e-9) * lot if u["max_loss"] > 0 else 0.0
    m_cross = sum(q[a] * u["margin_cross"] for a, u in units.items())
    m_pm = sum(q[a] * u["margin_pm"] for a, u in units.items())
    cross_bad, infeasible = m_cross * head > capital, m_pm * head > capital
    if infeasible:                                           # shrink to fit portfolio margin, rounded down to lots
        f = capital / head / m_pm
        q = {a: np.floor(q[a] * f / cfg["assets"][a]["lot"] + 1e-9) * cfg["assets"][a]["lot"] for a in q}
    pnl = sum(q[a] * u["pnl"] for a, u in units.items())
    extra = 0.0
    if depth:                                                # walk the book beyond 1x half-spread (capital ladder)
        for a, u in units.items():
            for leg, hs_usd in (("s", u["fair_s"] - u["fill_s"]), ("l", u["fill_l"] - u["fair_l"])):
                d1, d2, d3 = (depth.get((a, leg, k), np.inf) for k in (1, 2, 3))
                x = q[a]
                extra += hs_usd * (max(min(x, d2) - d1, 0) + 2 * max(min(x, d3) - d2, 0) + 2 * max(x - d3, 0))
        pnl -= extra
    return {"q": q, "pnl": pnl, "ret": pnl / capital, "risk": sum(q[a] * u["max_loss"] for a, u in units.items()) / capital,
            "margin_cross": sum(q[a] * u["margin_cross"] for a, u in units.items()) / capital,
            "margin_pm": sum(q[a] * u["margin_pm"] for a, u in units.items()) / capital,
            "margin_cross_infeasible": bool(cross_bad), "margin_infeasible": bool(infeasible), "book_extra_cost": extra}


def scenario(name: str, measured: dict | None = None) -> dict[str, Any]:
    return {"base": {"hs_mult": 1.0, "maker": False, "measured": None},
            "hs_x1.5": {"hs_mult": 1.5, "maker": False, "measured": None},
            "hs_x2": {"hs_mult": 2.0, "maker": False, "measured": None},
            "measured": {"hs_mult": 1.0, "maker": False, "measured": measured},
            "measured_x1.5": {"hs_mult": 1.5, "maker": False, "measured": measured},
            "maker": {"hs_mult": 0.0, "maker": True, "measured": None}}[name]


def fridays(cfg: dict[str, Any], segment: str) -> pd.DatetimeIndex:
    a, b = cfg["segments"][segment]
    return pd.date_range(a, b, freq="7D", tz="UTC")


def run_entries(markets: dict[str, Market], days: pd.DatetimeIndex) -> dict[tuple[str, pd.Timestamp], dict]:
    return {(a, d): entry(m, d) for a, m in markets.items() for d in days}


def cycles(markets: dict[str, Market], entries: dict, days: pd.DatetimeIndex, sc: dict[str, Any], cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Per-cycle tables for P (reference capital/step), V3-a, V2-a, V1-a under one cost scenario."""
    C, B = cfg["capital"]["reference"], cfg["capital"]["reference_step"]
    rows = {"P": [], "V1": [], "V2": [], "V3": []}
    for d in days:
        units = {}
        for a, m in markets.items():
            e = entries[(a, d)]
            base = {"friday": d, "asset": a, "status": e["status"], "F": e.get("F"), "S_T": e.get("S_T"),
                    "atm_iv": e.get("atm_iv"), "smile_mode": e.get("smile_mode")}
            if e["status"] != "ok":
                for v in ("V1", "V2", "V3"):
                    rows[v].append({**base, "ret": 0.0 if v == "V3" else np.nan})
                continue
            u = spread_unit(e, sc, m)
            units[a] = u
            one = size({a: u}, C / 2, B, cfg)                        # V3-a: half the capital, full step
            rows["V3"].append({**base, **u, "q": one["q"][a], "pnl_cycle": one["pnl"], "capital": C / 2, "ret": one["ret"],
                               "below_min_lot": one["q"][a] == 0})
            for v, legs in (("V2", [(e["K_s"], False, -1)]), ("V1", [(e["K_atm"], False, -1), (e["K_atm"], True, -1)])):
                n = naked_unit(e, legs, sc, m) if legs[0][0] is not None else None
                rows[v].append({**base, **(n or {}), "ret": n["ret"] if n else np.nan, "status": "ok" if n else "no_hedge_data"})
        if units:
            p = size(units, C, B, cfg)
            row = {"friday": d, "assets": "+".join(units), "ret": p["ret"], "pnl": p["pnl"], "capital": C, "risk": p["risk"],
                   "margin_cross": p["margin_cross"], "margin_pm": p["margin_pm"],
                   "margin_cross_infeasible": p["margin_cross_infeasible"], "margin_infeasible": p["margin_infeasible"],
                   "atm_iv_mean": np.mean([entries[(a, d)]["atm_iv"] for a in units])}
            for a, u in units.items():
                q = p["q"][a]
                row.update({f"{a}_q": q, f"{a}_K_s": u["K_s"], f"{a}_K_l": u["K_l"], f"{a}_delta_s": u["delta_s"],
                            f"{a}_delta_l": u["delta_l"], f"{a}_iv_s": u["iv_s"], f"{a}_iv_l": u["iv_l"],
                            f"{a}_fair_s": u["fair_s"], f"{a}_fair_l": u["fair_l"], f"{a}_fill_s": u["fill_s"],
                            f"{a}_fill_l": u["fill_l"], f"{a}_S_T": entries[(a, d)]["S_T"], f"{a}_F": entries[(a, d)]["F"]})
                for k in ("premium_fair", "spread_cost", "payoff", "fees", "delivery", "pnl"):
                    row[f"{a}_{k}"] = q * u[k]
            rows["P"].append(row)
        else:
            rows["P"].append({"friday": d, "assets": "", "ret": 0.0, "pnl": 0.0, "capital": C})
    return {k: pd.DataFrame(v) for k, v in rows.items()}


def unit_table(markets: dict[str, Market], entries: dict, days: pd.DatetimeIndex, sc: dict[str, Any]) -> dict[pd.Timestamp, dict]:
    """Per Friday: {asset: spread unit} for the ladders (sizing is redone per capital/step)."""
    out = {}
    for d in days:
        out[d] = {a: spread_unit(entries[(a, d)], sc, m) for a, m in markets.items() if entries[(a, d)]["status"] == "ok"}
    return out
