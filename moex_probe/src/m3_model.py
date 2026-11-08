"""Stage M3 model: MOEX-vs-external panel on a UTC minute grid, deviation d(t), half-life, oracle, rule, margins.

Conventions (frozen in configs/stageM3_frozen.yaml):
- s(t) = 1e4 * ln(P_moex_usd / P_ext), only at minutes where MOEX traded and the external quote exists ("common").
- norm and sigma for MOEX trading day D use common minutes of the previous `window_days` trading days only (< D).
- position on the spread: side = -sign(d) (short the expensive side). P&L per 1 USD notional on each leg, in bps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .sessions import minute_grid

MSK = pd.Timedelta(hours=3)


# --------------------------------------------------------------------------- panel

def moex_minutes(candles: pd.DataFrame, windows: list[list[str]]) -> pd.DataFrame:
    """UTC-indexed MOEX minute grid: close (ffill inside a session window), traded, high/low, secid, trade day (MSK)."""
    g = minute_grid(candles, windows)
    c = candles.set_index("begin")
    g["high"] = c["high"].reindex(g["begin"]).to_numpy()
    g["low"] = c["low"].reindex(g["begin"]).to_numpy()
    g["day"] = g["begin"].dt.normalize()
    g.index = pd.DatetimeIndex(g["begin"] - MSK, name="utc")
    return g[~g["missing"]][["close", "high", "low", "traded", "secid", "day"]]


def utc_session_open(index: pd.DatetimeIndex, windows: list[list[str]]) -> np.ndarray:
    """True where the UTC minute is inside a MOEX session window (time of day only; used by the synthetic tests)."""
    msk = index + MSK
    mod = np.asarray(msk.hour * 60 + msk.minute)
    out = np.zeros(len(index), bool)
    for a, b in windows:
        ha, ma = map(int, a.split(":"))
        hb, mb = map(int, b.split(":"))
        out |= (mod >= ha * 60 + ma) & (mod < hb * 60 + mb)
    return out


def cross_usdcny(si: pd.DataFrame, cr: pd.DataFrame) -> pd.DataFrame:
    """MOEX USD/CNY = Si / (CR * 1000), only where both legs are the same expiry (last two chars of secid)."""
    j = si.join(cr, how="inner", lsuffix="_si", rsuffix="_cr")
    same = j["secid_si"].astype(str).str[-2:] == j["secid_cr"].astype(str).str[-2:]
    j = j[same]
    return pd.DataFrame({"close": j["close_si"] / (j["close_cr"] * 1000.0), "traded": j["traded_si"] & j["traded_cr"],
                         "secid": j["secid_si"], "day": j["day_si"]}, index=j.index)


def synthetic_gold(gld: pd.DataFrame, si: pd.DataFrame, oz: float) -> pd.DataFrame:
    """USD per oz from GLDRUBF (RUB per gram) and Si (RUB per 1000 USD); segment = Si contract."""
    j = gld.join(si[["close", "secid"]], how="inner", rsuffix="_si")
    f = oz / (j["close_si"] / 1000.0)
    return pd.DataFrame({"close": j["close"] * f, "high": j["high"] * f, "low": j["low"] * f, "traded": j["traded"],
                         "secid": j["secid_si"], "day": j["day"]}, index=j.index)


def panel(moex: pd.DataFrame, ext: pd.DataFrame) -> pd.DataFrame:
    """Outer join on UTC minutes. ext: index UTC, close/high/low/volume (24/7 venue)."""
    p = moex.add_prefix("m_").join(ext.add_prefix("e_"), how="outer")
    # both sides trade: a MOEX trade and an external trade in the same minute (a zero-volume kline is a stale price)
    p["common"] = p["m_traded"].fillna(False).astype(bool) & p["e_close"].notna() & (p["e_volume"].fillna(0) > 0)
    p["s"] = np.where(p["common"], 1e4 * np.log(p["m_close"] / p["e_close"]), np.nan)
    return p


# --------------------------------------------------------------------------- deviation

def daily_norm(s: pd.Series, day: pd.Series, seg: pd.Series | None, window: int, min_days: int) -> pd.DataFrame:
    """Per (day, segment): median and std of s over common minutes of the previous `window` trading days (< day).

    With `seg`, only minutes of the same segment count and at least `min_days` such days are required."""
    df = pd.DataFrame({"s": s.to_numpy(), "day": day.to_numpy(),
                       "seg": (seg.to_numpy() if seg is not None else np.zeros(len(s)))}).dropna(subset=["s"])
    days = np.sort(df["day"].unique().astype("datetime64[ns]"))
    rows = []
    for g, part in df.groupby("seg", sort=False):
        by_day = {np.datetime64(d, "ns"): v["s"].to_numpy() for d, v in part.groupby("day")}
        seg_days = np.array(sorted(by_day), dtype="datetime64[ns]")
        for d in seg_days:
            i = np.searchsorted(days, d)
            lo = days[max(0, i - window)]
            prev = [by_day[x] for x in seg_days[(seg_days >= lo) & (seg_days < d)]]
            if len(prev) >= (min_days if seg is not None else window // 2):
                v = np.concatenate(prev)
                rows.append({"day": pd.Timestamp(d), "seg": g, "norm": float(np.median(v)), "sigma": float(np.std(v))})
    return pd.DataFrame(rows, columns=["day", "seg", "norm", "sigma"])


def deviation(p: pd.DataFrame, cfg_dev: dict[str, Any], variant: str, carry_bps: pd.Series | None = None) -> pd.DataFrame:
    """Adds columns norm, sigma, d, s_used for common minutes. variant 'median' (by segment) or 'theo' (s - carry)."""
    c = p[p["common"]].copy()
    if variant == "theo":
        c["s_used"] = c["s"] - carry_bps.reindex(c.index).to_numpy()
        seg = None
    else:
        c["s_used"] = c["s"]
        seg = c["m_secid"]
    n = daily_norm(c["s_used"], c["m_day"], seg, cfg_dev["window_days"], cfg_dev["min_days_same_segment"])
    key = c["m_secid"] if seg is not None else pd.Series(0, index=c.index)
    m = pd.DataFrame({"day": c["m_day"].to_numpy(), "seg": key.to_numpy()}).merge(n, on=["day", "seg"], how="left")
    c["norm"], c["sigma"] = m["norm"].to_numpy(), m["sigma"].to_numpy()
    c["d"] = c["s_used"] - c["norm"]
    return c


def carry_theo(index: pd.DatetimeIndex, secid: pd.Series, expiry: dict[str, pd.Timestamp], rate_pct: pd.Series) -> pd.Series:
    """1e4 * r * T: r (% p.a.) known at t (previous published value), T = years to the contract expiry."""
    exp = pd.to_datetime(secid.map(expiry)).to_numpy()
    T = (exp - index.to_numpy()) / np.timedelta64(365, "D")
    r = rate_pct.sort_index().reindex(index.normalize(), method="ffill").shift(0).to_numpy() / 100.0
    return pd.Series(1e4 * r * T, index=index)


# --------------------------------------------------------------------------- half-life

def half_lives(c: pd.DataFrame, k: float, max_days: int = 10) -> pd.DataFrame:
    """Episodes: |d| crosses k*sigma from below; half-life = hours until |d| <= |d0|/2 (or sign flip), same segment."""
    d, sg = c["d"].to_numpy(), c["sigma"].to_numpy()
    t = c.index.to_numpy()
    seg = c["m_secid"].astype(str).to_numpy()
    out, i, n = [], 1, len(d)
    above = np.abs(d) > k * sg
    while i < n:
        if above[i] and not above[i - 1] and np.isfinite(d[i]):
            d0, j = d[i], i + 1
            while j < n and seg[j] == seg[i] and np.sign(d[j]) == np.sign(d0) and abs(d[j]) > abs(d0) / 2 \
                    and (t[j] - t[i]) < np.timedelta64(max_days, "D"):
                j += 1
            done = j < n and seg[j] == seg[i] and (t[j] - t[i]) < np.timedelta64(max_days, "D")
            out.append({"utc": t[i], "d0": d0, "hours": (t[min(j, n - 1)] - t[i]) / np.timedelta64(1, "h"), "done": done})
            i = j
        i += 1
    return pd.DataFrame(out, columns=["utc", "d0", "hours", "done"])


def ar1_half_life_h(c: pd.DataFrame, step_min: int = 15) -> float:
    x = c["d"].resample(f"{step_min}min").last().dropna()
    a, b = x.to_numpy()[:-1], x.to_numpy()[1:]
    phi = np.polyfit(a, b, 1)[0] if len(a) > 10 else np.nan
    return float(np.log(0.5) / np.log(phi) * step_min / 60) if 0 < phi < 1 else float("nan")


# --------------------------------------------------------------------------- costs, funding, margin

@dataclass
class Leg:
    moex_rt_bps: float           # MOEX round trip (all MOEX legs)
    ext_rt_bps: float            # external round trip (fee + half spread, both sides)
    moex_margin: float           # MOEX initial margin per 1 USD notional
    funding: pd.Series           # external funding rate per payment, index UTC (long pays when > 0)
    moex_funding_bps_day: pd.Series | None = None   # MOEX perpetual funding, bps/day by MSK day (long pays)


def funding_bps(f: pd.Series, t0, t1) -> float:
    """Sum of external funding (bps) paid by a long held over (t0, t1]."""
    i0, i1 = f.index.searchsorted(t0, "right"), f.index.searchsorted(t1, "right")
    return float(1e4 * f.iloc[i0:i1].sum())


def moex_funding(fb: pd.Series | None, day0, day1) -> float:
    if fb is None:
        return 0.0
    i0, i1 = fb.index.searchsorted(day0, "right"), fb.index.searchsorted(day1, "right")
    return float(fb.iloc[i0:i1].sum())


def liquidation(p: pd.DataFrame, t0, t1, side: int, moex_margin: float, L: float) -> tuple[Any, str] | None:
    """First minute in (t0, t1] when one leg's adverse move from entry ate its own margin; margins are not shared.

    side = +1: long spread = long MOEX, short external. Uses minute highs/lows of each venue."""
    w = p.loc[t0:t1].iloc[1:]
    m0, e0 = p.at[t0, "m_close"], p.at[t0, "e_close"]
    if side > 0:
        m_adv = 1 - w["m_low"].fillna(w["m_close"]) / m0
        e_adv = w["e_high"].fillna(w["e_close"]) / e0 - 1
    else:
        m_adv = w["m_high"].fillna(w["m_close"]) / m0 - 1
        e_adv = 1 - w["e_low"].fillna(w["e_close"]) / e0
    hit_m, hit_e = w.index[m_adv.to_numpy() >= moex_margin], w.index[e_adv.to_numpy() >= 1.0 / L]
    first = [(h[0], name) for h, name in ((hit_m, "moex"), (hit_e, "external")) if len(h)]
    return min(first) if first else None


# --------------------------------------------------------------------------- rule

def rule_trades(c: pd.DataFrame, p: pd.DataFrame, leg: Leg, k: float, exit_sigma: float, time_stop_days: int,
                worsen: float, delay_min: int, L: float, end=None) -> pd.DataFrame:
    """One position at a time. Signal at common minute t from d(t), sigma(t); execution at the first common minute
    >= t + delay (within 60 min). Exits: back to exit_sigma*sigma, time stop (MOEX trading days), worsening x2,
    liquidation (closes both legs at once)."""
    t = c.index.to_numpy()
    d, sg, s = c["d"].to_numpy(), c["sigma"].to_numpy(), c["s"].to_numpy()
    norm = c["norm"].to_numpy()
    seg = c["m_secid"].astype(str).to_numpy()
    day_rank = pd.factorize(c["m_day"], sort=True)[0]
    days = c["m_day"].to_numpy()
    n, delay, rows, i = len(t), np.timedelta64(delay_min, "m"), [], 0

    def exec_at(j: int) -> int:
        e = np.searchsorted(t, t[j] + delay)
        return e if e < n and t[e] - t[j] <= np.timedelta64(60, "m") and seg[e] == seg[j] else -1

    while i < n:
        if not (np.isfinite(d[i]) and np.isfinite(sg[i]) and sg[i] > 0 and abs(d[i]) > k * sg[i]):
            i += 1
            continue
        a = exec_at(i)
        if a < 0:
            i += 1
            continue
        side, d_sig = -int(np.sign(d[i])), d[i]
        j, reason = a + 1, "segment_end"
        while j < n and seg[j] == seg[a]:
            if not np.isfinite(d[j]):
                j += 1
                continue
            if -side * d[j] <= exit_sigma * sg[j]:
                reason = "target"
            elif day_rank[j] - day_rank[a] >= time_stop_days:
                reason = "time"
            elif -side * d[j] >= worsen * abs(d_sig):
                reason = "worsen"
            if reason != "segment_end":
                break
            j += 1
        if j >= n or seg[j] != seg[a]:
            j, reason = j - 1, "segment_end"           # close at the last common minute of the segment
            b = j
        else:
            b = exec_at(j)
            b = j if b < 0 else b
        liq = liquidation(p, t[a], t[b], side, leg.moex_margin, L)
        if liq is not None:
            tl, which = liq
            row = _close(p, t[a], tl, side, leg, liq_leg=which, L=L)
            row.update(reason="liquidation_" + which, d_entry=d[a], d_exit=np.nan, norm_entry=norm[a], norm_exit=np.nan)
        else:
            row = _close(p, t[a], t[b], side, leg)
            row.update(reason=reason, d_entry=d[a], d_exit=d[b], norm_entry=norm[a], norm_exit=norm[b])
        row.update(signal_utc=t[i], day_entry=days[a], day_exit=days[min(b, n - 1)])
        rows.append(row)
        i = int(np.searchsorted(t, np.datetime64(row["exit_utc"]), "right"))
    cols = ["signal_utc", "entry_utc", "exit_utc", "side", "reason", "price_bps", "convergence_bps", "carry_bps",
            "funding_bps", "moex_cost_bps", "ext_cost_bps", "net_bps", "d_entry", "d_exit", "norm_entry", "norm_exit",
            "day_entry", "day_exit", "liquidated"]
    out = pd.DataFrame(rows).reindex(columns=cols)
    return out


def _close(p: pd.DataFrame, t0, t1, side: int, leg: Leg, *, liq_leg: str | None = None, L: float = 5.0,
           ext_price: float | None = None, moex_price: float | None = None) -> dict[str, Any]:
    """P&L of a closed trade. side +1: long MOEX / short external. Liquidated leg loses exactly its margin."""
    m0, e0 = p.at[t0, "m_close"], p.at[t0, "e_close"]
    w = p.loc[t0:t1]
    m1 = moex_price if moex_price is not None else w["m_close"].dropna().iloc[-1]
    e1 = ext_price if ext_price is not None else w["e_close"].dropna().iloc[-1]
    r_m, r_e = m1 / m0 - 1, e1 / e0 - 1
    if liq_leg == "moex":
        r_m = -side * leg.moex_margin
    elif liq_leg == "external":
        r_e = side * (1.0 / L)
    price = 1e4 * (side * r_m - side * r_e)
    fund = -(-side) * funding_bps(leg.funding, t0, t1)          # external side = -side; a long pays positive rates
    mfund = -side * moex_funding(leg.moex_funding_bps_day, (t0 + MSK).normalize(), (t1 + MSK).normalize())
    s0, s1 = 1e4 * np.log(m0 / e0), 1e4 * np.log(m1 / e1)
    return {"entry_utc": t0, "exit_utc": t1, "side": side, "price_bps": price, "funding_bps": fund + mfund,
            "spread_change_bps": side * (s1 - s0), "moex_cost_bps": leg.moex_rt_bps, "ext_cost_bps": leg.ext_rt_bps,
            "liquidated": liq_leg is not None}


def finish(tr: pd.DataFrame, cost_mult: float = 1.0) -> pd.DataFrame:
    """Decomposition: convergence = side*(d_exit-d_entry) (sign so that convergence > 0 earns), carry = price - convergence."""
    tr = tr.copy()
    conv = tr["side"] * (tr["d_exit"] - tr["d_entry"])
    tr["convergence_bps"] = conv.where(tr["d_exit"].notna(), tr["price_bps"])
    tr["carry_bps"] = tr["price_bps"] - tr["convergence_bps"]
    tr["moex_cost_bps"] *= cost_mult
    tr["ext_cost_bps"] *= cost_mult
    tr["net_bps"] = tr["price_bps"] + tr["funding_bps"] - tr["moex_cost_bps"] - tr["ext_cost_bps"]
    return tr


# --------------------------------------------------------------------------- oracle

def oracle(s: np.ndarray, seg: np.ndarray, cost_unit_bps: float, max_pos: int) -> tuple[float, np.ndarray]:
    """Max P&L (bps of one unit's notional) with positions in [-max_pos, max_pos] on the spread s, full knowledge of the
    future, cost per unit change = round trip / 2, flat at every segment boundary (rolls). Returns (pnl, positions)."""
    P = np.arange(-max_pos, max_pos + 1)
    n, m = len(s), len(P)
    V = np.where(P == 0, 0.0, -np.inf)
    back = np.zeros((n, m), np.int8)
    trans = -cost_unit_bps * np.abs(P[:, None] - P[None, :])        # [from, to]
    for i in range(1, n):
        if seg[i] != seg[i - 1]:                                     # flatten at the boundary (pay to close)
            flat = V + trans[:, max_pos]
            V = np.full(m, -np.inf)
            V[max_pos] = flat.max()
            back[i, max_pos] = int(np.argmax(flat)) + 100            # marker: forced flatten
            continue
        cand = V[:, None] + trans                                     # choose new position at i-1, hold to i
        best = cand.argmax(axis=0)
        V = cand[best, np.arange(m)] + P * (s[i] - s[i - 1])
        back[i] = best
    end = V + trans[:, max_pos]
    j = int(np.argmax(end))
    pos = np.zeros(n, np.int8)
    for i in range(n - 1, 0, -1):
        pos[i - 1] = P[j]                                            # position held over (i-1, i]
        b = int(back[i, j])
        if b >= 100:
            pos[i - 1] = 0
            j = b - 100
        else:
            j = b
    return float(end.max()), pos


# --------------------------------------------------------------------------- metrics

def excess_pp(net_bps_sum: float, years: float, capital: float, used_share: float, rf_pct: float) -> float:
    """Excess over the risk-free base, pp p.a.: idle capital earns rf, posted margin earns nothing (conservative)."""
    return 100.0 * (net_bps_sum / 1e4 / capital / years) - rf_pct * used_share


def block_bootstrap(daily: pd.Series, n: int, seed: int) -> tuple[float, float]:
    """5-95% CI of the annualised mean of a daily series, resampling calendar weeks."""
    if daily.empty:
        return float("nan"), float("nan")
    wk = daily.groupby(daily.index.to_period("W")).sum()
    rng = np.random.default_rng(seed)
    v = wk.to_numpy()
    means = np.array([rng.choice(v, len(v)).mean() for _ in range(n)]) * 52
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))
