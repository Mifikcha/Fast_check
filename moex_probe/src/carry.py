"""H-M3: carry on MOEX. (a) perpetual funding, (b) quarterly implied rate vs RUSFAR, (c) perpetual vs quarterly.

Funding sign (MOEX guide): SWAPRATE > 0 -> longs pay shorts; per unit of the underlying, in price units.
f_t = SWAPRATE_t / settle_{t-1} is the daily funding as a fraction of the price (positive = cost of a long).
All returns on capital are compared with RUSFAR on the same dates.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .iss import load


def funding(secid: str) -> pd.DataFrame:
    d = load(f"daily_{secid}.parquet")
    d = d[d["SETTLEPRICE"].notna() & (d["SETTLEPRICE"] > 0)].sort_values("TRADEDATE").reset_index(drop=True)
    d["prev_settle"] = d["SETTLEPRICE"].shift(1)
    d["f"] = d["SWAPRATE"].astype(float) / d["prev_settle"]
    return d.dropna(subset=["f"])[["TRADEDATE", "CLOSE", "SETTLEPRICE", "prev_settle", "SWAPRATE", "f", "VALUE"]]


def funding_rule(d: float, l1: float, l2: float) -> float:
    """MOEX: MIN(L2; MAX(-L2; MIN(-L1, D) + MAX(L1, D)))."""
    return min(l2, max(-l2, min(-l1, d) + max(l1, d)))


def next_record(s: pd.Series, days: pd.Series) -> np.ndarray:
    """Value of the first record dated strictly after each day (CBR rate set that day for the next one)."""
    i = s.index.searchsorted(pd.DatetimeIndex(days), side="right")
    return np.where(i < len(s), s.to_numpy()[np.clip(i, 0, len(s) - 1)], np.nan)


def reconcile(secid: str, candles: pd.DataFrame, cbr: pd.Series, spec: dict[str, Any]) -> pd.DataFrame:
    """USDRUBF / EURRUBF: D = VWAP 10:00-15:30 (minute closes x volume) - CBR rate set that day."""
    c = candles[(candles["begin"].dt.strftime("%H:%M") >= spec["window"][0]) & (candles["begin"].dt.strftime("%H:%M") < spec["window"][1])]
    g = c.assign(pv=c["close"] * c["volume"], day=c["begin"].dt.normalize()).groupby("day")
    vwap = (g["pv"].sum() / g["volume"].sum()).rename("vwap")
    f = funding(secid).set_index("TRADEDATE").join(vwap, how="inner")
    f["cbr_next"] = next_record(cbr, f.index.to_series())
    f["D"] = f["vwap"] - f["cbr_next"]
    f["L1"], f["L2"] = spec["K1"] * f["prev_settle"], spec["K2"] * f["prev_settle"]
    f["swaprate_formula"] = [funding_rule(d, a, b) for d, a, b in zip(f["D"], f["L1"], f["L2"])]
    f["abs_diff"] = (f["swaprate_formula"] - f["SWAPRATE"]).abs()
    return f.reset_index(names="TRADEDATE")


def monthly_rates(rates: pd.DataFrame) -> pd.DataFrame:
    return rates.set_index("date").resample("MS").mean()


def funding_summary(secid: str, rates: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per day and per month: annualized funding (% of price, long pays), zero / observed-cap shares, RUSFAR."""
    f = funding(secid)
    f["zero"] = f["SWAPRATE"] == 0
    cap = f["f"].abs().rolling(63, min_periods=10).max()
    f["at_cap"] = (f["f"].abs() >= 0.99 * cap) & ~f["zero"]
    m = f.set_index("TRADEDATE").resample("MS").agg(f_sum=("f", "sum"), days=("f", "size"), zero=("zero", "mean"),
                                                     at_cap=("at_cap", "mean"))
    span = (m.index + pd.offsets.MonthBegin(1) - m.index).days
    m["funding_ann_pct"] = 100 * m["f_sum"] * 365 / span
    m = m.join(monthly_rates(rates)[["RUSFAR", "key_rate", "SOFR", "ECBESTRVOLWGTTRMDMNRT", "RUSFARCNY"]], how="left")
    return f.assign(secid=secid), m.reset_index(names="month").assign(secid=secid)


def front_series(name: str) -> pd.DataFrame:
    """Daily close/settle of the active (front) quarterly with its expiry and roll date."""
    chain, daily = load(f"chain_{name}.parquet").dropna(subset=["from"]), load(f"daily_{name}.parquet")
    rows = []
    for secid, a, b, exp, roll in zip(chain["secid"], chain["from"], chain["till"], chain["expiration_date"], chain["roll_date"]):
        d = daily[(daily["SECID"] == secid) & (daily["TRADEDATE"] >= a) & (daily["TRADEDATE"] <= b)]
        rows.append(d.assign(expiry=exp, roll_date=roll))
    out = pd.concat(rows, ignore_index=True)
    return out[out["CLOSE"].notna() & (out["CLOSE"] > 0)][["TRADEDATE", "SECID", "CLOSE", "SETTLEPRICE", "VALUE", "expiry", "roll_date"]]


def spot_series(name: str, spec: dict[str, Any], rates: pd.DataFrame) -> pd.Series:
    if spec["source"] == "cbr":
        s = rates.set_index("date")[spec["code"]].dropna()
        return s  # used through next_record (rate set on the day)
    d = load(f"spot_{spec['secid']}.parquet")
    return d.set_index("TRADEDATE")["CLOSE"].astype(float).dropna()


def units(ratio: pd.Series) -> float:
    return float(10 ** np.round(np.log10(ratio.median())))


def implied_rates(name: str, spec: dict[str, Any], rates: pd.DataFrame) -> pd.DataFrame:
    """(F / (m S) - 1) * 365 / days to expiry for the front contract; RUSFAR and foreign rates alongside."""
    fq = front_series(name).set_index("TRADEDATE")
    s = spot_series(name, spec, rates)
    fq["spot"] = next_record(s, fq.index.to_series()) if spec["source"] == "cbr" else s.reindex(fq.index).to_numpy()
    fq = fq.dropna(subset=["spot"])
    m = units(fq["CLOSE"] / fq["spot"])
    fq["days"] = (fq["expiry"] - fq.index).dt.days
    fq = fq[fq["days"] >= 10]
    fq["implied_pct"] = 100 * (fq["CLOSE"] / (m * fq["spot"]) - 1) * 365 / fq["days"]
    r = rates.set_index("date")
    fq = fq.join(r[["RUSFAR", "key_rate", "SOFR", "ECBESTRVOLWGTTRMDMNRT", "RUSFARCNY"]], how="left")
    fq[["RUSFAR", "key_rate"]] = fq[["RUSFAR", "key_rate"]].ffill()
    fq["rusfar_minus_implied_pp"] = fq["RUSFAR"] - fq["implied_pct"]
    return fq.reset_index(names="date").assign(instrument=name, units=m)


def dividend_adjustment(perp: str, days: pd.DatetimeIndex) -> pd.Series:
    """Per trading day: dividend adjustment in price units of the perpetual (long receives). A record date on a
    non-trading day moves to the previous trading day (MOEX guide). Zero when the perpetual has none."""
    try:
        d = load(f"div_{perp}.parquet")
    except FileNotFoundError:
        return pd.Series(0.0, index=days)
    i = days.searchsorted(pd.DatetimeIndex(d["date"]), side="right") - 1
    ok = i >= 0
    return pd.Series(d["value"].to_numpy(float)[ok], index=days[i[ok]]).groupby(level=0).sum().reindex(days, fill_value=0.0)


def perp_vs_quarterly(perp: str, name: str, cfg: dict[str, Any], margins: dict[str, float], cost_bps: dict[str, float],
                      rates: pd.DataFrame, *, with_dividends: bool = True) -> pd.DataFrame:
    """Each research day: enter at the daily close, hold to the quarterly roll date, exit at the close there.

    Direction (fixed rule, not fitted): basis minus the expected funding to the roll (mean of the last 20 published
    values x funding days left) > 0 -> long perpetual / short quarterly, else the reverse.
    Dividend adjustment: the position is open at 23:50 of every day in [t, te), so record dates in (t, te] count.
    """
    c = cfg["carry"]
    f = funding(perp).set_index("TRADEDATE")
    div = dividend_adjustment(perp, f.index) if with_dividends else pd.Series(0.0, index=f.index)
    cum_div = div.cumsum()
    fq = front_series(name).set_index("TRADEDATE")
    j = fq.join(f[["CLOSE", "f", "VALUE"]].rename(columns={"CLOSE": "perp", "VALUE": "perp_value"}), how="inner")
    m = units(j["CLOSE"] / j["perp"])
    cum_f = f["f"].cumsum()
    lookback = f["f"].rolling(c["funding_lookback_days"], min_periods=c["funding_lookback_days"]).mean()
    perp_days = f.index
    rows = []
    rusfar = rates.set_index("date")["RUSFAR"].ffill()
    for t, r in j.iterrows():
        exit_day = r["roll_date"] - pd.Timedelta(days=1)
        later = j[(j.index <= exit_day) & (j["SECID"] == r["SECID"])]
        if later.empty or later.index[-1] <= t:
            continue
        x = later.iloc[-1]
        te = later.index[-1]
        days = (te - t).days
        if days < 10 or not np.isfinite(lookback.get(t, np.nan)):
            continue
        n_fund = int(((perp_days > t) & (perp_days <= te)).sum())
        basis = r["CLOSE"] / (m * r["perp"]) - 1
        expected = lookback[t] * n_fund
        realized_f = cum_f[te] - cum_f[t]
        div_adj = (cum_div[te] - cum_div[t]) / r["perp"]
        long_perp = (x["perp"] - r["perp"]) / r["perp"] - realized_f + div_adj - (x["CLOSE"] - r["CLOSE"]) / (m * r["perp"])
        d = 1.0 if basis - expected > 0 else -1.0
        capital = (margins[perp] + margins[name]) * (1 + c["reserve"])
        row = {"date": t, "pair": f"{perp}-{name}", "quarterly": r["SECID"], "exit": te, "days": days, "basis": basis,
               "expected_funding": expected, "realized_funding": realized_f, "dividend_adj": div_adj, "direction": d, "gross": d * long_perp,
               "capital_per_notional": capital, "rusfar": rusfar.asof(t),
               "adv_min_rub": min(r["VALUE"], r["perp_value"])}
        for b, cost in cost_bps.items():
            row[f"ret_ann_pct_{b}"] = 100 * (d * long_perp - cost / 1e4) / capital * 365 / days
        rows.append(row)
    return pd.DataFrame(rows)


def criterion_months(df: pd.DataFrame, col: str, cfg: dict[str, Any], half_split: str) -> dict[str, Any]:
    """Monthly mean return on capital vs RUSFAR + 3 pp; share of months that pass (full / H1 / H2)."""
    k = cfg["carry"]["criterion"]
    m = df.set_index("date").resample("MS").agg({col: "mean", "rusfar": "mean"}).dropna()
    m["pass"] = m[col] >= m["rusfar"] + k["excess_pp"]
    split = pd.Timestamp(half_split)
    return {"months": len(m), "share_pass": float(m["pass"].mean()) if len(m) else np.nan,
            "share_pass_H1": float(m.loc[m.index < split, "pass"].mean()) if (m.index < split).any() else np.nan,
            "share_pass_H2": float(m.loc[m.index >= split, "pass"].mean()) if (m.index >= split).any() else np.nan,
            "mean_excess_pp": float((m[col] - m["rusfar"]).mean()) if len(m) else np.nan,
            "interesting_return": bool(len(m) and m["pass"].mean() >= k["share_months"])}
