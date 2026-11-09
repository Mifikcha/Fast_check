"""N1 core: ET windows, NYSE sessions, event filters, prices from candles, beta, discovery bounds, MDE."""
import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
CFG = yaml.safe_load(open(ROOT / "configs/stageN1_frozen.yaml", encoding="utf-8"))
HOLIDAYS = {date.fromisoformat(str(d)) for d in CFG["nyse_holidays"]}
SUN_SHIFT = datetime(2026, 8, 13, tzinfo=ET)  # internal session end moved Sun 20:00 -> 20:05 ET


def is_trading_day(d):
    return d.weekday() < 5 and d not in HOLIDAYS


def window(t_utc):
    """Off-hours window W1..W4 (or RTH) of a UTC timestamp, by ET clock, DST and NYSE holidays."""
    t = t_utc.astimezone(ET)
    d, hm = t.date(), t.time()
    sun_end = time(20, 5) if t >= SUN_SHIFT else time(20, 0)
    # W4: Fri 20:00 .. Sun 20:05, or a holiday (prev trading day 20:00 .. holiday 20:05)
    if d.weekday() == 5 or (d.weekday() == 6 and hm < sun_end) or (d.weekday() == 4 and hm >= time(20)):
        return "W4"
    if d in HOLIDAYS and hm < time(20, 5):
        return "W4"
    nxt = d + timedelta(days=1)
    if hm >= time(20) and nxt in HOLIDAYS:
        return "W4"
    if hm >= time(20) or d.weekday() == 6:
        return "W2"
    if hm < time(4):
        return "W2"
    if not is_trading_day(d):  # weekday holiday after 20:05 handled above; remaining = holiday daytime
        return "W4"
    if hm < time(9, 30):
        return "W3"
    if hm < time(16):
        return "RTH"
    return "W1"


def next_open(t_utc):
    """Next regular-session open (09:30 ET) strictly after t (same day if before 09:30 on a trading day)."""
    t = t_utc.astimezone(ET)
    d = t.date() if t.time() < time(9, 30) else t.date() + timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return datetime.combine(d, time(9, 30), ET).astimezone(timezone.utc)


def load_candles(sym, iv):
    p = ROOT / f"data/raw/hl/candles/{iv}/xyz_{sym}.json"
    k = json.load(open(p, encoding="utf-8")) if p.exists() else []
    if not k:
        return pd.DataFrame(columns=["o", "h", "l", "c", "v"])
    d = pd.DataFrame(k)
    d.index = pd.to_datetime(d.t, unit="ms", utc=True)
    return d[["o", "h", "l", "c", "v"]].astype(float)


def passes_filter(daily, t0, cfg=CFG["markets"]):
    """Listing >= N days and 30d ADV >= threshold, using only daily bars fully before t0's UTC date."""
    if daily.empty:
        return False, np.nan
    day0 = t0.normalize() if isinstance(t0, pd.Timestamp) else pd.Timestamp(t0).normalize()
    if daily.index[0] > day0 - pd.Timedelta(days=cfg["min_listed_days"]):
        return False, np.nan
    past = daily[(daily.index < day0) & (daily.index >= day0 - pd.Timedelta(days=30))]
    adv = float((past.v * past.c).mean()) if len(past) else np.nan
    return bool(adv >= cfg["min_adv_usd"]), adv


def price_at(bars, t, bar=pd.Timedelta(hours=1)):
    """Proxy P(t): close of the bar containing t (bar start <= t < bar start + bar). NaN if missing."""
    start = t.floor(bar)
    return float(bars.c.get(start, np.nan))


def beta(stock_bars, factor_bars, t0, days=30):
    """OLS beta of bar log returns over [t0-days, t0) — only data before t0."""
    lo = t0 - pd.Timedelta(days=days)
    s = np.log(stock_bars.c[(stock_bars.index >= lo) & (stock_bars.index < t0)]).diff()
    f = np.log(factor_bars.c[(factor_bars.index >= lo) & (factor_bars.index < t0)]).diff()
    j = pd.concat([s, f], axis=1, join="inner").dropna()
    if len(j) < 50 or j.iloc[:, 1].var() == 0:
        return np.nan
    return float(np.cov(j.iloc[:, 0], j.iloc[:, 1])[0, 1] / j.iloc[:, 1].var())


def bound_path(ref, bound, resets, oracle_path, trigger=0.9):
    """Discovery bounds v2 (docs): returns (lo, hi) after each oracle tick; re-anchor at trigger, hard cap after resets."""
    up = dn = 0
    lo, hi, out = ref * (1 - bound), ref * (1 + bound), []
    for x in oracle_path:
        x = min(max(x, lo), hi)
        if up < resets and x >= ref * (1 + bound * trigger):
            ref, up = ref * (1 + bound), up + 1
        elif dn < resets and x <= ref * (1 - bound * trigger):
            ref, dn = ref * (1 - bound), dn + 1
        lo, hi = ref * (1 - bound), ref * (1 + bound)
        out.append((lo, hi))
    return out


def mde(sigma, n, alpha=0.05, power=0.80):
    """Minimum detectable mean (one-sided z-test): (z_{1-a} + z_{power}) * sigma / sqrt(n)."""
    from scipy.stats import norm
    return np.inf if n <= 1 else (norm.ppf(1 - alpha) + norm.ppf(power)) * sigma / np.sqrt(n)


def n_needed(sigma, effect, alpha=0.05, power=0.80):
    from scipy.stats import norm
    return int(np.ceil(((norm.ppf(1 - alpha) + norm.ppf(power)) * sigma / effect) ** 2))
