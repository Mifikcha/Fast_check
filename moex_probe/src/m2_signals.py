"""Stage M2: common minute panel, entry prices, forward returns and the five pre-registered signals S1-S5.

Rows are consecutive MSK minutes (M1 `sessions.minute_grid` per instrument, aligned on one index). A signal at row t uses
closes up to t; the trade enters at the open of t+1 (last price if t+1 has no trade) and exits at the open of t+1+h,
both inside the session window of t. Daily windows (mu/sd, beta, thresholds) use strictly earlier dates only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .common import ROOT, sha256_file
from .iss import load
from .sessions import minute_grid

CONFIG_M2 = ROOT / "configs" / "stageM2_frozen.yaml"


def load_config_m2(path: Path = CONFIG_M2) -> tuple[dict[str, Any], dict[str, str]]:
    import hashlib, json
    section = yaml.safe_load(path.read_text(encoding="utf-8"))["stageM2"]
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return section, {"config_path": str(path), "config_file_sha256": sha256_file(path),
                     "section_sha256": hashlib.sha256(canonical.encode()).hexdigest()}


# --------------------------------------------------------------------------- panel

def panel(names: list[str], windows: list[list[str]], start: str, end: str) -> dict[str, Any]:
    """Arrays on one minute index [start, end + 1 day): close (ffilled inside a window), px (entry price), low, high,
    seg (window id, -1 outside), sec (contract code). Dates after `end` are never loaded into the arrays."""
    idx = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(days=1), freq="min", inclusive="left")
    out: dict[str, Any] = {"begin": idx, "date": idx.normalize(), "close": {}, "px": {}, "low": {}, "high": {}, "sec": {}}
    seg = None
    for n in names:
        c = load(f"candles_{n}.parquet")
        c = c[(c["begin"] >= idx[0]) & (c["begin"] <= idx[-1])]
        g = minute_grid(c, windows).set_index("begin").reindex(idx)
        raw = c.set_index("begin")[["open", "low", "high"]].reindex(idx)
        close = g["close"].to_numpy(float)
        traded = g["traded"].eq(True).to_numpy()
        out["close"][n] = close
        out["px"][n] = np.where(traded, raw["open"].to_numpy(float), close)      # price available at the minute start
        out["low"][n] = np.where(traded, raw["low"].to_numpy(float), close)
        out["high"][n] = np.where(traded, raw["high"].to_numpy(float), close)
        out["sec"][n] = pd.factorize(g["secid"])[0]                               # -1 where missing
        s = g["segment"].fillna(-1).to_numpy(np.int64)
        seg = s if seg is None else np.maximum(seg, s)                           # same day x window id for all instruments
    out["seg"] = seg
    return out


def shift(a: np.ndarray, k: int) -> np.ndarray:
    """a[t + k] at row t (NaN beyond the end), k may be negative."""
    out = np.full(len(a), np.nan)
    if k >= 0:
        out[: len(a) - k] = a[k:]
    else:
        out[-k:] = a[:k]
    return out


def same_seg(seg: np.ndarray, k: int) -> np.ndarray:
    """Row t and row t + k are in the same session window."""
    s = shift(seg.astype(float), k)
    return (seg >= 0) & (s == seg)


def forward(p: dict[str, Any], n: str, h: int, delay: int = 0) -> np.ndarray:
    """ln(px[t+1+delay+h] / px[t+1+delay]); NaN unless t, entry and exit are in one window."""
    a, b = 1 + delay, 1 + delay + h
    pa, pb = shift(p["px"][n], a), shift(p["px"][n], b)
    ok = same_seg(p["seg"], b) & same_seg(p["seg"], a)
    with np.errstate(all="ignore"):
        return np.where(ok, np.log(pb / pa), np.nan)


def back(p: dict[str, Any], n: str, h: int) -> np.ndarray:
    """ln(close[t] / close[t-h]) inside one window."""
    c = p["close"][n]
    with np.errstate(all="ignore"):
        return np.where(same_seg(p["seg"], -h), np.log(c / shift(c, -h)), np.nan)


# --------------------------------------------------------------------------- daily causal windows

def _prev_days(stat: pd.DataFrame, days: int, key: pd.Series | None = None, need: int | None = None) -> pd.DataFrame:
    """Sum the per-date sums of the previous `days` dates (with the same key, if given); strictly earlier dates only."""
    stat = stat.sort_index()
    need = days if need is None else need
    rows = []
    vals = stat.to_numpy(float)
    keys = key.reindex(stat.index).to_numpy() if key is not None else None
    for i in range(len(stat)):
        j = np.arange(max(0, i - 3 * days), i)
        if keys is not None:
            j = j[keys[j] == keys[i]]
        j = j[-days:]
        rows.append(vals[j].sum(axis=0) if len(j) >= need else np.full(vals.shape[1], np.nan))
    return pd.DataFrame(rows, index=stat.index, columns=stat.columns)


def s1_spread(p: dict[str, Any], cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(e, z): e = ln RI - ln MIX + ln Si; mu, sd over the previous 5 trading days with the same three contracts."""
    with np.errstate(all="ignore"):
        e = np.log(p["close"]["RI"]) - np.log(p["close"]["MIX"]) + np.log(p["close"]["Si"])
    key = p["sec"]["RI"] * 1_000_000 + p["sec"]["MIX"] * 1000 + p["sec"]["Si"]
    ok = np.isfinite(e)
    df = pd.DataFrame({"date": p["date"][ok], "e": e[ok], "key": key[ok]})
    st = df.groupby("date").agg(n=("e", "size"), s1=("e", "sum"), s2=("e", lambda x: (x * x).sum()))
    k = df.groupby("date")["key"].first()
    w = cfg["hypotheses"]["S1"]["window_days"]
    prev = _prev_days(st, w, k)
    mu = prev["s1"] / prev["n"]
    sd = np.sqrt(prev["s2"] / prev["n"] - mu ** 2)
    # a day with a different contract triple than its window gets NaN (window keyed by today's contracts)
    d = pd.Series(p["date"])
    m, s = d.map(mu).to_numpy(float), d.map(sd).to_numpy(float)
    day_key = d.map(k).to_numpy()
    with np.errstate(all="ignore"):
        z = np.where(key == day_key, (e - m) / s, np.nan)
    return e, z


def s2_beta(p: dict[str, Any], y: str, x: str, days: int) -> np.ndarray:
    """Per-minute beta of 1-min returns of y on x over the previous `days` trading days (no intercept)."""
    rx, ry = back(p, x, 1), back(p, y, 1)
    ok = np.isfinite(rx) & np.isfinite(ry)
    df = pd.DataFrame({"date": p["date"][ok], "xy": rx[ok] * ry[ok], "xx": rx[ok] ** 2})
    prev = _prev_days(df.groupby("date").sum(), days)
    return pd.Series(p["date"]).map(prev["xy"] / prev["xx"]).to_numpy(float)


def s4_threshold(p: dict[str, Any], r: np.ndarray, q: float, days: int) -> np.ndarray:
    """q-quantile of |R(h)| by clock hour over the previous `days` trading days (pooled minutes)."""
    hour = p["begin"].hour.to_numpy()
    ok = np.isfinite(r)
    df = pd.DataFrame({"date": p["date"][ok], "hour": hour[ok], "a": np.abs(r[ok])})
    thr = {}
    for hr, part in df.groupby("hour"):
        by = [(d, g.to_numpy()) for d, g in part.groupby("date")["a"]]
        for i, (d, _) in enumerate(by):
            if i >= days:
                thr[(d, hr)] = np.quantile(np.concatenate([v for _, v in by[i - days:i]]), q)
    t = pd.Series(thr)
    keys = pd.MultiIndex.from_arrays([p["date"], hour])
    return t.reindex(keys).to_numpy(float)


def s5_gap(p: dict[str, Any], n: str, main_open: str) -> np.ndarray:
    """sign(gap) at the first traded minute at/after the main-session open, NaN elsewhere and across contracts."""
    begin, close, px, sec = p["begin"], p["close"][n], p["px"][n], p["sec"][n]
    hhmm = begin.hour * 60 + begin.minute
    h0 = int(main_open[:2]) * 60 + int(main_open[3:])
    traded_close = pd.Series(np.where(np.isfinite(close), close, np.nan))
    df = pd.DataFrame({"date": p["date"], "close": traded_close, "px": px, "sec": sec, "main": (hhmm >= h0) & np.isfinite(close)})
    last = df[np.isfinite(df["close"])].groupby("date").agg(last=("close", "last"), sec_last=("sec", "last"))
    first = df[df["main"]].reset_index(names="row").groupby("date").first()
    first = first.join(last.shift(1), how="left")                         # previous trading day with trades
    gap = np.where(first["sec"] == first["sec_last"], np.log(first["px"] / first["last"]), np.nan)
    out = np.full(len(close), np.nan)
    out[first["row"].to_numpy()] = np.sign(gap)
    return out


# --------------------------------------------------------------------------- cells

def cells(p: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Every (hypothesis, target, h): signal array, legs [(instrument, weight)], label. S5 sign stays raw (dev fixes it)."""
    hy = cfg["hypotheses"]
    out = []
    e, z = s1_spread(p, cfg)
    betas = {t: s2_beta(p, t, v["lead"], hy["S2"]["beta_window_days"]) for t, v in hy["S2"]["targets"].items()}
    for h in cfg["horizons_min"]:
        for t, legs in hy["S1"]["targets"].items():
            w = [(l, -1.0 if l == "MIX" else 1.0) for l in legs]
            out.append({"hyp": "S1", "target": t, "h": h, "signal": -z, "legs": w})
        for t, v in hy["S2"]["targets"].items():
            out.append({"hyp": "S2", "target": t, "h": h, "signal": back(p, v["lead"], h) - betas[t] * back(p, t, h),
                        "legs": [(t, 1.0)]})
        rb = back(p, "BR", h)
        for t, sgn in hy["S3"]["targets"].items():
            out.append({"hyp": "S3", "target": t, "h": h, "signal": sgn * rb, "legs": [(t, 1.0)]})
        for t in hy["S4"]["targets"]:
            r = back(p, t, h)
            thr = s4_threshold(p, r, hy["S4"]["quantile"], hy["S4"]["window_days"])
            sig = np.where(np.isfinite(thr) & np.isfinite(r), np.where(np.abs(r) >= thr, -np.sign(r), 0.0), np.nan)
            out.append({"hyp": "S4", "target": t, "h": h, "signal": sig, "legs": [(t, 1.0)]})
        for t in hy["S5"]["targets"]:
            out.append({"hyp": "S5", "target": t, "h": h, "signal": s5_gap(p, t, hy["S5"]["main_open"]), "legs": [(t, 1.0)]})
    return out


def leg_return(p: dict[str, Any], legs: list[tuple[str, float]], h: int, delay: int = 0) -> np.ndarray:
    """Sum of weighted forward log returns of the legs (equal notional per leg)."""
    return sum(w * forward(p, n, h, delay) for n, w in legs)
