"""Round-trip cost inputs: live l2Book spread/impact, Corwin-Schultz spread from 1m bars by window, funding.

Outputs data/N1_costs_live.csv, data/N1_costs_cs.csv, data/N1_funding_stats.csv.
"""
import glob, gzip, json, zlib
from collections import defaultdict

import numpy as np
import pandas as pd

from core import ROOT, load_candles, window

SIZES = (1_000, 10_000, 100_000)
U = open(ROOT / "data/ref/universe_stocks.txt").read().split()


def read_gz(path):
    """Lines of a gzip that may still be open for writing (stop at the truncated tail)."""
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                yield line
    except (EOFError, OSError, zlib.error):
        return


def impact(levels, mid, usd):
    left, base = usd, 0.0
    for lv in levels:
        p, q = float(lv["px"]), float(lv["sz"])
        take = min(left, p * q)
        base += take / p
        left -= take
        if left <= 1e-9:
            return abs(usd / base / mid - 1) * 1e4
    return np.nan


def live():
    acc = defaultdict(list)
    for f in sorted(glob.glob(str(ROOT / "data/raw/ws/*/*_l2Book.jsonl.gz"))):
        for line in read_gz(f):
            try:
                d = json.loads(line)["d"]
            except Exception:
                continue
            bids, asks = d["levels"]
            if not bids or not asks:
                continue
            b, a = float(bids[0]["px"]), float(asks[0]["px"])
            mid = (a + b) / 2
            w = window(pd.Timestamp(d["time"], unit="ms", tz="UTC").to_pydatetime())
            row = {"coin": d["coin"], "window": w, "spread_bp": (a - b) / mid * 1e4,
                   "depth20_usd": min(sum(float(x["px"]) * float(x["sz"]) for x in asks if float(x["px"]) <= mid * 1.002),
                                      sum(float(x["px"]) * float(x["sz"]) for x in bids if float(x["px"]) >= mid * 0.998))}
            for s in SIZES:
                row[f"impact_{s}"] = max(impact(asks, mid, s), impact(bids, mid, s))
            acc[d["coin"]].append(row)
    rows = [r for v in acc.values() for r in v]
    df = pd.DataFrame(rows)
    return df.groupby(["coin", "window"]).median(numeric_only=True).reset_index().assign(
        n=df.groupby(["coin", "window"]).size().values)


def corwin_schultz(b):
    """Corwin & Schultz (2012) high-low spread estimator per bar pair; negative estimates set to 0."""
    h, l = np.log(b.h), np.log(b.l)
    beta_ = (h - l) ** 2 + (h.shift(-1) - l.shift(-1)) ** 2
    gamma = (np.maximum(h, h.shift(-1)) - np.minimum(l, l.shift(-1))) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta_) - np.sqrt(beta_)) / k - np.sqrt(gamma / k)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return s.clip(lower=0) * 1e4


def cs_by_window():
    rows = []
    for s in U:
        b = load_candles(s, "1m")
        if len(b) < 100:
            continue
        cs = corwin_schultz(b).dropna()
        w = [window(t.to_pydatetime()) for t in cs.index]
        g = pd.DataFrame({"cs": cs.values, "w": w}).groupby("w").cs.agg(["mean", "median", "size"])
        for win, r in g.iterrows():
            rows.append({"sym": s, "window": win, "cs_mean_bp": r["mean"], "cs_median_bp": r["median"], "bars": r["size"]})
    return pd.DataFrame(rows)


def funding():
    rows = []
    for s in U:
        p = ROOT / f"data/raw/hl/funding/xyz_{s}.json"
        if not p.exists():
            continue
        f = pd.DataFrame(json.load(open(p)))
        if f.empty:
            continue
        f["t"] = pd.to_datetime(f.time, unit="ms", utc=True)
        f["r"] = f.fundingRate.astype(float)
        last = f[f.t >= f.t.max() - pd.Timedelta(days=30)]
        rows.append({"sym": s, "hours": len(f), "first": f.t.min(), "mean_bp_h_30d": last.r.mean() * 1e4,
                     "mean_abs_bp_h_30d": last.r.abs().mean() * 1e4})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    lv = live(); lv.to_csv(ROOT / "data/N1_costs_live.csv", index=False)
    cs = cs_by_window(); cs.to_csv(ROOT / "data/N1_costs_cs.csv", index=False)
    fu = funding(); fu.to_csv(ROOT / "data/N1_funding_stats.csv", index=False)
    st = lv[lv.coin.str[4:].isin(U)]
    print(st.groupby("window")[["spread_bp", "impact_1000", "impact_10000", "impact_100000", "depth20_usd"]].median())
    print(cs.groupby("window")[["cs_mean_bp", "cs_median_bp"]].median())
    print(fu[["mean_bp_h_30d", "mean_abs_bp_h_30d"]].median())
