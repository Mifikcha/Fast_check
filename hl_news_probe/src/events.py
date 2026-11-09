"""Build E1 (quarterly results) events. Selection uses only document type and time — never price moves.

Denominator: Nasdaq earnings-calendar dates for universe tickers. t0: earliest timestamp among free IR sources
(Q4 GetPressReleaseList, IR RSS) whose results headline is within +-1 day of the calendar date.
Market filters (listing age, 30d notional ADV) use daily bars strictly before t0's UTC date.
"""
import glob, json, re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd

from core import CFG, ET, ROOT, load_candles, passes_filter, window

RAW = ROOT / "data/raw"
INC = re.compile(CFG["events"]["E1"]["headline_regex"])
EXC = re.compile(CFG["events"]["E1"]["headline_exclude"])
LO, HI = pd.Timestamp("2025-10-13", tz="UTC"), pd.Timestamp("2026-12-15", tz="UTC")


def calendar(universe):
    rows = []
    for f in sorted(glob.glob(str(RAW / "nasdaq_cal/*.json"))):
        d = json.load(open(f, encoding="utf-8")).get("data") or {}
        for r in d.get("rows") or []:
            if r["symbol"] in universe:
                rows.append((r["symbol"], Path(f).stem, r.get("time", ""), r.get("fiscalQuarterEnding", "")))
    return pd.DataFrame(rows, columns=["sym", "cal_date", "cal_time", "fq"]).drop_duplicates(["sym", "cal_date"])


def releases():
    out = []
    for f in glob.glob(str(RAW / "q4/*.json")):
        sym = Path(f).stem.rsplit("_", 1)[0]
        for r in json.load(open(f, encoding="utf-8"))["GetPressReleaseListResult"]:
            t = datetime.strptime(r["PressReleaseDate"], "%m/%d/%Y %H:%M:%S").replace(tzinfo=ET)
            out.append((sym, t.astimezone(timezone.utc), r["Headline"], "q4"))
    for f in glob.glob(str(RAW / "rss/*.xml")):
        sym, b = Path(f).stem, open(f, "rb").read().decode("utf-8", "replace")
        for it in re.findall(r"<item>(.*?)</item>", b, re.S):
            ti, pd_ = re.search(r"<title>(.*?)</title>", it, re.S), re.search(r"<pubDate>(.*?)</pubDate>", it)
            if ti and pd_:
                title = re.sub(r"<!\[CDATA\[|\]\]>", "", ti.group(1)).strip()
                out.append((sym, parsedate_to_datetime(pd_.group(1).strip()).astimezone(timezone.utc), title, "rss"))
    r = pd.DataFrame(out, columns=["sym", "t", "headline", "src"])
    r = r[r.headline.str.contains(INC) & ~r.headline.str.contains(EXC)]
    return r.sort_values("t").drop_duplicates(["sym", "t", "src"])


def build(price_seed=None):
    universe = set(open(ROOT / "data/ref/universe_stocks.txt").read().split())
    cal, rel = calendar(universe), releases()
    ev = []
    for _, c in cal.iterrows():
        day = pd.Timestamp(c.cal_date, tz=ET)
        m = rel[(rel.sym == c.sym) & ((rel.t.dt.tz_convert(ET).dt.normalize() - day).abs() <= pd.Timedelta(days=1))]
        t0 = m.t.min() if len(m) else pd.NaT
        ev.append({"sym": c.sym, "cal_date": c.cal_date, "fq": c.fq, "t0": t0,
                   "t0_sources": ";".join(f"{s}@{t.isoformat()}" for s, t in zip(m.src, m.t)),
                   "headline": m.headline.iloc[0] if len(m) else ""})
    ev = pd.DataFrame(ev)
    ev = ev[(pd.to_datetime(ev.cal_date).dt.tz_localize("UTC") >= LO) & (pd.to_datetime(ev.cal_date).dt.tz_localize("UTC") <= HI)]
    ev["window"] = [window(t.to_pydatetime()) if pd.notna(t) else "" for t in ev.t0]
    ref = [t if pd.notna(t) else pd.Timestamp(d, tz="UTC") for t, d in zip(ev.t0, ev.cal_date)]
    ev["sample"] = ["dev" if r <= pd.Timestamp("2026-06-30 23:59", tz="UTC") else
                    "holdout" if r <= pd.Timestamp("2026-11-09 03:44", tz="UTC") else "future" for r in ref]
    # market filters: notional volume of daily bars before t0 (price_seed permutes closes: event list must not change)
    keep, adv = [], []
    for s, r in zip(ev.sym, ref):
        d = load_candles(s, "1d")
        if price_seed is not None and len(d):
            d = d.assign(c=np.random.default_rng(price_seed).permutation(d.c.values))
        ok, a = passes_filter(d, r)
        keep.append(ok); adv.append(a)
    ev["passes_filter"], ev["adv30_usd"] = keep, adv
    return ev.sort_values(["cal_date", "sym"]).reset_index(drop=True)


if __name__ == "__main__":
    ev = build()
    ev.to_csv(ROOT / "data/N1_events_E1.csv", index=False)
    f = ev[ev.passes_filter]
    print(len(ev), "calendar events;", len(f), "pass filters")
    print(pd.crosstab(f["sample"], f.window.replace("", "no_t0")))
    print("t0 coverage after filters:", f.groupby("sample").t0.apply(lambda s: round(s.notna().mean(), 3)).to_dict())
