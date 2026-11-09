"""Timestamp diagnostic (jump vs t0) and power / MDE (sigma of r_rest from dev only, no means, no signs).

Free data only: 1h bars exist from 2026-04-14, 15m from 2026-09-17, 1m from 2026-11-05. Dev sigma therefore uses
the 1h proxy P(t) = close of the 1h bar containing t (config: power.sigma_proxy_if_no_minute_data).
"""
import json
import numpy as np
import pandas as pd

from core import CFG, ROOT, beta, load_candles, mde, n_needed, next_open, price_at

OUT = ROOT / "reports"
ev = pd.read_csv(ROOT / "data/N1_events_E1.csv", parse_dates=["t0"])
ev = ev[ev.passes_filter].copy()
TAU = pd.Timedelta(seconds=CFG["model"]["tau_main_s"])
BAR = {"1m": pd.Timedelta(minutes=1), "15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1)}
cache = {}


def bars(sym, iv):
    if (sym, iv) not in cache:
        cache[sym, iv] = load_candles(sym, iv)
    return cache[sym, iv]


# ---------- 1. timestamp diagnostic: first |ret| > 4 sigma bar around t0 (all samples, diagnostic only)
rows = []
for _, e in ev[ev.t0.notna()].iterrows():
    for iv in ("1m", "15m", "1h"):
        b = bars(e.sym, iv)
        if len(b) and b.index[0] <= e.t0 - pd.Timedelta(days=3):
            break
    else:
        rows.append({"sym": e.sym, "t0": e.t0, "window": e.window, "iv": "", "jump_min": np.nan}); continue
    r = np.log(b.c).diff()
    sig = r[(r.index < e.t0.floor(BAR[iv])) & (r.index >= e.t0 - pd.Timedelta(days=30))].std()
    half = max(pd.Timedelta(minutes=30), BAR[iv])
    w = r[(r.index >= (e.t0 - half).floor(BAR[iv])) & (r.index <= e.t0 + half)]
    j = w[w.abs() > 4 * sig]
    jm = (j.index[0] - e.t0.floor(BAR[iv])) / pd.Timedelta(minutes=1) if len(j) else np.nan
    # wider look (diagnostic of time-zone errors): biggest |ret| bar within t0-4h..t0+4h
    ww = r[(r.index >= e.t0 - pd.Timedelta(hours=4)) & (r.index <= e.t0 + pd.Timedelta(hours=4))]
    big = (ww.abs().idxmax() - e.t0.floor(BAR[iv])) / pd.Timedelta(minutes=1) if len(ww.dropna()) else np.nan
    rows.append({"sym": e.sym, "t0": e.t0, "window": e.window, "sample": e["sample"], "iv": iv,
                 "jump_min": jm, "biggest_bar_min_pm4h": big, "sigma_bar": sig})
ts = pd.DataFrame(rows)
ts.to_csv(ROOT / "data/N1_timestamp_check.csv", index=False)

# ---------- 2. sigma of market-adjusted r_rest, dev only, 1h proxy
fac = bars("XYZ100", "1h")
dev = ev[(ev["sample"] == "dev") & ev.t0.notna() & ev.window.isin(["W1", "W2", "W3", "W4"])]
rr = []
for _, e in dev.iterrows():
    b = bars(e.sym, "1h")
    t_in, t_out = e.t0 + TAU, pd.Timestamp(next_open(e.t0.to_pydatetime())) + pd.Timedelta(minutes=5)
    p_in, p_out, f_in, f_out = price_at(b, t_in), price_at(b, t_out), price_at(fac, t_in), price_at(fac, t_out)
    bt = beta(b, fac, e.t0)
    if np.isnan([p_in, p_out, f_in, f_out, bt]).any():
        continue
    rr.append({"sym": e.sym, "t0": e.t0, "window": e.window, "beta": bt,
               "r_rest_adj": np.log(p_out / p_in) - bt * np.log(f_out / f_in)})
rr = pd.DataFrame(rr)
rr[["sym", "t0", "window", "beta"]].to_csv(ROOT / "data/N1_dev_sigma_events.csv", index=False)  # no returns stored
sig_all = float(rr.r_rest_adj.std(ddof=1)) if len(rr) > 1 else np.nan
sig_w = rr.groupby("window").r_rest_adj.agg(lambda s: s.std(ddof=1) if len(s) > 2 else np.nan).to_dict()
json.dump({"n_dev_sigma": len(rr), "sigma_all": sig_all, "sigma_by_window": sig_w,
           "n_by_window": rr.window.value_counts().to_dict()},
          open(ROOT / "logs/N1/power_inputs.json", "w"), indent=1, default=float)
print(ts.groupby("iv").jump_min.describe())
print("dev sigma events:", len(rr), "sigma_all", sig_all, sig_w)
