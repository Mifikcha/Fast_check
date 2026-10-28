"""H-M2 on the one free day of book data: orderlog sample type B (all deals + best quotes), 2024-10-01.

Type B rows without a deal id are either a new best level (price, size) or an incoming aggressive order;
an order is aggressive when it reaches the opposite best (buy >= ask, sell <= bid) and is skipped.
One day only: IC and economics are descriptive (no Newey-West, no share of days).
OBI/OFI, event targets and Spearman IC are the Stage 5 functions (microstructure_alpha_probe/src/stage5_signals.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .common import CLEAN, stage_module
from .sessions import window_of

TICKS = CLEAN / "orderlog_sample" / "20241001_fut_tick.csv"
DEALS = CLEAN / "orderlog_sample" / "20241001_fut_deal.csv"
DAY = "2024-10-01"


def _ms(moment: pd.Series) -> np.ndarray:
    """YYYYMMDDhhmmssfff (MSK) -> ms since epoch of the naive MSK clock (same clock as the minute grid)."""
    return pd.to_datetime(moment.astype("int64").astype(str), format="%Y%m%d%H%M%S%f").to_numpy().astype("int64") // 1_000_000


def read_ticks(symbols: list[str]) -> pd.DataFrame:
    parts = [c[c["#SYMBOL"].isin(symbols)] for c in pd.read_csv(TICKS, chunksize=2_000_000, dtype={"DEAL_ID": "string"})]
    t = pd.concat(parts, ignore_index=True)
    return t.assign(ms=_ms(t["MOMENT"]), deal=t["DEAL_ID"].notna())


def bbo(t: pd.DataFrame) -> pd.DataFrame:
    """Best bid/ask after every quote row of one symbol (file order), plus deals for the sanity check."""
    side, price, vol, ms, deal = (t["TYPE"].to_numpy(), t["PRICE"].to_numpy(float), t["VOLUME"].to_numpy(float),
                                  t["ms"].to_numpy(), t["deal"].to_numpy())
    bp = bs = ap = az = np.nan
    out, deals = [], []
    for i in range(len(t)):
        if deal[i]:
            deals.append((ms[i], price[i], bp, ap))
            continue
        if side[i] == "B":
            if ap == ap and price[i] >= ap:
                continue
            bp, bs = price[i], vol[i]
        else:
            if bp == bp and price[i] <= bp:
                continue
            ap, az = price[i], vol[i]
        out.append((ms[i], bp, bs, ap, az))
    q = pd.DataFrame(out, columns=["ms", "bid", "bid_sz", "ask", "ask_sz"]).drop_duplicates("ms", keep="last")
    d = pd.DataFrame(deals, columns=["ms", "price", "bid", "ask"])
    return q.reset_index(drop=True), d


def grid(q: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """1 s grid inside session windows: OBI L1, OFI L1 over 1 s / 5 s, buffered targets (Stage 5 conventions)."""
    s5 = stage_module("microstructure_alpha_probe", "stage5_signals")
    c = cfg["book"]
    ts = q["ms"].to_numpy()
    ok = (q["ask"] > q["bid"]).to_numpy() & q[["bid", "ask"]].notna().all(axis=1).to_numpy()
    mid = ((q["bid"] + q["ask"]) / 2).to_numpy()
    eb, ea = s5.level_ofi(q[["bid"]].to_numpy(), q[["bid_sz"]].to_numpy(), q[["ask"]].to_numpy(), q[["ask_sz"]].to_numpy(), ok)
    cum = np.cumsum((eb - ea)[:, 0])
    step = c["grid_step_ms"]
    t = np.arange(ts[0] // step * step + step, ts[-1], step)
    win = window_of(pd.to_datetime(t, unit="ms"), cfg["sessions_msk"])
    t, win = t[win >= 0], win[win >= 0]
    i = s5.last_index(ts, t)
    g = pd.DataFrame({"t": t, "win": win, "ok": ok[i] & (i >= 0), "spread": (q["ask"] - q["bid"]).to_numpy()[i],
                      "mid": mid[i], "obi_l1": ((q["bid_sz"] - q["ask_sz"]) / (q["bid_sz"] + q["ask_sz"])).to_numpy()[i]})
    for w in (1, 5):
        g[f"ofi_l1_{w}s"] = s5.window_sum(cum, ts, t, w * 1000)
    # end of the window a grid point belongs to, on its own calendar day
    day0 = (t // 86_400_000) * 86_400_000
    ends = np.array([int(b.split(":")[0]) * 3_600_000 + int(b.split(":")[1]) * 60_000 for _, b in cfg["sessions_msk"]])
    g["win_end"] = day0 + ends[win]
    chg = np.r_[True, np.diff(mid) != 0] & ok
    chg_ts, chg_mid = ts[chg], mid[chg]
    for b in c["buffers_ms"]:
        j = s5.last_index(ts, t + b)
        m0 = np.where(ok[j], mid[j], np.nan)
        for h in c["second_horizons"]:
            k = s5.last_index(ts, t + b + h * 1000)
            y = 1e4 * np.log(np.where(ok[k], mid[k], np.nan) / m0)
            g[f"y_b{b}_{h}s"] = np.where(t + b + h * 1000 < g["win_end"], y, np.nan)
        for e in c["event_horizons"]:
            y, _, end = s5.event_targets(chg_ts, chg_mid, t + b, m0, e)
            g[f"y_b{b}_{e}ev"] = np.where((end > 0) & (end < g["win_end"]), y, np.nan)
            g[f"end_b{b}_{e}ev"] = end
    return g[g["ok"]].reset_index(drop=True)


def ic_table(g: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    s5 = stage_module("microstructure_alpha_probe", "stage5_signals")
    rows = []
    for col in [c for c in g if c.startswith("y_b")]:
        _, b, h = col.split("_", 2)
        for f in ("obi_l1", "ofi_l1_1s", "ofi_l1_5s"):
            ic, n = s5.spearman(g[f].to_numpy(float), g[col].to_numpy(float), min_n=500)
            rows.append({"feature": f, "buffer_ms": int(b[1:]), "horizon": h, "ic": ic, "n": n})
    return pd.DataFrame(rows)


def signal_economics(g: pd.DataFrame, cfg: dict[str, Any], buffer_ms: int) -> pd.DataFrame:
    """Top-decile |OBI| signals, taken without overlap: mean signed mid move (bps) per trade, before costs.

    shortcut: the decile threshold comes from the same day (one day of data); a real test needs a causal threshold."""
    thr = np.nanquantile(np.abs(g["obi_l1"]), cfg["book"]["signal_quantile"])
    rows = []
    for col in [c for c in g if c.startswith(f"y_b{buffer_ms}_")]:
        h = col.split("_", 2)[2]
        sig = g[(np.abs(g["obi_l1"]) >= thr) & g[col].notna()]
        ends = sig[f"end_b{buffer_ms}_{h}"] if h.endswith("ev") else sig["t"] + buffer_ms + int(h[:-1]) * 1000
        taken, free_at = [], -1
        for t, o, y, e in zip(sig["t"], sig["obi_l1"], sig[col], ends):
            if t >= free_at:
                taken.append(np.sign(o) * y)
                free_at = e
        rows.append({"horizon": h, "buffer_ms": buffer_ms, "threshold": thr, "n_trades": len(taken),
                     "gross_bps": float(np.mean(taken)) if taken else np.nan,
                     "hit_rate": float(np.mean(np.array(taken) > 0)) if taken else np.nan})
    return pd.DataFrame(rows)


def run(cfg: dict[str, Any], fronts: dict[str, str]) -> dict[str, pd.DataFrame]:
    """fronts: instrument -> secid active on 2024-10-01."""
    ticks = read_ticks(list(fronts.values()))
    ic, econ, spreads, sanity = [], [], [], []
    for name, secid in fronts.items():
        t = ticks[ticks["#SYMBOL"] == secid]
        if t.empty:
            continue
        q, d = bbo(t)
        g = grid(q, cfg)
        ic.append(ic_table(g, cfg).assign(instrument=name, secid=secid))
        econ.append(signal_economics(g, cfg, cfg["book"]["criterion"]["buffer_ms"]).assign(instrument=name, secid=secid))
        inside = d.dropna()
        spreads.append({"instrument": name, "secid": secid, "grid_points": len(g),
                        "median_spread": float(g["spread"].median()), "mean_spread": float(g["spread"].mean()),
                        "median_mid": float(g["mid"].median()),
                        "median_bid_size": float(q["bid_sz"].median()), "median_ask_size": float(q["ask_sz"].median())})
        sanity.append({"instrument": name, "deals": len(d),
                       "deals_inside_quotes": float(((inside["price"] >= inside["bid"]) & (inside["price"] <= inside["ask"])).mean()),
                       "share_crossed_quotes": float((q["ask"] <= q["bid"]).mean())})
    return {"book_ic": pd.concat(ic, ignore_index=True), "book_econ": pd.concat(econ, ignore_index=True),
            "book_spread": pd.DataFrame(spreads), "book_sanity": pd.DataFrame(sanity)}
