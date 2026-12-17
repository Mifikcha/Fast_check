"""Stage X1 analysis on processed days: cell metrics, oracle and realistic rule with inventories, H-B tables, C1/C2.

A cell is (coin, venue x, venue y) with x < y; both trade directions belong to it. Hypothesis: C1 if a DEX is in it,
else A1 spot-spot, A2 perp-perp, A3 spot-perp. Accessible: both venues accessible (H-B: the traded lagger accessible).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from .core import simulate
from .day import coins_all, fees_bp

DT = 10.0


def hyp(cfg: dict, x: str, y: str) -> str:
    vx, vy = cfg["venues"][x], cfg["venues"][y]
    if vx.get("dex") or vy.get("dex"):
        return "C1"
    return {("spot", "spot"): "A1", ("perp", "perp"): "A2"}.get((vx["kind"], vy["kind"]), "A3")


def read(day: str, name: str, coin: str) -> pd.DataFrame:
    p = C.DERIVED / day / f"{name}_{coin}.csv.gz"
    try:
        return pd.read_csv(p)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def cell_of(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["x"] = np.where(df.a < df.b, df.a, df.b)
    df["y"] = np.where(df.a < df.b, df.b, df.a)
    df["side"] = (df.a != df.x).astype(int)          # 0: buy x / sell y
    return df


def transfer_cfg(cfg: dict, coin: str) -> dict:
    m = cfg["model"]
    return {"usdt_cost": m["usdt_cost"], "usdt_ms": m["usdt_min"] * 60_000, "coin_cost_frac": m["coin_cost_frac"],
            "coin_min": m["coin_min"], "coin_ms": (m["btc_transit_min"] if coin == "BTC" else m["coin_transit_min"]) * 60_000,
            "trigger": m["trigger"]}


def realistic_trades(cfg: dict, d: pd.DataFrame, coin: str, L: str, cost_mult: float = 1.0) -> pd.DataFrame:
    """Decision -> both legs as IOC at the decision prices, seen L later; unmatched share closed at market another L later."""
    fa = d.a.map(lambda v: fees_bp(cfg, v, coin)) * cost_mult
    fb = d.b.map(lambda v: fees_bp(cfg, v, coin)) * cost_mult
    q0 = d.q0.clip(lower=1e-9)
    okA = d[f"askA_{L}"] <= d.ask0
    okB = d[f"bidB_{L}"] >= d.bid0
    fillA = np.where(okA, np.minimum(1.0, d[f"aszA_{L}"] / q0), 0.0)
    fillB = np.where(okB, np.minimum(1.0, d[f"bszB_{L}"] / q0), 0.0)
    fill = np.nan_to_num(np.minimum(fillA, fillB))
    bp = ((d[f"bidB_{L}"] - d[f"askA_{L}"]) / d.mid0 * 1e4 - fa - fb).where(fill > 0, 0.0)
    legA = (d[f"bidA2_{L}"] - d[f"askA_{L}"]) / d.mid0 * 1e4 - 2 * fa            # bought on A, nobody to sell to on B
    legB = (d[f"bidB_{L}"] - d[f"askB2_{L}"]) / d.mid0 * 1e4 - 2 * fb            # sold on B, A leg missed
    leg = np.where(fillA > fillB, legA, np.where(fillB > fillA, legB, 0.0))
    return d.assign(fill=fill, bp=np.nan_to_num(bp), leg_bp=np.nan_to_num(leg))


def sim_cell(cfg: dict, coin: str, x: str, y: str, tr: pd.DataFrame, cap: float, lev: float, transfers: bool,
             real: bool) -> dict:
    kinds = (cfg["venues"][x]["kind"], cfg["venues"][y]["kind"])
    tr = tr.sort_values("k0")
    t = {"t": tr.k0.to_numpy() * DT, "side": tr.side.to_numpy(), "qmax": (tr.q0 if real else tr.qmax).to_numpy(),
         "bp": (tr.bp if real else tr.gmax).to_numpy()}
    if real:
        t["fill"], t["leg_bp"] = tr.fill.to_numpy(), tr.leg_bp.to_numpy()
    tf = transfer_cfg(cfg, coin) if transfers and kinds == ("spot", "spot") else None
    return simulate(t, cap, kinds, lev, tf, cfg["model"]["funding_bp_8h"])


def variants(cfg: dict, x: str, y: str) -> list[tuple[float, bool]]:
    """(leverage, transfers) pairs that differ for this cell: leverage only with a perp leg, transfers only spot-spot."""
    kinds = {cfg["venues"][x]["kind"], cfg["venues"][y]["kind"]}
    levs = cfg["model"]["leverage"] if "perp" in kinds else [1]
    return [(l, t) for l in levs for t in ((True, False) if kinds == {"spot"} else (True,))]


def day_cells(cfg: dict, day: str, coin: str) -> list[dict]:
    """Per cell-day: descriptive metrics, oracle and realistic results over the capital ladder and model variants."""
    ep, dec, pr = read(day, "episodes", coin), read(day, "decisions", coin), read(day, "pairs", coin)
    if pr.empty:
        return []
    pr = cell_of(pr).groupby(["x", "y"], as_index=False).n_valid.max()
    ep = cell_of(ep) if not ep.empty else ep
    dec = cell_of(dec) if not dec.empty else dec
    m, Lgrid = cfg["model"], cfg["ha"]["L_ms"]
    capref = m["cap_ref"]
    closed = cfg["ha"]["closed_withdrawal_min"] * 60_000 / DT
    out = []
    for r in pr.itertuples():
        if r.n_valid <= 0:
            continue
        row = {"day": day, "coin": coin, "x": r.x, "y": r.y, "hyp": hyp(cfg, r.x, r.y),
               "access": cfg["venues"][r.x]["accessible"] and cfg["venues"][r.y]["accessible"], "valid_h": r.n_valid * DT / 3.6e6}
        e = ep[(ep.x == r.x) & (ep.y == r.y)] if not ep.empty else ep
        n = len(e)
        row["n_ep"] = n
        if n == 0:
            out.append(row)
            continue
        dur = (e.k1 - e.k0) * DT
        lm = max(cfg["venues"][r.x]["latency_ms"], cfg["venues"][r.y]["latency_ms"])
        row.update(frac_pos=dur.sum() / DT / r.n_valid, dur_med=dur.median(), dur_p90=dur.quantile(0.9), gap_med=e.gmax.median(),
                   n_closed=int((e.k1 - e.k0 >= closed).sum()), alive_meas=float((dur >= lm).mean()),
                   **{f"alive_{L}": float((dur >= L).mean()) for L in Lgrid})
        ub = (np.minimum(e.qmax, 1.5 * capref) * e.gmax / 1e4).sum()       # no-inventory bound: inventories only cut it
        row["ub_ref"] = ub
        if ub * 365 / capref < cfg["criteria"]["screen_frac"] * cfg["criteria"]["c2_ceiling"]:
            out.append(row)
            continue
        eo = e[e.k1 - e.k0 < closed]
        var = variants(cfg, r.x, r.y)
        for cap in m["capital"]:
            for lev, tf in var:
                o = sim_cell(cfg, coin, r.x, r.y, e, cap, lev, tf, False)
                o2 = sim_cell(cfg, coin, r.x, r.y, eo, cap, lev, tf, False)
                tag = f"{cap}_{lev}_{int(tf)}"
                row[f"or_{tag}"], row[f"orx_{tag}"] = o["pnl"], o2["pnl"]
        if dec.empty:
            out.append(row)
            continue
        dd = dec[(dec.x == r.x) & (dec.y == r.y)]
        for th in cfg["ha"]["thetas"]:
            dth = dd[dd.theta == th]
            if dth.empty:
                continue
            for L in ["Lm"] + [f"L{x}" for x in Lgrid]:
                tr = realistic_trades(cfg, dth, coin, L)
                for cap in m["capital"] if L == "Lm" else [capref]:
                    for lev, tf in var:
                        o = sim_cell(cfg, coin, r.x, r.y, tr, cap, lev, tf, True)
                        tag = f"{th}_{L}_{cap}_{lev}_{int(tf)}"
                        row[f"re_{tag}"], row[f"leg_{tag}"] = o["pnl"], o["legc"]
                if L == "Lm":
                    o = sim_cell(cfg, coin, r.x, r.y, realistic_trades(cfg, dth, coin, L, cfg["ha"]["cost_mult"]),
                                 capref, 1, True, True)
                    row[f"re15_{th}_{capref}"] = o["pnl"]
                    o = sim_cell(cfg, coin, r.x, r.y, tr[tr.k1 - tr.k0 < closed], capref, 1, True, True)
                    row[f"rex_{th}_{capref}"] = o["pnl"]
        out.append(row)
    return out


def cell_table(cfg: dict, days: list[str], cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_csv(cache)
    jobs = [(d, c) for d in days if (C.DERIVED / d / "DONE").exists() for c in coins_all(cfg)]
    with ProcessPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(day_cells, [cfg] * len(jobs), *zip(*jobs)) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def annual(df: pd.DataFrame, col: str, cap: float) -> pd.Series:
    """Mean daily P&L over the cell's days with data (missing simulated value = no trade = 0) x 365 / capital."""
    g = df.assign(v=df.get(col, pd.Series(0.0, index=df.index)).fillna(0.0)).groupby(["coin", "x", "y"])
    return g.v.mean() * 365 / cap


def block_ci(daily: pd.Series, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Bootstrap of days (each day is a separate free day, so block = 1 day)."""
    v = daily.to_numpy()
    if len(v) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return tuple(np.quantile(b, [0.025, 0.975]))


def nw_t(x: np.ndarray, lags: int = 1) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(s / n) if s > 0 else np.nan


def holm(p: pd.Series) -> pd.Series:
    o = p.sort_values()
    m = len(o)
    adj = np.maximum.accumulate((m - np.arange(m)) * o.to_numpy())
    return pd.Series(np.minimum(adj, 1), index=o.index).reindex(p.index)


def hb_table(cfg: dict, days: list[str]) -> pd.DataFrame:
    rows = []
    for d in days:
        for c in cfg["hb"]["coins"]:
            h = read(d, "hb", c)
            if not h.empty:
                rows.append(h.assign(day=d, coin=c))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def c1_table(cfg: dict, days: list[str]) -> pd.DataFrame:
    rows = []
    for d in days:
        p = C.DERIVED / d / "venues_qa.csv"
        if not p.exists():
            continue
        q = pd.read_csv(p)
        q = q[q.status == "ok"]
        per = q.groupby("coin").venue.nunique()
        rows.append({"day": d, "venues": q.venue.nunique(), "symbols_2plus": int((per >= 2).sum())})
    t = pd.DataFrame(rows)
    k = cfg["criteria"]
    t["ok"] = (t.venues >= k["c1_venues"]) & (t.symbols_2plus >= k["c1_symbols"])
    return t


def variant_annual(cells: pd.DataFrame, cols: list[str], cap: float) -> pd.DataFrame:
    """Annual return per cell and variant; NaN for a variant the cell never ran (else its 0 would beat real losses)."""
    ann = pd.DataFrame({c: annual(cells, c, cap) for c in cols})
    return ann.where(cells.groupby(["coin", "x", "y"])[cols].count() > 0)


def cell_summary(cfg: dict, cells: pd.DataFrame) -> pd.DataFrame:
    """One row per cell: descriptive means and annual returns (oracle best variant, realistic best theta) at cap_ref."""
    m, k = cfg["model"], cfg["criteria"]
    cap = m["cap_ref"]
    key = ["coin", "x", "y"]
    g = cells.groupby(key)
    out = g.agg(hyp=("hyp", "first"), access=("access", "first"), days=("day", "nunique"), ep_day=("n_ep", "mean"),
                frac_pos=("frac_pos", "mean"), dur_med=("dur_med", "median"), dur_p90=("dur_p90", "median"),
                gap_med=("gap_med", "median"), alive_meas=("alive_meas", "mean"), closed_day=("n_closed", "mean"))
    out["ub"] = annual(cells, "ub_ref", cap)
    orc = [c for c in cells if c.startswith(f"or_{cap}_")]
    ann = variant_annual(cells, orc, cap)
    out["oracle"] = ann.max(axis=1) if orc else np.nan
    out["oracle_var"] = ann.dropna(how="all").idxmax(axis=1) if orc else ""
    out["simulated"] = cells.groupby(key)[orc[0]].apply(lambda v: v.notna().any()) if orc else False
    rec = [c for c in cells if c.startswith("re_") and f"_Lm_{cap}_" in c]
    ra = variant_annual(cells, rec, cap)
    out["real"] = ra.max(axis=1) if rec else np.nan
    out["real_var"] = ra.dropna(how="all").idxmax(axis=1) if rec else ""
    for L in cfg["ha"]["L_ms"]:
        out[f"alive_{L}"] = g[f"alive_{L}"].mean() if f"alive_{L}" in cells else np.nan
    out = out.reset_index()
    out["eligible"] = out.days >= k["min_cell_days"]
    return out.sort_values("oracle", ascending=False, na_position="last")


def c2_rows(cfg: dict, cs: pd.DataFrame) -> pd.DataFrame:
    k = cfg["criteria"]
    rows = []
    for h in ["A1", "A2", "A3", "C1"]:
        for scope in ("accessible", "all"):
            s = cs[(cs.hyp == h) & cs.eligible & (cs.access if scope == "accessible" else True)]
            if s.empty:
                rows.append({"hyp": h, "scope": scope, "cells": 0})
                continue
            val = s.oracle.fillna(s.ub * 0)           # not simulated: below the screen, counts as < threshold
            b = s.loc[val.idxmax()]
            both = s[(val >= k["c2_ceiling"]) & (s.alive_meas >= k["c2_alive"])]
            rows.append({"hyp": h, "scope": scope, "cells": len(s), "best": f"{b.coin} {b.x}~{b.y}", "oracle": b.oracle,
                         "ub_max": s.ub.max(), "alive_meas": b.alive_meas, "real": b.real,
                         "c2_best": bool(b.oracle >= k["c2_ceiling"] and b.alive_meas >= k["c2_alive"]),
                         "c2_any": len(both) > 0})
    return pd.DataFrame(rows)


def hb_summary(cfg: dict, days: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hb = hb_table(cfg, days)
    cap = cfg["model"]["cap_ref"]
    key = ["coin", "leader", "lagger", "k", "h", "L"]
    hb["mean_bp"] = hb.s1 / hb.n.where(hb.n > 0)
    g = hb.groupby(key)
    t = g.agg(days=("day", "nunique"), trades_day=("n", "mean"), mean_bp=("s1", "sum"), n=("n", "sum"),
              usd_day=(f"usd_{cap}", "mean")).reset_index()
    t["mean_bp"] = t.mean_bp / t.n.where(t.n > 0)
    t["annual"] = t.usd_day * 365 / cap
    t["t_nw"] = g.mean_bp.apply(lambda v: nw_t(v.to_numpy())).to_numpy()
    t["access"] = t.lagger.map(lambda v: cfg["venues"][v]["accessible"])
    ic = []
    for d in days:
        for c in cfg["hb"]["coins"]:
            x = read(d, "ic", c)
            if not x.empty:
                ic.append(x.groupby(["leader", "lagger", "h"], as_index=False).ic.mean().assign(day=d, coin=c))
    ic = pd.concat(ic, ignore_index=True) if ic else pd.DataFrame()
    if not ic.empty:
        ic = ic.groupby(["coin", "leader", "lagger", "h"]).ic.agg(ic_mean="mean", days="count",
                                                                  t_nw=lambda v: nw_t(v.to_numpy())).reset_index()
    hy = []
    for d in days:
        for c in cfg["hb"]["coins"]:
            x = read(d, "hy", c)
            if not x.empty:
                hy.append(x.assign(day=d, coin=c))
    hy = pd.concat(hy, ignore_index=True) if hy else pd.DataFrame()
    if not hy.empty:
        hy = hy.groupby(["coin", "x", "y", "lag_ms"])["corr"].mean().reset_index()
    return t, ic, hy


def analyze(cfg: dict, h: str, segment: str) -> None:
    if segment not in ("dev", "ceiling"):
        raise SystemExit("dev or ceiling here; the holdout is evaluated only after the one-time opening")
    run = C.ROOT / "runs" / "stageX1" / pd.Timestamp.now("UTC").strftime("%Y%m%dT%H%M%SZ")
    run.mkdir(parents=True)
    (run / "config_hash.txt").write_text(h, encoding="utf-8")
    days = C.days(cfg, segment)
    cells = cell_table(cfg, days, C.DERIVED / f"cells_{segment}.csv")
    cells.to_csv(run / f"cells_{segment}.csv", index=False)
    cs = cell_summary(cfg, cells)
    cs.to_csv(run / f"cell_summary_{segment}.csv", index=False)
    c1 = c1_table(cfg, days)
    c1.to_csv(run / f"c1_{segment}.csv", index=False)
    c2 = c2_rows(cfg, cs)
    c2.to_csv(run / f"c2_{segment}.csv", index=False)
    cells.assign(year=cells.day.str[:4]).groupby("year").apply(
        lambda y: cell_summary(cfg, y).assign(year=y.name)).to_csv(run / f"cells_by_year_{segment}.csv", index=False)
    if segment == "dev":
        t, ic, hy = hb_summary(cfg, days)
        t.to_csv(run / "hb_rule.csv", index=False)
        ic.to_csv(run / "hb_ic.csv", index=False)
        hy.to_csv(run / "hb_hy.csv", index=False)
    print(run)
    print("C1 days ok:", int(c1.ok.sum()), "of", len(c1))
    print(c2.to_string())
    C.log_attempt("analyze", f"{segment} tables", segment, f"{run.name}, config {h[:12]}")


def choose_holdout(cfg: dict, cs: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """The one variant per hypothesis and scope, by dev only: the top cells among those passing C2, realistic > 0, distinct pairs."""
    k = cfg["criteria"]
    ok = cs[cs.eligible & (cs.oracle >= k["c2_ceiling"]) & (cs.alive_meas >= k["c2_alive"]) & (cs.real > 0)].sort_values("real", ascending=False)
    rows = []
    for name, hs in (("H-A", ["A1", "A2", "A3"]), ("H-C1", ["C1"])):
        for scope in ("accessible", "all"):
            s = ok[ok.hyp.isin(hs) & (ok.access if scope == "accessible" else True)]
            rows.append(s.drop_duplicates(["x", "y"]).head(top).assign(group=name, scope=scope))
    return pd.concat(rows, ignore_index=True)[["group", "scope", "coin", "x", "y", "hyp", "oracle", "alive_meas", "real", "real_var"]]


def holdout_cell(cfg: dict, day: str, coin: str, x: str, y: str, var: str) -> dict | None:
    """Chosen variant on one holdout day: return at each capital, costs x1.5, without closed-withdrawal episodes. No screen."""
    _, th, L, _, lev, tf = var.split("_")
    dec = read(day, "decisions", coin)
    if read(day, "pairs", coin).empty:
        return None
    pr = cell_of(read(day, "pairs", coin))
    pr = pr[(pr.x == x) & (pr.y == y) & (pr.n_valid > 0)]
    if pr.empty:
        return None
    row = {"day": day, "coin": coin, "x": x, "y": y, "valid_h": pr.n_valid.max() * DT / 3.6e6}
    dd = cell_of(dec) if not dec.empty else dec
    dd = dd[(dd.x == x) & (dd.y == y) & (dd.theta == float(th))] if not dec.empty else dd
    caps = cfg["model"]["capital"]
    capref = cfg["model"]["cap_ref"]
    for c in caps:
        row[f"re_{c}"] = 0.0
    row.update(trades=0, legs=0, leg_usd=0.0, re15=0.0, rex=0.0)
    if dd.empty:
        return row
    run = lambda tr, cap: sim_cell(cfg, coin, x, y, tr, cap, float(lev), bool(int(tf)), True)
    tr = realistic_trades(cfg, dd, coin, L)
    for c in caps:
        o = run(tr, c)
        row[f"re_{c}"] = o["pnl"]
        if c == capref:
            row.update(trades=o["n"], legs=o["legn"], leg_usd=o["legc"])
    closed = cfg["ha"]["closed_withdrawal_min"] * 60_000 / DT
    row["re15"] = run(realistic_trades(cfg, dd, coin, L, cfg["ha"]["cost_mult"]), capref)["pnl"]
    row["rex"] = run(tr[tr.k1 - tr.k0 < closed], capref)["pnl"]
    return row


def holdout_c3(cfg: dict, res: pd.DataFrame, choice: pd.DataFrame) -> pd.DataFrame:
    """C3 and C4 per hypothesis and scope. The chosen cells share capital equally; days = all holdout days the cell has data."""
    k, caps, capref = cfg["criteria"], cfg["model"]["capital"], cfg["model"]["cap_ref"]
    rows = []
    for (g, sc), ch in choice.groupby(["group", "scope"]):
        r = res.merge(ch[["coin", "x", "y"]], on=["coin", "x", "y"])
        if r.empty:
            rows.append({"group": g, "scope": sc, "cells": len(ch), "days": 0, "pass": False})
            continue
        cell = r.groupby(["coin", "x", "y"])
        ann = lambda col, c: float((cell[col].mean() * 365 / c).mean())
        daily = r.groupby("day")[f"re_{capref}"].mean()
        wo3 = float((daily.sum() - daily.nlargest(3).sum()) / max(len(daily) - 3, 1) * 365 / capref)
        ret = ann(f"re_{capref}", capref)
        pos = int((cell[f"re_{capref}"].mean() > 0).sum())
        row = {"group": g, "scope": sc, "cells": len(ch), "days": r.day.nunique(), "ret": ret, "ret15": ann("re15", capref),
               "wo_top3": wo3, "wo_closed": ann("rex", capref), "pairs_pos": pos, "trades_day": float(r.trades.mean()),
               "leg_usd_day": float(r.leg_usd.mean()), **{f"ret_{c}": ann(f"re_{c}", c) for c in caps}}
        row["c3"] = ret >= k["c3_return"] and row["ret15"] > 0 and wo3 > 0 and row["wo_closed"] > 0 and pos >= 2
        row["c4"] = row[f"ret_{capref}"] >= k["c3_return"]
        row["pass"] = row["c3"] and row["c4"]
        rows.append(row)
    return pd.DataFrame(rows)
