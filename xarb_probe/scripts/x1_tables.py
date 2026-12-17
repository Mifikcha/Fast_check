"""Report tables for dev: section 6 metrics by hypothesis, capacity ladder, concentration, one-leg cost, USDT rate.
Run from xarb_probe/: python scripts/x1_tables.py <dev run dir>. Writes reports/x1_*.csv."""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xarb import analyze as A, common as C  # noqa: E402
from xarb.day import coins_all  # noqa: E402

KEY = ["coin", "x", "y"]


def episodes(job: tuple) -> pd.DataFrame:
    cfg, day, coin, el = job
    e = A.read(day, "episodes", coin)
    if e.empty:
        return e
    e = A.cell_of(e).merge(el[el.coin == coin], on=["x", "y"])       # eligible cells only: all episodes do not fit in memory
    closed = cfg["ha"]["closed_withdrawal_min"] * 60_000 / A.DT
    v = np.minimum(e.qmax, 1.5 * cfg["model"]["cap_ref"]) * e.gmax / 1e4
    return pd.DataFrame({"day": pd.Categorical([day] * len(e), C.days(cfg, "dev")), "hyp": e.hyp.astype("category"), "access": e.access,
                         "v": v.astype("float32"), "closed": e.k1 - e.k0 >= closed})


def one_leg(job: tuple) -> dict | None:
    """Share of decisions with unequal fills and their cost, for one cell at its realistic variant at measured latency."""
    cfg, row = job
    th = float(row.real_var.split("_")[1])
    fr = []
    for day in C.days(cfg, "dev"):
        d = A.read(day, "decisions", row.coin)
        if d.empty:
            continue
        d = A.cell_of(d)
        d = d[(d.x == row.x) & (d.y == row.y) & (d.theta == th)]
        if len(d):
            fr.append(A.realistic_trades(cfg, d, row.coin, "Lm"))
    if not fr:
        return None
    t = pd.concat(fr)
    one = t.leg_bp != 0
    return {"coin": row.coin, "x": row.x, "y": row.y, "hyp": row.hyp, "access": row.access, "decisions": len(t), "filled": float((t.fill > 0).mean()),
            "one_leg": float(one.mean()), "leg_bp_mean": float(t.leg_bp[one].mean()) if one.any() else 0.0, "bp_mean": float(t.bp[t.fill > 0].mean())}


def main() -> None:
    run = Path(sys.argv[1])
    cfg, _ = C.check_frozen()
    cells = pd.read_csv(C.DERIVED / "cells_dev.csv", low_memory=False)
    cs = pd.read_csv(run / "cell_summary_dev.csv")
    el = cs[cs.eligible & cs.hyp.isin(["A1", "A2", "A3", "C1"])]
    scopes = {"accessible": el[el.access], "all": el}
    Ls = cfg["ha"]["L_ms"]
    m, ladder = [], []
    caps = cfg["model"]["capital"]
    for sc, d in scopes.items():
        for h, g in d.groupby("hyp"):
            m.append({"hyp": h, "scope": sc, "cells": len(g), "frac_pos": g.frac_pos.median(), "ep_day": g.ep_day.median(), "dur_med": g.dur_med.median(),
                      "dur_p90": g.dur_p90.median(), "gap_med": g.gap_med.median(), "alive_meas": g.alive_meas.median(),
                      **{f"alive_{L}": g[f"alive_{L}"].median() for L in Ls}, "oracle_med": g.oracle.median(), "oracle_max": g.oracle.max(),
                      "real_med": g.real.median(), "real_pos": int((g.real > 0).sum())})
            b = g[g.oracle.notna()].iloc[0]                      # best oracle cell, kept in the variant dev chose, along the ladder
            cc = cells.merge(pd.DataFrame([b[KEY]]), on=KEY)
            _, ol, of = b.oracle_var.rsplit("_", 2)[0], *b.oracle_var.rsplit("_", 2)[1:]
            th, _, _, rl, rf = b.real_var.split("_")[1:]
            for cap in caps:
                ladder.append({"hyp": h, "scope": sc, "cell": f"{b.coin} {b.x}~{b.y}", "cap": cap, "oracle": A.annual(cc, f"or_{cap}_{ol}_{of}", cap).iloc[0],
                               "oracle_no_closed": A.annual(cc, f"orx_{cap}_{ol}_{of}", cap).iloc[0], "real": A.annual(cc, f"re_{th}_Lm_{cap}_{rl}_{rf}", cap).iloc[0]})
    pd.DataFrame(m).to_csv(C.REPORTS / "x1_metrics_dev.csv", index=False)
    pd.DataFrame(ladder).to_csv(C.REPORTS / "x1_ladder_dev.csv", index=False)

    if not (C.REPORTS / "x1_concentration_dev.csv").exists():      # slow step, kept across reruns
        jobs = [(cfg, d, c, el[KEY + ["hyp", "access"]]) for d in C.days(cfg, "dev") for c in coins_all(cfg)]
        with ProcessPoolExecutor(3) as ex:
            ep = pd.concat([r for r in ex.map(episodes, jobs) if len(r)], ignore_index=True)
        conc = []
        for sc in scopes:
            for h, g in (ep[ep.access] if sc == "accessible" else ep).groupby("hyp", observed=True):
                v = g.v.sort_values(ascending=False)
                byday = g.groupby("day", observed=True).v.sum().sort_values(ascending=False)
                conc.append({"hyp": h, "scope": sc, "episodes": len(g), "top1pct_ep": v.head(max(1, len(v) // 100)).sum() / v.sum(), "top3_days": byday.head(3).sum() / byday.sum(),
                             "closed_ep": g.closed.mean(), "closed_value": g.v[g.closed].sum() / g.v.sum()})
        pd.DataFrame(conc).to_csv(C.REPORTS / "x1_concentration_dev.csv", index=False)

    ch = pd.read_csv(C.REPORTS / "holdout_choice.csv").drop_duplicates(KEY)
    top = el[el.oracle.notna() & el.real_var.notna()].sort_values("oracle", ascending=False).groupby(["hyp", "access"]).head(1)
    cells_ = pd.concat([top, el.merge(ch[KEY], on=KEY)]).drop_duplicates(KEY)
    legs = [o for _, r in cells_.iterrows() if (o := one_leg((cfg, r)))]       # one process: decision files are large
    pd.DataFrame(legs).to_csv(C.REPORTS / "x1_one_leg_dev.csv", index=False)

    usd = {v for v, s in zip(*[pd.read_csv(C.ROOT / cfg["symbols_table"])[k] for k in ("venue", "symbol")]) if v in ("hyperliquid", "lighter") or s.endswith(("USD", "USDC"))}
    r = [pd.read_csv(C.DERIVED / d / "cex1s_rate.csv.gz").usd_per_usdt for d in C.days(cfg, "dev") if (C.DERIVED / d / "cex1s_rate.csv.gz").exists()]
    dev = (pd.concat(r).dropna() - 1) * 1e4
    mixed = el.x.isin(usd) ^ el.y.isin(usd)
    pd.DataFrame([{"rate_days": len(r), "dev_bp_med": dev.abs().median(), "dev_bp_p99": dev.abs().quantile(.99), "dev_bp_max": dev.abs().max(),
                   "oracle_med_mixed_quote": el.oracle[mixed].median(), "oracle_med_same_quote": el.oracle[~mixed].median(), "cells_mixed": int(mixed.sum()), "cells_same": int((~mixed).sum())}]).to_csv(C.REPORTS / "x1_stablecoin_dev.csv", index=False)


if __name__ == "__main__":
    main()
