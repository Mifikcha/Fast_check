"""run_v1.py commands after download: freeze, clean, quality, bybit-spreads, backtest-dev, open-holdout, backtest-holdout,
open-reserve, side-checks, report, verdict. Every computing command writes into one run folder runs/stageV1/<UTC>/."""

from __future__ import annotations

import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import backtest as bt
from . import metrics as mt
from . import protocol
from .common import CLEAN, ROOT, RUNS, log_attempt, now_utc, sha256_file


def latest_run() -> Path:
    runs = sorted(p for p in RUNS.glob("*") if (p / "stageV1_manifest.json").exists())
    if not runs:
        raise SystemExit("no backtest run yet: run backtest-dev first")
    return runs[-1]


def new_run() -> Path:
    run = RUNS / now_utc().replace(":", "").replace("-", "").replace("+0000", "Z")
    run.mkdir(parents=True, exist_ok=False)
    return run


def markets(cfg: dict[str, Any]) -> dict[str, bt.Market]:
    return {a: bt.Market(a, cfg) for a in cfg["assets"]}


# --------------------------------------------------------------------------- quality (no P&L, no IV-RV)

def quality(cfg: dict[str, Any], hashes: dict[str, str]) -> Path:
    from .report import quality_report
    run = new_run()
    mk = markets(cfg)
    days = pd.date_range(cfg["segments"]["dev"][0], cfg["segments"]["reserve"][1], freq="7D", tz="UTC")
    rows, fits, atm30 = [], [], []
    for a, m in mk.items():
        tr = pd.read_parquet(CLEAN / "deribit" / f"trades_{a}.parquet")
        meta = json.loads((CLEAN / "deribit" / f"trades_{a}.meta.json").read_text())
        rows.append({"asset": a, "trades": len(tr), "duplicates_dropped": meta["duplicates_dropped"],
                     "iv_le_0": int((tr["iv"] <= 0).sum()), "iv_gt_500": int((tr["iv"] > 500).sum()),
                     "block_share": float(tr["block"].mean())})
        dv = pd.read_parquet(CLEAN / "deribit" / f"dvol_{a}.parquet").set_index("ts")["close"]
        for d in days:
            e = bt.entry(m, d)
            n_win = len(m.window(e["expiry"], e["t"], cfg["smile"]["entry_window_min"]))
            fits.append({"asset": a, "friday": d, "year": d.year, "status": e["status"], "n_window": n_win,
                         "smile_mode": e.get("smile_mode"), "rmse_pts": e.get("smile_rmse"), "delta_s": np.nan, "delta_l": np.nan,
                         "K_s": e.get("K_s"), "K_l": e.get("K_l"), "F": e.get("F")})
            if e.get("K_s") is not None and e.get("K_l") is not None:
                fits[-1].update(delta_s=float(e["smile"].delta(e["K_s"], False)), delta_l=float(e["smile"].delta(e["K_l"], False)))
            # ATM IV at 30 days: total variance interpolated across expiries traded in the entry window
            t = e["t"]
            pts = []
            for E in m.by_exp:
                if t + pd.Timedelta(days=3) < E < t + pd.Timedelta(days=120):
                    s = m.smile_at(E, t)
                    if s is not None and s.coef is not None:
                        pts.append((s.T, float(s.sigma(s.F)) ** 2 * s.T))
            pts.sort()
            T30 = 30 / 365
            lo = [p for p in pts if p[0] <= T30]
            hi = [p for p in pts if p[0] >= T30]
            if lo and hi:
                (t1, w1), (t2, w2) = lo[-1], hi[0]
                w = w1 if t2 == t1 else w1 + (w2 - w1) * (T30 - t1) / (t2 - t1)
                atm30.append({"asset": a, "friday": d, "atm30": np.sqrt(w / T30) * 100,
                              "dvol": dv.get(t - pd.Timedelta(hours=1), np.nan)})
        # Deribit delivery vs Bybit index at 08:00
        idx = pd.read_parquet(CLEAN / "kline" / "index" / f"{cfg['assets'][a]['perp']}.parquet", columns=["ts", "close"])
        idx["ts"] = idx["ts"] + pd.Timedelta(minutes=1)
        dl = m.delivery.rename("delivery").to_frame().join(idx.set_index("ts")["close"].rename("bybit_index"), how="inner")
        dl["rel_diff"] = dl["delivery"] / dl["bybit_index"] - 1
        rows[-1].update(delivery_vs_bybit_median_abs_bp=float(dl["rel_diff"].abs().median() * 1e4),
                        delivery_vs_bybit_max_abs_bp=float(dl["rel_diff"].abs().max() * 1e4))
        for s in cfg["data"]["kline_series"]:
            k = pd.read_parquet(CLEAN / "kline" / s / f"{cfg['assets'][a]['perp']}.parquet", columns=["ts", "open", "close"])
            full = pd.date_range(pd.Timestamp(cfg["data"]["start"], tz="UTC"), pd.Timestamp(cfg["data"]["end"], tz="UTC"),
                                 freq="1min", inclusive="left")
            rows[-1][f"kline_{s}_missing_min"] = int(len(full.difference(pd.DatetimeIndex(k["ts"]))))
            rows[-1][f"kline_{s}_jumps_gt_5pct"] = int((np.log(k["close"]).diff().abs() > 0.05).sum())
    q = pd.DataFrame(rows)
    f = pd.DataFrame(fits)
    a30 = pd.DataFrame(atm30)
    q.to_csv(run / "data_quality_V1.csv", index=False)
    f.to_csv(run / "smile_fit_quality.csv", index=False)
    a30.to_csv(run / "dvol_vs_atm30.csv", index=False)
    quality_report(run, q, f, a30, mk, cfg)
    log_attempt("quality", "coverage, duplicates, smile RMSE, ATM30 vs DVOL, delivery vs index", "all periods (no P&L)", str(run))
    return run


# --------------------------------------------------------------------------- backtests

def descriptive(mk: dict[str, bt.Market], entries: dict, days: pd.DatetimeIndex, cfg: dict[str, Any]) -> pd.DataFrame:
    from .clean import five_min_index, realized
    rows = []
    for a, m in mk.items():
        px = five_min_index(cfg["assets"][a]["perp"])
        dv = pd.read_parquet(CLEAN / "deribit" / f"dvol_{a}.parquet").set_index("ts")["close"]
        t = days.normalize() + pd.Timedelta(hours=8)
        rv7, rv30 = realized(px, t, 7), realized(px, t, 30)
        for d, tt in zip(days, t):
            e = entries[(a, d)]
            iv7 = e.get("atm_iv", np.nan) if e["status"] in ("ok", "no_strike", "no_delivery") else np.nan
            iv30 = dv.get(tt - pd.Timedelta(hours=1), np.nan) / 100
            rows.append({"asset": a, "friday": d, "year": d.year, "iv7": iv7, "rv7": rv7[tt], "iv30": iv30, "rv30": rv30[tt],
                         "vrp7_vol": iv7 - rv7[tt], "vrp7_var": iv7 ** 2 - rv7[tt] ** 2,
                         "vrp30_vol": iv30 - rv30[tt], "vrp30_var": iv30 ** 2 - rv30[tt] ** 2})
    return pd.DataFrame(rows)


def load_measured(run: Path) -> tuple[dict | None, dict | None]:
    p = run / "bybit_measured.json"
    if not p.exists():
        return None, None
    js = json.loads(p.read_text())
    depth = {(c, l, int(k)): v for c, l, k, v in js["depth"]}
    return {c: {float(k): v for k, v in b.items()} for c, b in js["hs"].items()}, depth     # JSON keys are strings


def ladders(units: dict, days: pd.DatetimeIndex, cfg: dict[str, Any], depth: dict | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cap = cfg["capital"]
    risk, capital = [], []
    for C in cap["ladder_usd"]:
        for B in cap["ladder_steps"]:
            res = [bt.size(units[d], C, B, cfg, depth) if units[d] else None for d in days]
            r = np.array([x["ret"] if x else 0.0 for x in res])
            traded = [x for x in res if x]
            s = mt.summary(pd.Series(r), cfg)
            row = {"capital": C, "step": B, **{k: s[k] for k in ("apr", "mean_log_growth_w", "sharpe", "max_dd", "worst_week", "worst_4w")},
                   "risk_mean": np.mean([x["risk"] for x in traded]) if traded else 0, "risk_max": max([x["risk"] for x in traded], default=0),
                   "share_margin_cross_infeasible": np.mean([x["margin_cross_infeasible"] for x in traded]) if traded else np.nan,
                   "share_margin_infeasible": np.mean([x["margin_infeasible"] for x in traded]) if traded else np.nan,
                   "margin_cross_mean": np.mean([x["margin_cross"] for x in traded]) if traded else np.nan,
                   "margin_cross_max": max([x["margin_cross"] for x in traded], default=np.nan),
                   "margin_pm_mean": np.mean([x["margin_pm"] for x in traded]) if traded else np.nan,
                   "margin_pm_max": max([x["margin_pm"] for x in traded], default=np.nan),
                   "book_extra_cost_mean_usd": np.mean([x["book_extra_cost"] for x in traded]) if traded else 0}
            for a in cfg["assets"]:
                qs = [x["q"].get(a) for x in traded if a in x["q"]]
                row[f"{a}_below_min_lot_share"] = float(np.mean([q == 0 for q in qs])) if qs else 1.0
                row[f"{a}_q_median"] = float(np.median(qs)) if qs else 0.0
                if depth:
                    for leg in ("s", "l"):
                        for k in (1, 2, 3):
                            dd = depth.get((a, leg, k))
                            row[f"{a}_{leg}_q_over_depth_{k}x"] = row[f"{a}_q_median"] / dd if dd else np.nan
            capital.append(row)
            if C == cap["reference"]:
                pdd = mt.prob_dd(r, cfg)
                big = int((r <= -cfg["metrics"]["big_loss_frac_of_step"] * B).sum())
                risk.append({**row, **pdd, "weeks_loss_ge_80pct_step": big})
    return pd.DataFrame(risk), pd.DataFrame(capital)


def choose_step(lr: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    rule = cfg["metrics"]["step_choice_rule"]
    col = f"p_dd_gt_{int(rule['dd_level'] * 100)}"
    ok = lr[lr[col] <= rule["max_prob_dd"]]
    pick = ok.loc[ok[rule["maximize"]].idxmax()] if len(ok) else None
    return {"rule": rule, "candidates": lr[["step", rule["maximize"], col]].to_dict("records"),
            "chosen_step": float(pick["step"]) if pick is not None else None,
            "note": None if pick is not None else "no step satisfies the drawdown constraint on dev"}


def backtest(cfg: dict[str, Any], hashes: dict[str, str], segment: str, run: Path | None) -> Path:
    if segment == "dev":
        protocol.mark_pnl_started(hashes, "backtest-dev")
        run = run or new_run()
        if MEASURE.exists():
            shutil.copytree(MEASURE, run, dirs_exist_ok=True)
    else:
        protocol.check_frozen(hashes)
        if not protocol.holdout_open():
            raise SystemExit("holdout is closed: run open-holdout first")
        run = run or latest_run()
    hs_meas, depth = load_measured(run)
    mk = markets(cfg)
    days = bt.fridays(cfg, segment)
    entries = bt.run_entries(mk, days)
    names = ["base", "hs_x1.5", "hs_x2", "maker"] + (["measured", "measured_x1.5"] if hs_meas else [])
    summ, attr, sens = [], [], []
    for name in names:
        cy = bt.cycles(mk, entries, days, bt.scenario(name, hs_meas), cfg)
        if name == "base":
            for v, df in cy.items():
                df.to_csv(run / f"cycles_{v}_{segment}.csv", index=False)
            p = cy["P"]
            for v in ("V1", "V2", "V3"):
                for a in cfg["assets"]:
                    x = cy[v][cy[v]["asset"] == a]
                    s = mt.summary(x["ret"], cfg, skipped=int((x["status"] != "ok").sum()))
                    lo, hi = mt.boot_ci(x["ret"].dropna().to_numpy(), cfg) if s["n"] > 10 else (np.nan, np.nan)
                    summ.append({"variant": f"{v}-{a}", "segment": segment, **s, "mean_ci90_lo": lo, "mean_ci90_hi": hi})
            s = mt.summary(p["ret"], cfg, skipped=int((p["assets"] == "").sum()))
            lo, hi = mt.boot_ci(p["ret"].to_numpy(), cfg)
            summ.append({"variant": "P", "segment": segment, **s, "mean_ci90_lo": lo, "mean_ci90_hi": hi,
                         "share_margin_infeasible": float(p.get("margin_infeasible", pd.Series(dtype=bool)).fillna(False).mean()),
                         "share_margin_cross_infeasible": float(p.get("margin_cross_infeasible", pd.Series(dtype=bool)).fillna(False).mean())})
            # IV terciles at entry (cut points of this segment)
            ok = p[p["assets"] != ""].copy()
            ok["iv_tercile"] = pd.qcut(ok["atm_iv_mean"], 3, labels=["low", "mid", "high"])
            for tname, g in ok.groupby("iv_tercile", observed=True):
                summ.append({"variant": f"P|iv_{tname}", "segment": segment, **mt.summary(g["ret"], cfg)})
            # attribution
            for a in cfg["assets"]:
                cols = [f"{a}_{k}" for k in ("premium_fair", "spread_cost", "payoff", "fees", "delivery", "pnl")]
                if cols[0] in p:
                    attr.append({"variant": "P", "asset": a, "segment": segment, **{c.split("_", 1)[1]: p[c].sum() / cfg["capital"]["reference"] for c in cols}})
            for v in ("V1", "V2"):
                for a in cfg["assets"]:
                    x = cy[v][(cy[v]["asset"] == a) & (cy[v]["status"] == "ok")]
                    if len(x):
                        attr.append({"variant": v, "asset": a, "segment": segment, **{k: (x[k] / x["capital"]).sum() for k in
                                     ("premium_fair", "spread_cost", "payoff", "fees", "delivery", "hedge_price", "hedge_cost", "hedge_funding", "pnl")}})
            # ladders and descriptive premium
            units = bt.unit_table(mk, entries, days, bt.scenario("base"))
            lr, lc = ladders(units, days, cfg, depth)
            lr.to_csv(run / f"ladder_risk_{segment}.csv", index=False)
            lc.to_csv(run / f"ladder_capital_{segment}.csv", index=False)
            if segment == "dev":
                (run / "ladder_choice.json").write_text(json.dumps(choose_step(lr, cfg), indent=1, default=float), encoding="utf-8")
            descriptive(mk, entries, days, cfg).to_csv(run / f"vrp_descriptive_{segment}.csv", index=False)
        s = mt.summary(cy["P"]["ret"], cfg)
        sens.append({"segment": segment, "scenario": name, "apr": s["apr"], "mean_w": s["mean_w"], "nw_t": s["nw_t"], "max_dd": s["max_dd"]})
    pd.DataFrame(summ).to_csv(run / f"summary_{segment}.csv", index=False)
    pd.DataFrame(attr).to_csv(run / f"pnl_attribution_{segment}.csv", index=False)
    pd.DataFrame(sens).to_csv(run / f"cost_sensitivity_{segment}.csv", index=False)
    with (run / f"entries_{segment}.pkl").open("wb") as fh:          # for figures (smiles); not an input of any decision
        pickle.dump({k: {kk: vv for kk, vv in e.items() if kk != "smile"} for k, e in entries.items()}, fh)
    manifest(run, cfg, hashes)
    log_attempt(f"backtest-{segment}", "P, V1-V3 base + cost scenarios + ladders", segment, str(run))
    return run


def manifest(run: Path, cfg: dict[str, Any], hashes: dict[str, str]) -> None:
    inputs = sorted(p for p in CLEAN.rglob("*.parquet") if "bybit_book" not in p.parts) + sorted((CLEAN / "bybit_book").glob("*.parquet"))
    m = {"utc": now_utc(), **hashes, "code_sha256": protocol.code_sha256(),
         "inputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs},
         "holdout_open": protocol.holdout_open(), "freeze": protocol.read_log(protocol.FREEZE_LOG)[-1:]}
    (run / "stageV1_manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    env = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (run / "env.txt").write_text(env, encoding="utf-8")


# --------------------------------------------------------------------------- Bybit archive measurements

MEASURE = CLEAN / "bybit_measure"          # Bybit archive measurements: an input of the backtest, copied into each run


def bybit_spreads(cfg: dict[str, Any]) -> Path:
    from . import bybit_spreads as bs
    run = MEASURE
    run.mkdir(parents=True, exist_ok=True)
    res = bs.measure(cfg)
    sp = res["spreads"]
    bs.spread_table(sp).to_csv(run / "bybit_spreads.csv", index=False)
    res["availability"].to_csv(run / "bybit_availability.csv", index=False)
    if len(res["iv"]):
        res["iv"].assign(diff=res["iv"]["iv_bybit"] - res["iv"]["iv_deribit"]).to_csv(run / "bybit_vs_deribit_iv.csv", index=False)
    dm = bs.depth_medians(res["depth"])
    pd.DataFrame([{"coin": c, "leg": l, "k": k, "median_contracts": v} for (c, l, k), v in dm.items()]).to_csv(run / "bybit_depth.csv", index=False)
    par = res["parity"]
    if len(par):
        par.groupby("coin").agg(samples=("violation", "size"), violation_share=("violation", "mean"),
                                median_edge_when_violated=("edge_usd", lambda x: x[x > 0].median())).reset_index().to_csv(run / "side_parity_violations.csv", index=False)
    hs = bs.measured_hs(sp, cfg)
    js = {"hs": hs, "depth": [[c, l, k, v] for (c, l, k), v in dm.items()], "days": sorted(set(sp["day"])) if len(sp) else [],
          "utc": now_utc()}
    (run / "bybit_measured.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    try:
        bs.term_structure(cfg).to_csv(run / "side_term_structure.csv", index=False)
    except Exception as exc:
        (run / "side_term_structure.error.txt").write_text(repr(exc), encoding="utf-8")
    log_attempt("bybit-spreads", "archive half-spreads, depth, IV vs Deribit, parity; term structure", "archive days", f"{hs} -> {run}")
    return run


# --------------------------------------------------------------------------- dispatch

def dispatch(cmd: str, cfg: dict[str, Any], hashes: dict[str, str], args) -> None:
    if cmd == "freeze":
        print(json.dumps(protocol.freeze(hashes), indent=1))
        log_attempt("freeze", "config + code hashes", "-", hashes["section_sha256"])
    elif cmd == "clean":
        from .clean import clean_all
        clean_all(cfg)
        log_attempt("clean", "raw -> parquet", "all", "done")
    elif cmd == "quality":
        print(quality(cfg, hashes))
    elif cmd == "bybit-spreads":
        print(bybit_spreads(cfg))
    elif cmd == "backtest-dev":
        print(backtest(cfg, hashes, "dev", args.run))
    elif cmd == "open-holdout":
        run = args.run or latest_run()
        print(json.dumps(protocol.open_holdout(run, hashes), indent=1))
        log_attempt("open-holdout", "control A opened", "holdout", str(run))
    elif cmd == "backtest-holdout":
        print(backtest(cfg, hashes, "holdout", args.run))
    elif cmd == "open-reserve":
        protocol.open_reserve()
    elif cmd in ("report", "verdict"):
        from .report import build
        print(build(args.run or latest_run(), cfg))
    else:
        raise SystemExit(f"unknown command {cmd}")
