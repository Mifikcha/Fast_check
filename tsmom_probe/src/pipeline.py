"""clean, quality, backtest-dev, open-holdout, backtest-holdout, report, verdict."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import backtest, bybit_local, clean, metrics, protocol
from .backtest import Spec
from .common import CLEAN, ROOT, log_attempt, now_utc, segment_of, sha256_file
from .costs import CostModel

H = pd.Timedelta(hours=1)


def _seg(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    return df["t"].map(lambda t: segment_of(t, cfg))


def _save(df: pd.DataFrame, run: Path, name: str) -> None:
    df.to_csv(run / name, index=False)


def load_exchange(cfg: dict[str, Any], exchange: str, until: pd.Timestamp | None) -> tuple[dict, backtest.Market]:
    data = clean.load(exchange)
    mark = pd.read_parquet(CLEAN / exchange / "mark_open_h.parquet") if exchange == "binance" else None
    if until is not None:
        data = clean.truncate(data, until)
        mark = None if mark is None else mark[mark.index < until]
    return data, backtest.Market(data, mark)


def segments_for(mode: str) -> list[str]:
    return ["dev"] if mode == "dev" else ["dev", "holdout", "all"]


def pick(w: pd.DataFrame, seg: str) -> pd.DataFrame:
    return w[w["seg"].isin(["dev", "holdout"])] if seg == "all" else w[w["seg"] == seg]


# --------------------------------------------------------------------------- backtest

def run_backtest(cfg: dict[str, Any], run: Path, mode: str) -> dict[str, Any]:
    """mode 'dev': data cut before the holdout; 'full': all weeks (only after open-holdout)."""
    until = pd.Timestamp(cfg["segments"]["embargo"][0], tz="UTC") + pd.Timedelta(days=1) + H if mode == "dev" else None
    end = cfg["segments"]["dev"][1] if mode == "dev" else cfg["segments"]["holdout"][1]
    cm = CostModel(cfg)
    lots, margin = bybit_local.lots_and_margin(cfg)
    sp = backtest.specs(cfg)
    out: dict[str, Any] = {"mode": mode, "utc": now_utc()}
    prev_dev = pd.read_csv(run / "weekly_T_binance_dev.csv") if mode == "full" and (run / "weekly_T_binance_dev.csv").exists() else None
    weekly: dict[tuple[str, str], pd.DataFrame] = {}
    pres = {}
    for ex in ("binance", "bybit"):
        data, mk = load_exchange(cfg, ex, until)
        start = cfg["segments"]["dev"][0] if ex == "binance" else cfg["bybit_period"][0]
        weeks = clean.mondays(cfg, start, end)
        uni = clean.universe(cfg, data, weeks)
        pre = backtest.precompute(cfg, data, uni)
        pre = {t: v for t, v in pre.items() if v["members"]}
        pres[ex] = (mk, pre)
        if ex == "binance":
            _save(pd.DataFrame([{"t": t, "n": len(m), "members": " ".join(m)} for t, m in uni.items()]), run, "universe_by_week.csv")
        for name, spec in sp.items():
            if ex == "bybit" and name not in ("T", "B1", "B2"):
                continue
            tot, rows = backtest.run(cfg, mk, pre, spec, cm, margin=margin)
            tot["seg"], rows["seg"] = _seg(tot, cfg), _seg(rows, cfg)
            tot = tot[tot["seg"].notna()]
            weekly[(name, ex)] = tot
            for seg in ("dev", "holdout"):
                if (tot["seg"] == seg).any():
                    _save(rows[rows["seg"] == seg], run, f"weekly_{name}_{ex}_{seg}_assets.csv")
                    _save(tot[tot["seg"] == seg], run, f"weekly_{name}_{ex}_{seg}.csv")
    mk, pre = pres["binance"]
    if prev_dev is not None:                   # the dev weeks must not depend on whether holdout data were loaded
        out["dev_reproduction_max_abs_diff"] = float(np.max(np.abs(prev_dev["r"].to_numpy() - pick(weekly[("T", "binance")], "dev")["r"].to_numpy())))
    # sensitivity (T, Binance)
    sens = {}
    for label, kw in {"base": {}, "cost_x2": {"cost_mult": 2.0}, "delay_24h": {"delay_h": 24},
                      "cost_x2_delay_24h": {"cost_mult": 2.0, "delay_h": 24}, "maker_no_spread": {"maker": True},
                      "mark_price": {"use_mark": True}}.items():
        tot, _ = backtest.run(cfg, mk, pre, sp["T"], cm, **kw)
        tot["seg"] = _seg(tot, cfg)
        sens[label] = tot[tot["seg"].notna()]
    rows = []
    for label, tot in sens.items():
        for seg in segments_for(mode):
            rows.append({"scenario": label, "seg": seg, **metrics.summary(pick(tot, seg), cfg)})
    _save(pd.DataFrame(rows), run, "cost_sensitivity.csv")
    # summaries with bootstrap CI
    rows = []
    for (name, ex), tot in weekly.items():
        for seg in segments_for(mode):
            w = pick(tot, seg)
            if len(w) < 10:
                continue
            lo, hi = metrics.boot_ci(w["r"].to_numpy(), cfg)
            rows.append({"variant": name, "exchange": ex, "seg": seg, **metrics.summary(w, cfg), "ci90_mean_lo": lo, "ci90_mean_hi": hi})
    summ = pd.DataFrame(rows)
    for seg in segments_for(mode):
        _save(summ[summ["seg"] == seg], run, f"summary_{seg}.csv")
    # Holm over diagnostics: H0 mean weekly return = 0
    for seg in segments_for(mode):
        h = summ[(summ["seg"] == seg) & summ["variant"].str.startswith("D") & (summ["exchange"] == "binance")][["variant", "mean_w", "nw_t"]].copy()
        h["p"] = metrics.p_two_sided(h["nw_t"])
        h["p_holm"] = metrics.holm(h["p"].to_numpy())
        _save(h, run, f"holm_{seg}.csv")
    # by year / regime / attribution
    yr, rg, at = [], [], []
    for (name, ex), tot in weekly.items():
        if name not in ("T", "B1", "B2"):
            continue
        w = pick(tot, "all") if mode != "dev" else pick(tot, "dev")
        for y, g in w.groupby(w["t"].dt.year):
            yr.append({"variant": name, "exchange": ex, "year": y, "weeks": len(g), "return": float(np.prod(1 + g["r"]) - 1),
                       "price": g["price"].sum(), "funding": g["funding"].sum(), "cost": g["cost"].sum()})
        for seg in segments_for(mode):
            w = pick(tot, seg)
            for reg, g in w.groupby(np.where(w["btc_26w"] > 0, "bull", "bear")):
                rg.append({"variant": name, "exchange": ex, "seg": seg, "regime": reg, "weeks": len(g), "mean_w": g["r"].mean(),
                           "apr": metrics.apr(g["r"]), "share_positive": float((g["r"] > 0).mean())})
            at.append({"variant": name, "exchange": ex, "seg": seg, **{f"{c}_pa": w[c].sum() / (len(w) / 52)
                                                                         for c in ("price", "funding", "fee", "spread", "impact", "r")}})
    _save(pd.DataFrame(yr), run, "by_year.csv")
    _save(pd.DataFrame(rg), run, "by_regime.csv")
    _save(pd.DataFrame(at), run, "attribution.csv")
    # alpha / beta vs B1, B2 (Binance)
    ab = []
    for seg in segments_for(mode):
        y = pick(weekly[("T", "binance")], seg).set_index("t")["r"]
        for b in ("B1", "B2"):
            x = pick(weekly[(b, "binance")], seg).set_index("t")["r"].reindex(y.index).fillna(0.0)
            ab.append({"seg": seg, "vs": b, **metrics.alpha_beta(y, x, cfg["metrics"]["nw_lag"])})
    _save(pd.DataFrame(ab), run, "alpha_beta.csv")
    # risk ladder at the reference capital
    rl = []
    for tv in cfg["capital"]["ladder_target_vol"]:
        tot, _ = backtest.run(cfg, mk, pre, sp["T"], cm, target_vol=tv, margin=margin)
        tot["seg"] = _seg(tot, cfg)
        for seg in segments_for(mode):
            w = pick(tot, seg)
            rl.append({"target_vol": tv, "seg": seg, **metrics.summary(w, cfg), **metrics.prob_dd(w["r"].to_numpy(), cfg),
                       **_margin_stats(w, cfg)})
    rl = pd.DataFrame(rl)
    for seg in segments_for(mode):
        _save(rl[rl["seg"] == seg], run, f"ladder_risk_{seg}.csv")
    if mode == "dev":
        rule = cfg["metrics"]["step_choice_rule"]
        d = rl[rl["seg"] == "dev"]
        ok = d[(d[f"p_dd_gt_{int(rule['dd_level'] * 100)}"] <= rule["max_prob_dd"]) & (-d["worst_week"] <= rule["max_worst_week"])]
        choice = {"rule": rule, "chosen_target_vol": float(ok.loc[ok[rule["maximize"]].idxmax(), "target_vol"]) if len(ok) else None,
                  "eligible": ok["target_vol"].tolist()}
        (run / "ladder_choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
        out["ladder_choice"] = choice
    # capital ladder
    cl = []
    for cap in cfg["capital"]["ladder_usd"]:
        for tv in cfg["capital"]["ladder_target_vol"]:
            tot, _ = backtest.run(cfg, mk, pre, sp["T"], cm, target_vol=tv, capital=cap, lots=lots, margin=margin)
            tot["seg"] = _seg(tot, cfg)
            for seg in segments_for(mode):
                w = pick(tot, seg)
                s = metrics.summary(w, cfg)
                cl.append({"capital": cap, "target_vol": tv, "seg": seg, "apr": s["apr"], "sharpe": s["sharpe"], "max_dd": s["max_dd"],
                           "worst_week": s["worst_week"], "realised_vol": s["vol"], "vol_ratio": s["vol"] / tv,
                           "share_weeks_lot_drop": float((w["lot_dropped"] > 0).mean()),
                           "share_targets_dropped": float(w["lot_dropped"].sum() / max(w["lot_targets"].sum(), 1)),
                           "mean_impact_bp": float(w["impact_bp_x_notional"].sum() / max(w["impact_notional"].sum(), 1e-9)),
                           "share_trades_extrapolated": float(w["extrap"].sum() / max((w["turnover"] > 0).sum(), 1)),
                           "cost_pa": s["fee_pa"] + s["spread_pa"] + s["impact_pa"], **_margin_stats(w, cfg)})
    cl = pd.DataFrame(cl)
    for seg in segments_for(mode):
        _save(cl[cl["seg"] == seg], run, f"ladder_capital_{seg}.csv")
    if mode == "full":
        out.update(full_only(cfg, run, weekly, sens, summ, mk, pre, cm, sp))
    out.update(gates(cfg, run, mode, weekly, sens, summ))
    (run / f"decisions_{mode}.json").write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    return out


def _margin_stats(w: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, float]:
    """Margin as a share of equity at the end of the week; flag when above capital / (1 + headroom)."""
    lim = 1 / (1 + cfg["capital"]["margin_headroom"])
    cross, pm = w["im_cross"] / (1 + w["r"]), w["im_pm"] / (1 + w["r"])
    return {"max_im_cross": float(cross.max()), "max_im_pm": float(pm.max()),
            "margin_flag_cross": bool(cross.max() > lim), "margin_flag_pm": bool(pm.max() > lim)}


def full_only(cfg, run, weekly, sens, summ, mk, pre, cm, sp) -> dict[str, Any]:
    out = {}
    # leave-one-out: three largest contributors over dev + holdout
    rows = pd.concat([pd.read_csv(run / f"weekly_T_binance_{s}_assets.csv") for s in ("dev", "holdout")])
    contrib = (rows["g"] + rows["f"] - rows["fee"] - rows["spread"] - rows["impact"]).groupby(rows["symbol"]).sum().sort_values(ascending=False)
    loo = []
    data, _ = load_exchange(cfg, "binance", None)
    for sym in contrib.index[: cfg["go"]["G3"]["loo_top"]]:
        # removing the symbol from the universe lets the next ranked one in (universe recomputed without it)
        uni = clean.universe(cfg, data, pd.DatetimeIndex(sorted(pre)), exclude=(sym,))
        p2 = {t: v for t, v in backtest.precompute(cfg, data, uni).items() if v["members"]}
        tot, _ = backtest.run(cfg, mk, p2, sp["T"], cm)
        tot["seg"] = _seg(tot, cfg)
        loo.append({"excluded": sym, "contribution": float(contrib[sym]),
                    **{f"apr_{s}": metrics.apr(pick(tot, s)["r"]) for s in ("dev", "holdout", "all")}})
    _save(pd.DataFrame(loo), run, "leave_one_out.csv")
    out["leave_one_out"] = loo
    _save(contrib.rename("contribution").reset_index(), run, "contribution_by_symbol.csv")
    return out


def gates(cfg, run, mode, weekly, sens, summ) -> dict[str, Any]:
    go = cfg["go"]
    s = summ[(summ["variant"] == "T") & (summ["exchange"] == "binance")].set_index("seg")
    res: dict[str, Any] = {}
    d = s.loc["dev"]
    res["G1"] = {"ci90_mean_lo": d["ci90_mean_lo"], "sharpe": d["sharpe"],
                 "pass": bool(d["ci90_mean_lo"] > 0 and d["sharpe"] >= go["G1"]["min_sharpe"])}
    t = weekly[("T", "binance")]
    seg_all = "dev" if mode == "dev" else "all"
    w = pick(t, seg_all)
    yrs = {int(y): float(np.prod(1 + g["r"]) - 1) for y, g in w.groupby(w["t"].dt.year) if y in go["G3"]["years"]}
    g3 = {"year_returns": yrs, "positive_years": sum(v > 0 for v in yrs.values()),
          "apr_ex_top10": s.loc[seg_all, "apr_ex_top10"], "max_dd": s.loc[seg_all, "max_dd"]}
    if mode == "dev":
        g3["note"] = "dev part only; full G3 after the holdout"
        res["G3_dev_part"] = g3
        return {"gates": res}
    loo = pd.read_csv(run / "leave_one_out.csv")
    g3["loo_apr_all"] = loo.set_index("excluded")["apr_all"].to_dict()
    g3["pass"] = bool(g3["positive_years"] >= go["G3"]["min_positive_years"] and g3["apr_ex_top10"] > 0
                      and (loo["apr_all"] > 0).all() and g3["max_dd"] <= go["G3"]["max_drawdown"])
    res["G3"] = g3
    st = pick(sens["cost_x2_delay_24h"], "holdout")
    res["G2"] = {"apr_holdout": s.loc["holdout", "apr"], "apr_holdout_cost_x2_delay_24h": metrics.apr(st["r"]),
                 "pass": bool(s.loc["holdout", "apr"] >= go["G2"]["min_apr"] and metrics.apr(st["r"]) >= go["G2"]["min_apr_stressed"])}
    by = weekly[("T", "bybit")]
    by = by[by["seg"].isin(["dev", "holdout"])]
    bn = weekly[("T", "binance")].set_index("t").loc[by["t"]]
    a_by, a_bn = metrics.apr(by["r"]), metrics.apr(bn["r"])
    ratio = a_by / a_bn if a_bn != 0 else np.nan
    res["G4"] = {"weeks": len(by), "first": str(by["t"].min())[:10], "last": str(by["t"].max())[:10], "apr_bybit": a_by,
                 "apr_binance_same_weeks": a_bn, "ratio": ratio,
                 "corr_weekly": float(np.corrcoef(by["r"], bn["r"])[0, 1]), "pass": bool(np.sign(a_by) == np.sign(a_bn) and ratio >= go["G4"]["min_ratio"])}
    ab = pd.read_csv(run / "alpha_beta.csv").set_index(["seg", "vs"])
    res["G5"] = {"alpha_pa_vs_B2": ab.loc[("all", "B2"), "alpha_pa"], "alpha_nw_t": ab.loc[("all", "B2"), "alpha_nw_t"],
                 "pass": bool(ab.loc[("all", "B2"), "alpha_pa"] > 0)}
    core = all(res[g]["pass"] for g in ("G1", "G2", "G3"))
    res["decision"] = ("GO" if core and res["G4"]["pass"] and res["G5"]["pass"] else
                       "CONDITIONAL" if core else "NO-GO")
    return {"gates": res}


# --------------------------------------------------------------------------- quality

def quality(cfg: dict[str, Any], run: Path) -> dict[str, Any]:
    from .quality import build
    return build(cfg, run)


def env(run: Path) -> None:
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (run / "env.txt").write_text(f"python {sys.version}\n{freeze}", encoding="utf-8")
    files = sorted(p for p in (ROOT / "src").glob("*.py")) + [ROOT / "scripts" / "run_t1.py", ROOT / "configs" / "stageT1_frozen.yaml"]
    man = {str(p.relative_to(ROOT)): sha256_file(p) for p in files}
    man.update({str(p.relative_to(ROOT)): sha256_file(p) for p in sorted((CLEAN).rglob("*.parquet"))})
    (run / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def dispatch(cmd: str, cfg: dict[str, Any], hashes: dict[str, str], run: Path, http) -> None:
    if cmd == "clean":
        res = clean.clean_all(cfg)
        print(res)
        log_attempt("clean", "Binance/Bybit panels", "all", json.dumps(res))
    elif cmd == "quality":
        res = quality(cfg, run)
        log_attempt("quality", "data quality T1", "all (coverage only, no P&L)", json.dumps(res, default=str))
    elif cmd == "backtest-dev":
        if protocol.holdout_open():
            raise SystemExit("holdout already open: use backtest-holdout")
        protocol.check_frozen(hashes)
        protocol.mark_pnl_started(hashes, "backtest-dev")
        env(run)
        res = run_backtest(cfg, run, "dev")
        print(json.dumps(res, indent=1, default=str))
        log_attempt("backtest-dev", "T, D1-D4, B1-B2, ladders; G1 and dev part of G3", "dev", json.dumps(res["gates"], default=str)[:300])
    elif cmd == "open-holdout":
        e = protocol.open_holdout(run, hashes)
        print(e)
        log_attempt("open-holdout", "one-time holdout opening", "holdout", json.dumps(e))
    elif cmd == "backtest-holdout":
        if not any(e["event"] == "open_holdout" and Path(e["run"]) == run for e in protocol.read_log(protocol.HOLDOUT_LOG)):
            raise SystemExit(f"holdout was not opened for {run}")
        protocol.check_frozen(hashes)
        env(run)
        res = run_backtest(cfg, run, "full")
        print(json.dumps(res["gates"], indent=1, default=str))
        log_attempt("backtest-holdout", "T, D1-D4, B1-B2, ladders, gates", "dev + holdout", res["gates"]["decision"])
    elif cmd in ("report", "verdict"):
        from . import report
        getattr(report, cmd)(cfg, run)
        log_attempt(cmd, "report from tables", str(run), "written")
    else:
        raise SystemExit(f"unknown command {cmd}")
