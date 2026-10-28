"""Stage M2 CLI: freeze -> dev (all cells, Holm, candidates, best, ladders) -> open-holdout (once, only with a candidate).

    ..\\.venv\\Scripts\\python.exe scripts\\run_m2.py freeze --reason "..."
    ..\\.venv\\Scripts\\python.exe scripts\\run_m2.py dev
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import m2_eval as ev, protocol  # noqa: E402
from src.common import LOGS, REPO, HoldoutLocked, load_config, log_attempt, now_utc, sha256_file  # noqa: E402
from src.iss import load  # noqa: E402
from src.m2_signals import cells, load_config_m2, panel  # noqa: E402

RUNS = ROOT / "runs" / "stageM2"
FREEZE_LOG, HOLDOUT_LOG, PNL_STARTED = LOGS / "freeze_M2.jsonl", LOGS / "holdout_M2.jsonl", LOGS / "pnl_started_M2.json"
CODE_FILES = tuple(f"src/{n}.py" for n in ("common", "protocol", "iss", "sessions", "ceiling", "m2_signals", "m2_eval")) + ("scripts/run_m2.py",)


def code() -> str:
    return protocol.code_sha256(files=CODE_FILES)


def check(hashes):
    return protocol.check_frozen(hashes, log=FREEZE_LOG, code=code())


def rusfar(days) -> float:
    r = load("rates.parquet").set_index("date")["RUSFAR"].dropna()
    return float(r[(r.index >= pd.Timestamp(days[0])) & (r.index <= pd.Timestamp(days[1]))].mean())


def evaluate_all(cfg, cfg_m1, days, start, directions=None):
    """All cells on `days` (panel loaded from `start` so the daily windows have history). Returns (table, daily, cells)."""
    names = cfg["data"]["instruments"]
    if pd.Timestamp(days[1]) >= pd.Timestamp(cfg["periods"]["reserve_start"]):
        raise HoldoutLocked("the reserve is not read in M2")
    p = panel(names, cfg_m1["sessions_msk"], start, days[1])
    costs, inst = ev.inputs(cfg)
    rf = rusfar(days)
    reg = {n: ev.regimes(p, n, cfg_m1) for n in names}
    rows, daily, cs = [], {}, cells(p, cfg)
    for c in cs:
        key = f"{c['hyp']}|{c['target']}|{c['h']}"
        d = 1.0 if directions is None else directions.get(key, 1.0)
        row, r = ev.evaluate(p, c, cfg, costs, inst, days, rf, reg[c["legs"][0][0]], d)
        if c["hyp"] == "S5" and directions is None and np.isfinite(row["ic_mean"]) and row["ic_mean"] < 0:
            row, r = ev.evaluate(p, c, cfg, costs, inst, days, rf, reg[c["legs"][0][0]], -1.0)   # sign fixed on dev
        rows.append({"cell": key, **row})
        daily[key] = r
        print(key, f"t={row['ic_t']:.2f} net={row['net_bps']:.2f}bps ann={row.get('ann_pct', np.nan):.1f}%", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(daily), (p, cs, costs, inst)


def plots(run: Path, t: pd.DataFrame, title: str) -> list[str]:
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    pal = {"S1": "#2a78d6", "S2": "#eb6834", "S3": "#1baf7a", "S4": "#eda100", "S5": "#e87ba4"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for hyp, part in t.groupby("hyp"):
        axes[0].scatter(part["ic_t"], part["net_bps"], s=18 + part["h"] / 2, color=pal[hyp], label=hyp, alpha=0.85)
        axes[1].scatter(part["p_star"].clip(upper=1.2), part["accuracy"], s=18 + part["h"] / 2, color=pal[hyp], label=hyp, alpha=0.85)
    axes[0].axvline(3, color=muted, ls="--", lw=1), axes[0].axhline(0, color=muted, lw=1)
    lim = [0.45, 1.2]
    axes[1].plot(lim, [l + 0.01 for l in lim], color=muted, ls="--", lw=1)
    for ax, (tt, xl, yl) in zip(axes, [(f"{title}: t IC против чистого на сделку", "t (Ньюи–Уэст по дням)", "чистый, б.п."),
                                        (f"{title}: точность против нужной p*", "p* (обрезано на 1,2)", "доля угаданных")]):
        ax.set_title(tt, loc="left", fontsize=11, color=ink), ax.set_xlabel(xl, color=muted), ax.set_ylabel(yl, color=muted)
        ax.grid(True, color=grid, lw=0.8), ax.set_axisbelow(True), ax.legend(frameon=False, fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    name = f"plot_{title.lower()}_cells.png"
    fig.savefig(run / name, dpi=140), plt.close(fig)
    return [name]


def manifest(run: Path, hashes, frozen, figs):
    m = {"utc": now_utc(), "run": run.name, "freeze": frozen, "config": hashes, "code_sha256": code(),
         "git": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
         "python": platform.python_version(), "plots": figs, "m1_inputs": {f: sha256_file(ROOT / cfgm2["data"]["m1_run"] / f)
                                                                          for f in ("cost_model.csv", "instruments.csv")},
         "files": {p.name: sha256_file(p) for p in sorted(run.glob("*.csv")) + sorted(run.glob("*.json")) if p.name != "manifest.json"}}
    (run / "manifest.json").write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")


def ladders(run, cfg, cfg_m1, sel_key, r_dev, t_row, ctx, prefix):
    p, cs, costs, inst = ctx
    cell = next(c for c in cs if f"{c['hyp']}|{c['target']}|{c['h']}" == sel_key)
    step, steps = ev.choose_step(r_dev, cfg)
    steps.to_csv(run / f"{prefix}risk_steps.csv", index=False)
    rates = load("rates.parquet").set_index("date")["R01235"].dropna()
    n0 = cell["legs"][0][0]
    dly = load(f"daily_{n0}.parquet")
    dev = cfg["periods"]["dev"]
    dly = dly[(dly["TRADEDATE"] >= dev[0]) & (dly["TRADEDATE"] <= dev[1])].groupby("TRADEDATE")["VOLUME"].sum()
    lad = ev.capital_ladder(r_dev, t_row["entries"] / len(r_dev), cell, inst, cfg, float(rates.iloc[-1]), float(dly.median()))
    lad.to_csv(run / f"{prefix}capital_ladder.csv", index=False)
    return step, steps, lad


def cmd_dev(cfg, hashes):
    frozen = check(hashes)
    if not PNL_STARTED.exists():
        PNL_STARTED.write_text(json.dumps({"utc": now_utc(), "first": "dev", "section_sha256": hashes["section_sha256"]}), encoding="utf-8")
    cfg_m1, _ = load_config()
    run = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run.mkdir(parents=True, exist_ok=True)
    log_attempt("M2 dev", "69 cells on dev 2022-03-01..2025-06-30", f"started {run.name}")
    dev = cfg["periods"]["dev"]
    t, daily, ctx = evaluate_all(cfg, cfg_m1, dev, dev[0])
    t = ev.candidates(t, cfg)
    t.to_csv(run / "dev_cells.csv", index=False)
    daily.to_csv(run / "dev_daily_net_on_capital.csv")
    cand = t[t["candidate"]]
    best = cand.sort_values("sharpe", ascending=False).iloc[0] if len(cand) else t.sort_values("ic_t", ascending=False).iloc[0]
    step, steps, lad = ladders(run, cfg, cfg_m1, best["cell"], daily[best["cell"]].dropna(), best, ctx, "dev_")
    sel = {"utc": now_utc(), "run": run.name, "candidates": cand["cell"].tolist(), "best": best["cell"],
           "best_is_candidate": bool(len(cand)), "rule": cfg["stats"]["best_rule"] if len(cand) else "no candidate: max dev t (descriptive only)",
           "risk_step_target_vol": step,
           "directions": {r["cell"]: r["direction"] for _, r in t.iterrows()},
           "verdict_if_no_candidate": None if len(cand) else "NO-GO without opening the control"}
    (run / "selected.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    figs = plots(run, t, "Разработка")
    manifest(run, hashes, frozen, figs)
    log_attempt("M2 dev", "69 cells on dev", f"done {run.name}: candidates {sel['candidates']}, best {sel['best']}")
    print(run, sel["candidates"], sel["best"])


def cmd_s1_threshold(cfg, hashes, dev_run: str):
    """Secondary S1 variant (config: threshold_variant_abs_z, not in the Holm family): netted position while |z| > 1."""
    check(hashes)
    cfg_m1, _ = load_config()
    dev = cfg["periods"]["dev"]
    p = panel(["RI", "MIX", "Si"], cfg_m1["sessions_msk"], dev[0], dev[1])
    from src.m2_signals import s1_spread
    _, z = s1_spread(p, cfg)
    costs, inst = ev.inputs(cfg)
    rows = []
    for t, legs in cfg["hypotheses"]["S1"]["targets"].items():
        w = [(l, -1.0 if l == "MIX" else 1.0) for l in legs]
        for b in [cfg["costs"]["base_broker"], "b0"]:
            row, _ = ev.continuous(p, w, -z, cfg["hypotheses"]["S1"]["threshold_variant_abs_z"], ev.round_trip_bps(costs, w, b),
                                   ev.capital_frac(inst, w), dev)
            rows.append({"variant": "S1 netted |z|>1", "target": t, "broker": b, "cost_rt_bps": ev.round_trip_bps(costs, w, b), **row})
    out = pd.DataFrame(rows)
    out.to_csv(RUNS / dev_run / "dev_s1_threshold_variant.csv", index=False)
    log_attempt("M2 dev", "S1 secondary netted |z|>1 variant (descriptive, not in Holm)", out[["target", "broker", "ann_pct"]].to_string())
    print(out.round(3).to_string())


def cmd_open_holdout(cfg, hashes, dev_run: str):
    frozen = check(hashes)
    prev = [json.loads(l) for l in HOLDOUT_LOG.read_text(encoding="utf-8").splitlines()] if HOLDOUT_LOG.exists() else []
    if prev:
        raise HoldoutLocked(f"control already opened {prev[0]['utc']}: it is opened once")
    sel = json.loads((RUNS / dev_run / "selected.json").read_text(encoding="utf-8"))
    if not sel["best_is_candidate"]:
        raise HoldoutLocked("no candidate on dev: NO-GO, the control stays closed")
    run = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run.mkdir(parents=True, exist_ok=True)
    entry = {"event": "open_holdout", "utc": now_utc(), "run": run.name, "dev_run": dev_run, "best": sel["best"],
             "section_sha256": hashes["section_sha256"], "code_sha256": frozen["code_sha256"]}
    HOLDOUT_LOG.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    cfg_m1, _ = load_config()
    ctl = cfg["periods"]["control"]
    t, daily, ctx = evaluate_all(cfg, cfg_m1, ctl, cfg["periods"]["dev"][0], sel["directions"])
    t.to_csv(run / "control_cells.csv", index=False)
    daily.to_csv(run / "control_daily_net_on_capital.csv")
    dev_t = pd.read_csv(RUNS / dev_run / "dev_cells.csv").set_index("cell")
    dev_daily = pd.read_csv(RUNS / dev_run / "dev_daily_net_on_capital.csv", index_col=0, parse_dates=True)
    b, step = sel["best"], sel["risk_step_target_vol"]
    c, d = t.set_index("cell").loc[b], dev_t.loc[b]
    k_dev = ev.risk_scale(dev_daily[b].dropna(), step) if step else 1.0
    r_ctl = k_dev * daily[b].dropna()                                         # the dev scale, not refitted
    m_ctl = ev.capital_metrics(r_ctl)
    m_dev = ev.capital_metrics(k_dev * dev_daily[b].dropna())
    g = cfg["go"]
    dev_years = [k for k in d.index if k.startswith("ann_20") and np.isfinite(d[k])]
    G = {"G1": bool(d["candidate"]),
         "G2": bool(np.sign(c["ic_mean"]) == np.sign(d["ic_mean"]) and c["ic_t"] >= g["G2"]["control_t_min"]
                    and m_ctl["ann_pct"] - c["rusfar_pct"] >= g["G2"]["excess_over_rusfar_pp"] and m_ctl["sharpe"] >= g["G2"]["sharpe_min"]),
         "G3": bool(c["ann_cost_x2_pct"] > 0 and d["ann_cost_x2_pct"] > 0 and c["ann_ex_top10_pct"] > 0 and d["ann_ex_top10_pct"] > 0
                    and all(d[k] > 0 for k in dev_years) and c["ann_pct"] > 0
                    and max(m_dev["max_dd_pct"], m_ctl["max_dd_pct"]) <= 100 * g["G3"]["max_drawdown"]),
         "G4": bool(c["ann_delay1_pct"] > 0 and d["ann_delay1_pct"] > 0)}
    lad = pd.read_csv(RUNS / dev_run / "dev_capital_ladder.csv")
    top = lad[(lad["capital_usd"] == max(cfg["ladders"]["capital_usd"])) & (lad["target_vol"] == step)]
    G["G4"] = G["G4"] and bool(len(top) and top["adv_share"].iloc[0] <= g["G4"]["max_adv_share"])
    dec = {"best": b, "G": G, "GO": all(G.values()), "control_metrics_at_dev_scale": m_ctl, "dev_metrics_at_dev_scale": m_dev,
           "control_rusfar_pct": c["rusfar_pct"], "overlay_if_margin_earns_rusfar_pct": m_ctl["ann_pct"]}
    (run / "decisions.json").write_text(json.dumps(dec, indent=1, default=str), encoding="utf-8")
    figs = plots(run, t, "Контроль")
    manifest(run, hashes, frozen, figs)
    log_attempt("M2 open-holdout", f"control for {b}", f"GO={dec['GO']} {G}")
    print(run, dec)


def main(argv=None) -> None:
    global cfgm2
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["freeze", "dev", "s1-threshold", "open-holdout", "open-reserve"])
    a.add_argument("--reason", default="")
    a.add_argument("--dev-run", default="")
    x = a.parse_args(argv)
    cfgm2, hashes = load_config_m2()
    if x.command == "freeze":
        if HOLDOUT_LOG.exists():
            raise HoldoutLocked("control already opened: nothing can be re-frozen")
        if PNL_STARTED.exists() and json.loads(PNL_STARTED.read_text(encoding="utf-8"))["section_sha256"] != hashes["section_sha256"]:
            raise HoldoutLocked("dev P&L already computed: a config change needs a new config version")
        print(protocol.freeze(hashes, log=FREEZE_LOG, code=code(), reason=x.reason))
    elif x.command == "dev":
        cmd_dev(cfgm2, hashes)
    elif x.command == "s1-threshold":
        cmd_s1_threshold(cfgm2, hashes, x.dev_run)
    elif x.command == "open-holdout":
        cmd_open_holdout(cfgm2, hashes, x.dev_run)
    else:
        raise HoldoutLocked("the reserve (2026-08-01+) is not read in M2: it is for M3 with live paper trading")


if __name__ == "__main__":
    main()
