"""Tables, figures, decisions (G1-G4) from a run folder. `report` -> reports/report_V1A.md, `verdict` -> decisions.json
and reports/decision_V1A.md. The plain-language VERDICT_V1A.md is written by hand from these files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import metrics as mt  # noqa: E402
from .common import REPORTS, md  # noqa: E402

CRASHES = ["2021-05-19", "2021-12-04", "2022-05-09", "2022-06-13", "2022-11-08", "2024-08-05", "2025-02-03", "2025-04-07", "2025-10-10"]


def _read(run: Path, name: str) -> pd.DataFrame | None:
    p = run / name
    return pd.read_csv(p) if p.exists() else None


# --------------------------------------------------------------------------- data quality

def quality_report(run: Path, q: pd.DataFrame, f: pd.DataFrame, a30: pd.DataFrame, mk: dict, cfg: dict[str, Any]) -> None:
    fig_dir = REPORTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    f["ok"] = f["status"] == "ok"
    f["near_25"] = (f["delta_s"] + 0.25).abs() <= 0.05
    f["near_10"] = (f["delta_l"] + 0.10).abs() <= 0.05
    cov = f.groupby(["asset", "year"]).agg(fridays=("ok", "size"), cycles_ok=("ok", "sum"), share_ge8_trades=("n_window", lambda x: (x >= 8).mean()),
                                           smile_share=("smile_mode", lambda x: (x == "smile").mean()), near_25=("near_25", "mean"),
                                           near_10=("near_10", "mean"), rmse_median_pts=("rmse_pts", "median")).reset_index()
    status = f.groupby(["asset", "status"]).size().unstack(fill_value=0).reset_index()
    a = a30.dropna()
    chk = a.groupby("asset").apply(lambda g: pd.Series({"n": len(g), "corr": g["atm30"].corr(g["dvol"]),
                                                       "median_diff_pts": (g["atm30"] - g["dvol"]).median()}), include_groups=False).reset_index()
    dc = cfg["metrics"]["dvol_check"]
    warn = [f"{r.asset}: corr {r.corr:.3f}, median diff {r.median_diff_pts:+.2f} pts" for r in chk.itertuples()
            if not (r.corr >= dc["min_corr"] and abs(r.median_diff_pts) <= dc["max_median_diff_pts"])]
    # five random smiles (fixed seed) for the manual check
    rng = np.random.default_rng(cfg["metrics"]["seed"])
    pick = f[f["ok"] & (f["smile_mode"] == "smile")].sample(5, random_state=int(rng.integers(1e9)))
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.6))
    from . import backtest as bt
    for ax, r in zip(axes, pick.itertuples()):
        m = mk[r.asset]
        e = bt.entry(m, pd.Timestamp(r.friday))
        w = m.window(e["expiry"], e["t"], cfg["smile"]["entry_window_min"])
        ax.scatter(np.log(w["strike"] / e["F"]), w["iv"], s=8 + 4 * w["amount"].clip(0, 20), alpha=0.5, label="trades")
        k = np.linspace(np.log(w["strike"].min() / e["F"]), np.log(w["strike"].max() / e["F"]), 50)
        ax.plot(k, e["smile"].sigma(e["F"] * np.exp(k)) * 100, color="C1", label="fit")
        for K, c in ((e["K_s"], "C3"), (e["K_l"], "C2")):
            ax.axvline(np.log(K / e["F"]), color=c, ls="--", lw=1)
        ax.set_title(f"{r.asset} {pd.Timestamp(r.friday):%Y-%m-%d}  RMSE {r.rmse_pts:.1f}")
        ax.set_xlabel("ln(K/F)")
    axes[0].set_ylabel("IV, %")
    fig.tight_layout()
    fig.savefig(fig_dir / "smiles_random5.png", dpi=110)
    plt.close(fig)
    by_year = f.assign(y=f["year"]).groupby(["asset", "y", "status"]).size().unstack(fill_value=0).reset_index()
    text = f"""# Качество данных Stage V1 (`{run.name}`)

Только покрытие и качество данных, без P&L и без IV−RV (разрешено на всех периодах).

## Сделки Deribit, цены поставки, свечи Bybit

{md(q)}

- `duplicates_dropped` — дубли `trade_id` (пересечения страниц пагинации), удалены.
- `block_share` — доля блочных сделок (`block_trade_id`): исключены из подгонки улыбки.
- `delivery_vs_bybit_*` — цена поставки Deribit против индекса Bybit в 08:00, б.п.
- `kline_*_missing_min` — минут без свечи за 2021-03 … 2026-10; `jumps_gt_5pct` — минутные скачки > 5%.

## Покрытие входов (пятница 08:00, окно 07:00–08:00, только прошлое)

{md(cov)}

`share_ge8_trades` — доля пятниц с ≥ 8 сделками недельной экспирации в окне; `smile_share` — улыбка подогнана (иначе запасной вариант по марк-цене);
`near_25`/`near_10` — выбранный страйк в пределах ±0,05 от целевой дельты; `rmse_median_pts` — медианный остаток подгонки, пункты IV.

Статусы циклов: {md(status)}

По годам: {md(by_year)}

## Сверка ATM IV на 30 дней с DVOL

{md(chk)}

{"**Предупреждение:** " + "; ".join(warn) + ". ATM IV считается по сделкам одного часа (07–08 UTC) с интерполяцией дисперсии между двумя экспирациями; DVOL — индекс по котировкам всех страйков (как VIX), он систематически выше ATM на величину кривизны улыбки." if warn else "Порог выполнен (корреляция ≥ 0,9, медианная разница ≤ 3 пункта)."}

## Ручная проверка улыбок

![smiles](figures/smiles_random5.png)

Причинность входа проверяется тестом `tests/test_backtest.py::test_entry_is_causal`.
"""
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_quality_V1.md").write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- report and decisions

def _p_series(run: Path) -> pd.DataFrame:
    parts = []
    for seg in ("dev", "holdout"):
        c = _read(run, f"cycles_P_{seg}.csv")
        if c is not None:
            parts.append(c.assign(segment=seg))
    p = pd.concat(parts, ignore_index=True)
    p["friday"] = pd.to_datetime(p["friday"], utc=True)
    return p


def subperiods(p: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name, (a, b) in cfg["subperiods"].items():
        x = p[(p["friday"] >= pd.Timestamp(a, tz="UTC")) & (p["friday"] <= pd.Timestamp(b, tz="UTC"))]["ret"]
        if len(x):
            s = mt.summary(x, cfg)
            rows.append({"subperiod": name, "from": a, "to": b, "weeks": len(x), "total_return": float(np.prod(1 + x) - 1),
                         "apr": s["apr"], "max_dd": s["max_dd"], "worst_week": s["worst_week"], "sharpe": s["sharpe"]})
    return pd.DataFrame(rows)


def decisions(run: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    g = cfg["go"]
    sd, sh = _read(run, "summary_dev.csv"), _read(run, "summary_holdout.csv")
    p = _p_series(run)
    pdv = sd[sd["variant"] == "P"].iloc[0]
    out: dict[str, Any] = {}
    out["G1"] = {"mean_w": pdv["mean_w"], "nw_t": pdv["nw_t"], "pass": bool(pdv["mean_w"] > 0 and pdv["nw_t"] >= g["G1"]["min_nw_t"])}
    if sh is not None:
        ph = sh[sh["variant"] == "P"].iloc[0]
        sens = _read(run, "cost_sensitivity_holdout.csv").set_index("scenario")
        stressed = "measured_x1.5" if "measured_x1.5" in sens.index else "hs_x1.5"
        out["G2"] = {"apr_base": ph["apr"], "apr_stressed": sens.loc[stressed, "apr"], "stressed_scenario": stressed,
                     "pass": bool(ph["apr"] >= g["G2"]["min_apr"] and sens.loc[stressed, "apr"] >= g["G2"]["min_apr_stressed"])}
        sp = subperiods(p, cfg)
        allr = p.sort_values("friday")["ret"].to_numpy()
        ex = np.sort(allr)[:-g["G3"]["drop_best_weeks"]]
        mdd = mt.max_dd(allr)
        out["G3"] = {"subperiod_total_returns": dict(zip(sp["subperiod"], sp["total_return"])),
                     "total_ex_top3": float(np.prod(1 + ex) - 1), "max_dd_dev_holdout": mdd,
                     "pass": bool((sp["total_return"] > 0).all() and len(sp) == 3 and np.prod(1 + ex) - 1 > 0 and mdd <= g["G3"]["max_drawdown"])}
    else:
        sp = subperiods(p, cfg)
        out["G3_dev_only"] = {"subperiod_total_returns": dict(zip(sp["subperiod"], sp["total_return"]))}
    av, bs = _read(run, "bybit_availability.csv"), _read(run, "bybit_spreads.csv")
    if av is not None and bs is not None:
        per_day = av.groupby("day")["has_put_delta_le_0.12"].all()
        meas = json.loads((run / "bybit_measured.json").read_text())["hs"]
        hs_mid = {c: v.get("0.35") for c, v in meas.items()}
        margin_bad = float(p["margin_infeasible"].fillna(False).astype(bool).mean())
        out["G4"] = {"share_days_both_with_10d": float(per_day.mean()), "days": int(len(per_day)),
                     "median_hs_15_35_by_coin": hs_mid, "share_margin_infeasible_ref": margin_bad,
                     "pass": bool(per_day.mean() >= g["G4"]["min_share_days_with_10d"]
                                  and all(v is not None and v <= g["G4"]["max_median_hs_15_35"] for v in hs_mid.values())
                                  and margin_bad < g["G4"]["max_share_margin_infeasible"])}
    ok = [out.get(k, {}).get("pass") for k in ("G1", "G2", "G3")]
    if all(k in out for k in ("G1", "G2", "G3", "G4")):
        out["decision"] = ("GO" if all(ok) and out["G4"]["pass"] else
                           "NO-GO" if not all(ok) else "PREMIUM EXISTS, NOT EXECUTABLE ON BYBIT")
    else:
        out["decision"] = "incomplete: " + ", ".join(k for k in ("G1", "G2", "G3", "G4") if k not in out)
    return out


def figures(run: Path, cfg: dict[str, Any]) -> list[str]:
    fd = REPORTS / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    made = []
    # 1 IV - RV
    parts = [x for x in (_read(run, "vrp_descriptive_dev.csv"), _read(run, "vrp_descriptive_holdout.csv")) if x is not None]
    if parts:
        d = pd.concat(parts)
        d["friday"] = pd.to_datetime(d["friday"])
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        for ax, (iv, rv, lab) in zip(axes, (("iv7", "rv7", "7 дней: ATM IV недельной − RV"), ("iv30", "rv30", "30 дней: DVOL − RV"))):
            for a, g in d.groupby("asset"):
                ax.plot(g["friday"], (g[iv] - g[rv]) * 100, lw=0.9, label=a)
            ax.axhline(0, color="k", lw=0.6)
            for c in CRASHES:
                ax.axvline(pd.Timestamp(c), color="r", alpha=0.25, lw=1)
            ax.set_ylabel("пункты")
            ax.set_title(lab)
            ax.legend()
        fig.tight_layout()
        fig.savefig(fd / "fig1_iv_minus_rv.png", dpi=110)
        plt.close(fig)
        made.append("fig1_iv_minus_rv.png")
    # 2-3 cumulative P and distribution
    p = _p_series(run).sort_values("friday")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(p["friday"], np.cumprod(1 + p["ret"]), color="C0")
    for name, (a, b) in cfg["subperiods"].items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), alpha=0.06 if name != "S3" else 0.15, color="C1" if name == "S3" else "C2")
    ax.set_title("P: капитал (рост 1 USD), эталон B = 15%, 100 000 USD; оранжевое — контроль")
    fig.tight_layout()
    fig.savefig(fd / "fig2_cumulative_P.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(p["ret"] * 100, bins=60)
    worst = p.nsmallest(10, "ret")
    ax.set_title("P: недельные результаты, % капитала")
    ax.text(0.02, 0.95, "Худшие недели:\n" + "\n".join(f"{r.friday:%Y-%m-%d} {r.ret * 100:+.1f}%" for r in worst.itertuples()),
            transform=ax.transAxes, va="top", fontsize=8, family="monospace")
    fig.tight_layout()
    fig.savefig(fd / "fig3_weekly_distribution.png", dpi=110)
    plt.close(fig)
    made += ["fig2_cumulative_P.png", "fig3_weekly_distribution.png"]
    # 4 cost sensitivity
    cs = pd.concat([x for x in (_read(run, "cost_sensitivity_dev.csv"), _read(run, "cost_sensitivity_holdout.csv")) if x is not None])
    fig, ax = plt.subplots(figsize=(9, 4))
    piv = cs.pivot(index="scenario", columns="segment", values="apr") * 100
    piv.plot.bar(ax=ax)
    ax.axhline(10, color="g", ls="--", lw=1)
    ax.axhline(5, color="orange", ls="--", lw=1)
    ax.set_ylabel("годовая доходность P, %")
    fig.tight_layout()
    fig.savefig(fd / "fig4_cost_sensitivity.png", dpi=110)
    plt.close(fig)
    made.append("fig4_cost_sensitivity.png")
    # 5-6 Bybit
    bs = _read(run, "bybit_spreads.csv")
    if bs is not None:
        x = bs[bs["cp"] == "P"]
        fig, ax = plt.subplots(figsize=(9, 4))
        for (coin, db), g in x.groupby(["coin", "delta_bucket"]):
            ax.plot(g["dte_bin"], g["median"] * 100, marker="o", label=f"{coin} |Δ|<{db}")
        ax.set_ylabel("медианный полуспред, % цены")
        ax.set_xlabel("дней до экспирации")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fd / "fig5_bybit_half_spreads.png", dpi=110)
        plt.close(fig)
        made.append("fig5_bybit_half_spreads.png")
    iv = _read(run, "bybit_vs_deribit_iv.csv")
    if iv is not None and len(iv):
        fig, ax = plt.subplots(figsize=(6, 5))
        for coin, g in iv.groupby("coin"):
            ax.scatter(g["iv_deribit"], g["iv_bybit"], s=4, alpha=0.4, label=coin)
        lim = [iv[["iv_deribit", "iv_bybit"]].min().min(), iv[["iv_deribit", "iv_bybit"]].quantile(0.99).max()]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlabel("IV Deribit по улыбке, %")
        ax.set_ylabel("IV сделки Bybit, %")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fd / "fig6_bybit_vs_deribit_iv.png", dpi=110)
        plt.close(fig)
        made.append("fig6_bybit_vs_deribit_iv.png")
    # 7 attribution
    at = pd.concat([x for x in (_read(run, "pnl_attribution_dev.csv"), _read(run, "pnl_attribution_holdout.csv")) if x is not None])
    pa = at[at["variant"] == "P"].groupby("segment")[["premium_fair", "spread_cost", "payoff", "fees", "delivery"]].sum()
    pa[["spread_cost", "payoff", "fees", "delivery"]] *= -1
    fig, ax = plt.subplots(figsize=(9, 4))
    (pa * 100).T.plot.bar(ax=ax)
    ax.set_ylabel("% капитала, сумма за сегмент")
    ax.set_title("P: разложение (премия по справедливой цене, минус спред, выплаты, комиссии, поставка)")
    fig.tight_layout()
    fig.savefig(fd / "fig7_pnl_attribution.png", dpi=110)
    plt.close(fig)
    made.append("fig7_pnl_attribution.png")
    # 8 risk ladder
    lr = pd.concat([x.assign(segment=s) for s, x in (("dev", _read(run, "ladder_risk_dev.csv")), ("holdout", _read(run, "ladder_risk_holdout.csv"))) if x is not None])
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, col, lab in zip(axes, ("apr", "max_dd", "p_dd_gt_50"), ("годовая доходность", "макс. просадка", "P(просадка > 50% за 3 года)")):
        for s, g in lr.groupby("segment"):
            ax.plot(g["step"] * 100, g[col] * 100, marker="o", label=s)
        ax.set_xlabel("ступень риска B, %")
        ax.set_title(lab + ", %")
        ax.legend()
    fig.tight_layout()
    fig.savefig(fd / "fig8_risk_ladder.png", dpi=110)
    plt.close(fig)
    # 9 capital ladder
    lc = _read(run, "ladder_capital_dev.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for B, g in lc.groupby("step"):
        axes[0].plot(g["capital"], g["risk_mean"] / B, marker=".", label=f"B={B:.0%}")
        col = "BTC_s_q_over_depth_3x"
        if col in g:
            axes[1].plot(g["capital"], g[col], marker=".", label=f"B={B:.0%}")
    axes[0].set_xscale("log"); axes[0].axhline(0.9, color="k", ls=":"); axes[0].set_title("фактический / целевой риск недели (dev)")
    axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].axhline(1, color="r", ls="--")
    axes[1].set_title("BTC короткая нога: q / медианная глубина в 3× полуспреда")
    for ax in axes:
        ax.legend(fontsize=7)
        ax.set_xlabel("капитал, USD")
    fig.tight_layout()
    fig.savefig(fd / "fig9_capital_ladder.png", dpi=110)
    plt.close(fig)
    made += ["fig8_risk_ladder.png", "fig9_capital_ladder.png"]
    return made


def build(run: Path, cfg: dict[str, Any]) -> Path:
    p = _p_series(run)
    sub = subperiods(p, cfg)
    sub.to_csv(run / "subperiods.csv", index=False)
    for kind in ("cost_sensitivity", "pnl_attribution"):
        pd.concat([x for x in (_read(run, f"{kind}_dev.csv"), _read(run, f"{kind}_holdout.csv")) if x is not None]).to_csv(run / f"{kind}.csv", index=False)
    lc = pd.concat([x.assign(segment=s) for s, x in (("dev", _read(run, "ladder_capital_dev.csv")), ("holdout", _read(run, "ladder_capital_holdout.csv"))) if x is not None])
    lc[["segment", "capital", "step", "margin_cross_mean", "margin_cross_max", "margin_pm_mean", "margin_pm_max",
        "share_margin_cross_infeasible", "share_margin_infeasible"]].to_csv(run / "margin_check.csv", index=False)
    for seg in ("dev", "holdout"):                       # Holm over the 6 diagnostics (P is one pre-registered test)
        s = _read(run, f"summary_{seg}.csv")
        if s is not None:
            d = s[s["variant"].str.match(r"^V[123]-")].copy()
            d["p_nw"] = mt.stats.p_two_sided(d["nw_t"].to_numpy())
            d["p_holm"] = mt.stats.holm(d["p_nw"].to_numpy())
            d[["variant", "mean_w", "nw_t", "p_nw", "p_holm", "apr", "sharpe"]].to_csv(run / f"holm_{seg}.csv", index=False)
    figs = figures(run, cfg)
    dec = decisions(run, cfg)
    (run / "decisions.json").write_text(json.dumps(dec, indent=1, default=float), encoding="utf-8")
    sections = [f"# Stage V1 шаг A — таблицы (`{run.name}`)\n", "Все числа — из CSV этой папки прогона; доходности — на капитал.\n"]
    for name in ("summary_dev.csv", "summary_holdout.csv", "holm_dev.csv", "holm_holdout.csv", "subperiods.csv", "cost_sensitivity.csv", "pnl_attribution.csv",
                 "ladder_risk_dev.csv", "ladder_risk_holdout.csv", "bybit_spreads.csv", "bybit_depth.csv",
                 "side_term_structure.csv", "side_parity_violations.csv"):
        t = _read(run, name)
        if t is not None:
            sections.append(f"## {name}\n\n{md(t)}\n")
    for name in ("ladder_choice.json", "decisions.json"):
        if (run / name).exists():
            sections.append(f"## {name}\n\n```json\n{(run / name).read_text(encoding='utf-8')}\n```\n")
    sections += [f"![{f}](figures/{f})\n" for f in figs]
    out = REPORTS / "report_V1A.md"
    out.write_text("\n".join(sections), encoding="utf-8")
    return out
