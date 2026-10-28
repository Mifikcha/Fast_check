"""`run`: instruments -> costs -> H-M1 ceiling -> H-M2 book (one day) -> H-M3 carry -> compare -> CSV, plots, manifest."""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import book, carry, ceiling, compare, costs
from .common import DOCS, REPO, log_attempt, md, now_utc, sha256_file
from .iss import load
from .protocol import check_frozen, code_sha256

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]  # Stage 3-4 palette
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def names(cfg: dict[str, Any]) -> list[str]:
    return list(cfg["quarterly"]) + list(cfg["perpetual"]) + list(cfg.get("added_perpetual") or [])


def instruments(cfg: dict[str, Any], spreads: pd.DataFrame | None) -> pd.DataFrame:
    """Static parameters (today's ISS spec for step/lot/margin), contract value over the last research quarter."""
    spec, desc = load("specs.parquet"), load("descriptions.parquet")
    a, b = cfg["costs"]["contract_value_window"]
    rows = []
    for n in names(cfg):
        perp = n not in cfg["quarterly"]
        if perp:
            s = spec[spec["SECID"] == n].iloc[0]
            d = desc[desc["secid"] == n].iloc[0]
            closes = load(f"daily_{n}.parquet")
        else:
            asset = cfg["quarterly"][n]["asset"]
            s = spec[spec["ASSETCODE"] == asset].sort_values("LASTTRADEDATE").iloc[0]
            d = desc[desc["instrument"] == n].iloc[0]
            closes = carry.front_series(n)
        closes = closes[(closes["TRADEDATE"] >= a) & (closes["TRADEDATE"] <= b)]["CLOSE"].astype(float)
        step_value = float(s["STEPPRICE"]) / float(s["MINSTEP"])
        price = float(closes.median())
        tick_bps = 1e4 * float(s["MINSTEP"]) / price
        sp = spreads[spreads["instrument"] == n] if spreads is not None else pd.DataFrame()
        spread_ticks = float(sp["median_spread"].iloc[0]) / float(s["MINSTEP"]) if len(sp) else np.nan
        rows.append({"name": n, "kind": "perpetual" if perp else "quarterly", "spec_secid": s["SECID"],
                     "group": costs.fee_group(d["GROUPTYPE"], perp), "exec_group": d["GROUPTYPE"],
                     "lot": s["LOTVOLUME"], "minstep": s["MINSTEP"], "stepprice_rub": s["STEPPRICE"],
                     "median_price": price, "value_rub": price * step_value, "tick_bps": tick_bps,
                     "spread_ticks_20241001": spread_ticks,
                     "half_spread_bps": (spread_ticks / 2 if np.isfinite(spread_ticks) else 1.0) * tick_bps,
                     "half_spread_source": "orderlog 2024-10-01" if np.isfinite(spread_ticks) else "1 tick (no book)",
                     "margin_frac": float(s["INITIALMARGIN"]) / (float(s["PREVSETTLEPRICE"]) * step_value)})
    return pd.DataFrame(rows)


def fronts_on(day: str, cfg: dict[str, Any]) -> dict[str, str]:
    out = {}
    for n in cfg["quarterly"]:
        ch = load(f"chain_{n}.parquet").dropna(subset=["from"])
        hit = ch[(ch["from"] <= day) & (ch["till"] >= day)]
        if len(hit):
            out[n] = hit["secid"].iloc[0]
    return out | {p: p for p in cfg["perpetual"]}


# --------------------------------------------------------------------------- plots

def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED), ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, lw=0.8), ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plots(run: Path, ceil: pd.DataFrame, cost: pd.DataFrame, fund_m: pd.DataFrame, implied: pd.DataFrame,
          cmp: pd.DataFrame, ic: pd.DataFrame | None, cfg: dict[str, Any]) -> list[str]:
    out = []
    # 1. p* by instrument vs Bybit BTC (maker-taker, broker 0.5 RUB, full period, regime all)
    base = cfg["costs"]["base_broker"]
    t = ceil[(ceil["scenario"] == "maker_taker") & (ceil["broker"] == base) & (ceil["scope"] == "full") & (ceil["regime"] == "all")]
    best = t[t["horizon_min"] == 60].nsmallest(4, "p_star")["instrument"].tolist()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for n, part in t.groupby("instrument"):
        hl = n in best
        ax.plot(part["horizon_min"], np.minimum(part["p_star"], 1.5), marker="o", ms=3, lw=2 if hl else 1,
                color=PALETTE[best.index(n)] if hl else GRID, label=n if hl else None, zorder=3 if hl else 1)
    by = compare.bybit_ceiling(cfg)
    by = by[(by["symbol"] == "BTCUSDT") & (by["scope"] == "full") & (by["scenario"] == "maker_taker")]
    ax.plot(by["horizon_min"], np.minimum(by["p_star_median"], 1.5), color=INK, ls="--", lw=2, label="Bybit BTCUSDT (7,5 б.п.)")
    ax.axhline(0.55, color=PALETTE[7], lw=1, ls=":"), ax.axhline(1.0, color=MUTED, lw=0.8)
    ax.set_xscale("log"), ax.set_xticks(cfg["ceiling"]["horizons_min"], [str(h) for h in cfg["ceiling"]["horizons_min"]])
    _style(ax, "Нужная точность p* (мейкер-тейкер, брокер Финам 0,45 руб); серые — остальные MOEX", "горизонт, мин", "p* (обрезано на 1,5)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(run / "plot_1_p_star_vs_bybit.png", dpi=140), plt.close(fig)
    out.append("plot_1_p_star_vs_bybit.png")

    # 2. round-trip costs, broker 0.5 RUB
    c = cost[cost["broker"] == base].sort_values("taker_taker")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(c))
    ax.barh(y - 0.2, c["taker_taker"], 0.4, color=PALETTE[0], label="тейкер-тейкер")
    ax.barh(y + 0.2, c["maker_taker"], 0.4, color=PALETTE[2], label="мейкер-тейкер")
    for v, lab, col in ((11.0, "Bybit тейкер-тейкер 11", PALETTE[0]), (7.5, "Bybit мейкер-тейкер 7,5", PALETTE[2])):
        ax.axvline(v, color=col, ls="--", lw=1.2), ax.text(v, len(c) - 0.3, lab, fontsize=8, color=col, ha="right")
    ax.set_yticks(y, c["instrument"])
    _style(ax, "Издержки за круг, б.п. от стоимости контракта (брокер Финам 0,45 руб/контракт)", "б.п.", "")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(), fig.savefig(run / "plot_2_costs_vs_bybit.png", dpi=140), plt.close(fig)
    out.append("plot_2_costs_vs_bybit.png")

    # 3. funding and implied rates vs RUSFAR (monthly)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for i, (s, part) in enumerate(fund_m.groupby("secid")):
        axes[0].plot(part["month"], part["funding_ann_pct"], lw=1.4, color=PALETTE[i % 8], label=s)
    r = fund_m.drop_duplicates("month").sort_values("month")
    axes[0].plot(r["month"], r["RUSFAR"], color=INK, lw=2, label="RUSFAR")
    _style(axes[0], "Фандинг вечных, % годовых (платит лонг)", "", "% годовых"), axes[0].legend(frameon=False, fontsize=7, ncol=2)
    im = implied.assign(month=implied["date"].dt.to_period("M").dt.to_timestamp()).groupby(["instrument", "month"])[["implied_pct", "RUSFAR"]].mean().reset_index()
    for i, (n, part) in enumerate(im.groupby("instrument")):
        axes[1].plot(part["month"], part["implied_pct"], lw=1.4, color=PALETTE[i % 8], label=n)
    rr = im.drop_duplicates("month").sort_values("month")
    axes[1].plot(rr["month"], rr["RUSFAR"], color=INK, lw=2, label="RUSFAR")
    _style(axes[1], "Подразумеваемая ставка квартальных (F/S−1)·365/дни", "", ""), axes[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.autofmt_xdate(), fig.tight_layout(), fig.savefig(run / "plot_3_carry_vs_rusfar.png", dpi=140), plt.close(fig)
    out.append("plot_3_carry_vs_rusfar.png")

    # 4. IC vs latency buffer and horizon (one MOEX day vs Bybit BTC dev)
    if ic is not None:
        bb = compare.bybit_book(cfg)
        obi = ic[ic["feature"] == "obi_l1"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for i, h in enumerate(["1s", "5s", "30s"]):
            m = obi[obi["horizon"] == h].groupby("buffer_ms")["ic"].median()
            axes[0].plot(m.index, m.values, marker="o", color=PALETTE[i], label=f"MOEX медиана, {h}")
            ref = bb[bb["horizon"] == h]
            axes[0].plot(ref["buffer_ms"], ref["mean"], marker="s", ls="--", color=PALETTE[i], alpha=0.6, label=f"Bybit BTC, {h}")
        _style(axes[0], "IC OBI L1 против буфера задержки", "буфер, мс", "rank IC"), axes[0].legend(frameon=False, fontsize=7)
        hs = cfg["book"]["event_horizons"]
        m = obi[(obi["buffer_ms"] == 250) & obi["horizon"].isin([f"{k}ev" for k in hs])].groupby("horizon")["ic"].median()
        ref = bb[(bb["buffer_ms"] == 250) & bb["horizon"].isin([f"{k}ev" for k in hs])].set_index("horizon")["mean"]
        axes[1].plot(hs, [m.get(f"{k}ev") for k in hs], marker="o", color=PALETTE[0], label="MOEX медиана (01.10.2024)")
        axes[1].plot(hs, [ref.get(f"{k}ev") for k in hs], marker="s", ls="--", color=INK, label="Bybit BTC (39 дней)")
        _style(axes[1], "IC OBI L1 по событийным горизонтам, буфер 250 мс", "изменений mid", ""), axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout(), fig.savefig(run / "plot_4_ic_vs_bybit.png", dpi=140), plt.close(fig)
        out.append("plot_4_ic_vs_bybit.png")
    return out


# --------------------------------------------------------------------------- run

def run_all(cfg: dict[str, Any], hashes: dict[str, str], run: Path, what: str = "all") -> None:
    frozen = check_frozen(hashes)
    log_attempt("run", f"M1 descriptive screening ({what})", f"started {run.name}")

    b = book.run(cfg, fronts_on(book.DAY, cfg))
    inst = instruments(cfg, b["book_spread"])
    inst.to_csv(run / "instruments.csv", index=False)
    cost = costs.cost_table(inst, cfg["costs"])
    cost.to_csv(run / "cost_model.csv", index=False)

    # H-M2 economics: gross per trade against round trips of the same instrument
    econ = b["book_econ"].merge(cost[["instrument", "broker", "taker_taker", "maker_taker"]], on="instrument")
    econ["net_mt_bps"], econ["net_tt_bps"] = econ["gross_bps"] - econ["maker_taker"], econ["gross_bps"] - econ["taker_taker"]
    b["book_ic"].to_csv(run / "book_ic.csv", index=False)
    econ.to_csv(run / "book_economics.csv", index=False)
    b["book_spread"].to_csv(run / "book_spread.csv", index=False)
    b["book_sanity"].to_csv(run / "book_sanity.csv", index=False)

    # H-M1
    summaries, edges = [], []
    for n in names(cfg):
        s, e, _ = ceiling.moves(n, load(f"candles_{n}.parquet"), cfg)
        summaries.append(s), edges.append(e)
    ceil = ceiling.p_star_table(pd.concat(summaries, ignore_index=True), cost)
    ceil.to_csv(run / "ceiling_by_instrument.csv", index=False)
    pd.concat(edges).to_csv(run / "regime_edges.csv", index=False)
    crit1 = ceiling.criterion(ceil, cfg)
    crit1.to_csv(run / "ceiling_criterion.csv", index=False)

    # H-M3
    rates = load("rates.parquet")
    fund_d, fund_m = zip(*[carry.funding_summary(p, rates, cfg) for p in cfg["perpetual"]])
    fund_d, fund_m = pd.concat(fund_d), pd.concat(fund_m)
    fund_m.to_csv(run / "carry_funding.csv", index=False)
    fund_d.to_csv(run / "carry_funding_daily.csv", index=False)
    implied = pd.concat([carry.implied_rates(n, s, rates) for n, s in cfg["carry"]["spot"].items()], ignore_index=True)
    implied.to_csv(run / "carry_implied_rate.csv", index=False)
    margins = inst.set_index("name")["margin_frac"].to_dict()
    pvq, pvq_nodiv = [], []
    for perp, q in cfg["carry"]["pairs"].items():
        cb = {br: float(cost[(cost["instrument"] == perp) & (cost["broker"] == br)]["taker_taker"].iloc[0] +
                        cost[(cost["instrument"] == q) & (cost["broker"] == br)]["taker_taker"].iloc[0])
              for br in cfg["costs"]["broker_scenarios"]}
        pvq.append(carry.perp_vs_quarterly(perp, q, cfg, margins, cb, rates))
        pvq_nodiv.append(carry.perp_vs_quarterly(perp, q, cfg, margins, cb, rates, with_dividends=False))
    pvq, pvq_nodiv = pd.concat(pvq, ignore_index=True), pd.concat(pvq_nodiv, ignore_index=True)
    pvq.to_csv(run / "carry_perp_vs_quarterly.csv", index=False)
    pvq_nodiv.to_csv(run / "carry_perp_vs_quarterly_no_dividend_adj.csv", index=False)
    crit3 = []
    for (pair, with_div), part in pd.concat([pvq.assign(dividend_adj_in_pnl=True),
                                             pvq_nodiv.assign(dividend_adj_in_pnl=False)]).groupby(["pair", "dividend_adj_in_pnl"]):
        for br in (cfg["costs"]["base_broker"], "b0"):
            r = carry.criterion_months(part, f"ret_ann_pct_{br}", cfg, cfg["periods"]["halves_split"])
            adv = part["adv_min_rub"].median()
            crit3.append({"test": "perp_vs_quarterly", "pair": pair, "dividend_adj_in_pnl": with_div, "broker": br, **r, "median_adv_min_rub": adv,
                          "capacity_rub": cfg["carry"]["max_adv_share"] * adv,
                          "capacity_ok": cfg["carry"]["max_adv_share"] * adv >= cfg["carry"]["capacity_rub"],
                          "mean_ret_ann_pct": float(part[f"ret_ann_pct_{br}"].mean()),
                          "median_ret_ann_pct": float(part[f"ret_ann_pct_{br}"].median())})
    crit3 = pd.DataFrame(crit3)
    crit3["interesting"] = crit3["interesting_return"] & crit3["capacity_ok"] & crit3["dividend_adj_in_pnl"]
    crit3.to_csv(run / "carry_criterion.csv", index=False)

    cmp = compare.compare(cfg, cost, ceil, b["book_ic"])
    cmp.to_csv(run / "compare_bybit.csv", index=False)
    figs = plots(run, ceil, cost, fund_m, implied, cmp, b["book_ic"], cfg)

    k1, k2 = cfg["ceiling"]["criterion"], cfg["book"]["criterion"]
    ic250 = b["book_ic"][(b["book_ic"]["buffer_ms"] == k2["buffer_ms"]) & (b["book_ic"]["feature"] == "obi_l1")]
    e05 = econ[econ["broker"] == k2["broker"]]
    decisions = {
        "H-M1": {"criterion": f"p* <= 0.55, maker-taker, broker {k1['broker']}, h <= 60 min, regime all, H1 and H2",
                 "passing_cells": crit1[crit1["pass"]][["instrument", "horizon_min", "H1", "H2"]].to_dict("records"),
                 "interesting": bool(crit1["pass"].any())},
        "H-M2": {"criterion": f"IC >= 0.05 at 250 ms and > 0 in >= 80% days; net per trade > 0 (maker-taker, {k2['broker']})",
                 "days": 1, "ic_ge_005_instruments": sorted(ic250[ic250["ic"] >= k2["ic_min"]]["instrument"].unique().tolist()),
                 "share_days_testable": False,
                 "net_mt_positive": e05[e05["net_mt_bps"] > 0][["instrument", "horizon", "gross_bps", "net_mt_bps"]].to_dict("records"),
                 "interesting": "not testable on one day (share of days); economics shown descriptively"},
        "H-M3": {"criterion": "monthly net return on capital >= RUSFAR + 3 pp in >= 50% of months, capacity >= 10 mn RUB; "
                           "only rows with the dividend adjustment in P&L count",
                 "rows": crit3.to_dict("records"), "interesting": bool(crit3["interesting"].any())},
    }
    (run / "decisions.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    manifest = {"utc": now_utc(), "run": run.name, "freeze": frozen, "config": hashes, "code_sha256": code_sha256(),
                "git": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
                "python": platform.python_version(), "plots": figs,
                "files": {p.name: sha256_file(p) for p in sorted(run.glob("*.csv"))}}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")

    (DOCS / "cost_model.md").write_text(
        "# Модель издержек MOEX (Stage M1)\n\n"
        f"Источник тарифов: {cfg['costs']['tariff_source']}. Брокер (базовый, `{cfg['costs']['base_broker']}`): Финам — "
        f"0,45 руб. за контракт за сторону + {cfg['costs']['broker_monthly_fee_rub']} руб./мес. (тариф «Инвестор»; «Единый дневной» — "
        f"0,45 руб. + 177 руб./мес.), {cfg['costs']['broker_source']}; абонплата не входит в б.п. за круг и учитывается в лесенке капитала. "
        "Finam Trade API (api.finam.ru): REST/gRPC, свечи, стакан L2, заявки; доступ по токену из личного кабинета, "
        "отдельная плата на странице не указана. Мейкер платит 0, тейкер — % от стоимости контракта по группе; "
        "брокер — сетка сценариев за сторону; полуспред — медиана котируемого спреда / 2 по бесплатному ордерлогу 01.10.2024, "
        "переведённая в тики и применённая к цене май–июль 2026; на мейкер-стороне спред не платится (как в Stage 4). "
        "Влияние на цену: медианная глубина лучшей котировки — в `book_spread.csv`; позиции до неё — без импакта. "
        "Сбор за исполнение на экспирации (`execution_fee_bps`) — только если позиция доживает до экспирации.\n\n"
        f"Прогон `runs/stageM1/{run.name}`.\n\n" + md(cost[cost["broker"].isin(["b0", cfg["costs"]["base_broker"], "b_rub0.65", "b_rub0.9", "b_rub1.2", "b_pct0.025"])][
            ["instrument", "group", "broker", "value_rub", "taker_fee_bps", "broker_bps_side", "half_spread_bps",
             "taker_taker", "maker_taker", "maker_maker"]], 3) +
        "\n\nBybit BTCUSDT для сравнения: 11 / 7,5 / 4 б.п. за круг (VIP0) + спред 0,012 б.п. (Stage 4).\n", encoding="utf-8")
    log_attempt("run", f"M1 descriptive screening ({what})", f"done {run.name}")
