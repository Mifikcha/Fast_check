"""Figures and the results report rebuilt from the run tables (`report --run <path>`); `verdict` -> reports/VERDICT_T1A.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import REPORTS, md

C = {"T": "#2f5d8a", "B1": "#c0803a", "B2": "#7a9a5a", "bybit": "#a04060"}


def _weekly(run: Path, name: str, ex: str = "binance") -> pd.DataFrame:
    parts = [pd.read_csv(p, parse_dates=["t"]) for s in ("dev", "holdout") if (p := run / f"weekly_{name}_{ex}_{s}.csv").exists()]
    return pd.concat(parts, ignore_index=True).sort_values("t") if parts else pd.DataFrame()


def figures(cfg: dict[str, Any], run: Path) -> list[str]:
    fig_dir = run / "figures"
    fig_dir.mkdir(exist_ok=True)
    made = []
    hold = pd.Timestamp(cfg["segments"]["holdout"][0], tz="UTC")

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=120)
        plt.close(fig)
        made.append(name)

    # 1 cumulative
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for n in ("T", "B1", "B2"):
        w = _weekly(run, n)
        if len(w):
            ax.plot(w["t"], np.cumprod(1 + w["r"]), label=n, color=C[n], lw=1.2 if n == "T" else 0.9)
    ax.axvline(hold, color="#999", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_title("Капитал (лог-шкала), Binance, σ* = 20%, 100 000 USD; пунктир — начало контроля", fontsize=9)
    ax.legend(fontsize=8)
    save(fig, "1_cumulative.png")
    # 2 by year
    by = pd.read_csv(run / "by_year.csv")
    by = by[by["exchange"] == "binance"].pivot(index="year", columns="variant", values="return")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    xs = np.arange(len(by))
    for i, n in enumerate([c for c in ("T", "B1", "B2") if c in by]):
        ax.bar(xs + (i - 1) * 0.27, by[n], 0.27, label=n, color=C[n])
    ax.set_xticks(xs, by.index)
    ax.axhline(0, color="#444", lw=0.6)
    ax.set_title("Доходность по календарным годам (Binance)", fontsize=9)
    ax.legend(fontsize=8)
    save(fig, "2_by_year.png")
    # 3 attribution
    at = pd.read_csv(run / "attribution.csv")
    at = at[(at["variant"] == "T") & (at["exchange"] == "binance")].set_index("seg")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cols = ["price_pa", "funding_pa", "fee_pa", "spread_pa", "impact_pa"]
    sign = np.array([1, 1, -1, -1, -1])
    (at[cols] * sign).plot.bar(ax=ax, color=["#2f5d8a", "#c0803a", "#999", "#bbb", "#ddd"])
    ax.axhline(0, color="#444", lw=0.6)
    ax.set_title("T: разложение годовой доходности (цена, фандинг, комиссии, спред, импакт)", fontsize=9)
    ax.legend(["цена", "фандинг", "комиссии", "спред", "импакт"], fontsize=7)
    save(fig, "3_attribution.png")
    # 4 sensitivity
    cs = pd.read_csv(run / "cost_sensitivity.csv").pivot(index="scenario", columns="seg", values="apr")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    cs.plot.barh(ax=ax)
    ax.axvline(0, color="#444", lw=0.6)
    ax.set_title("T: годовая доходность при разных издержках и задержке", fontsize=9)
    save(fig, "4_sensitivity.png")
    # 5 Binance vs Bybit
    wb, wy = _weekly(run, "T"), _weekly(run, "T", "bybit")
    if len(wy):
        common = wb.set_index("t")["r"].reindex(wy["t"])
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(wy["t"], np.cumprod(1 + common.to_numpy()), color=C["T"], label="Binance (те же недели)")
        ax.plot(wy["t"], np.cumprod(1 + wy["r"].to_numpy()), color=C["bybit"], label="Bybit (80 символов F2)")
        ax.axvline(hold, color="#999", ls="--", lw=0.8)
        ax.set_title("T на двух биржах", fontsize=9)
        ax.legend(fontsize=8)
        save(fig, "5_binance_vs_bybit.png")
    # 6 risk ladder
    rl = pd.concat([pd.read_csv(p) for p in sorted(run.glob("ladder_risk_*.csv"))])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for seg, g in rl.groupby("seg"):
        ax[0].plot(g["target_vol"], g["apr"], marker="o", label=seg)
        ax[1].plot(g["target_vol"], g["max_dd"], marker="o", label=seg)
    ax[0].set_title("годовая доходность", fontsize=9)
    ax[1].set_title("максимальная просадка", fontsize=9)
    for a in ax:
        a.set_xlabel("цель σ*")
        a.legend(fontsize=7)
    save(fig, "6_risk_ladder.png")
    # 7 capital ladder
    for seg in ("dev", "holdout"):
        p = run / f"ladder_capital_{seg}.csv"
        if not p.exists():
            continue
        cl = pd.read_csv(p).pivot(index="capital", columns="target_vol", values="apr")
        fig, ax = plt.subplots(figsize=(7, 4.2))
        im = ax.imshow(cl.to_numpy(), cmap="RdBu", vmin=-0.5, vmax=0.5, aspect="auto")
        ax.set_xticks(range(len(cl.columns)), [f"{c:.0%}" for c in cl.columns])
        ax.set_yticks(range(len(cl.index)), [f"{c:,.0f}" for c in cl.index])
        for i in range(cl.shape[0]):
            for j in range(cl.shape[1]):
                ax.text(j, i, f"{cl.iat[i, j]:.0%}", ha="center", va="center", fontsize=6)
        fig.colorbar(im, ax=ax)
        ax.set_title(f"Лесенка капитала: годовая доходность ({seg})", fontsize=9)
        save(fig, f"7_capital_ladder_{seg}.png")
    return made


def report(cfg: dict[str, Any], run: Path) -> None:
    figs = figures(cfg, run)
    segs = [s for s in ("dev", "holdout", "all") if (run / f"summary_{s}.csv").exists()]
    keep = ["variant", "exchange", "n", "mean_w", "median_w", "nw_t", "apr", "sharpe", "sortino", "vol", "max_dd", "worst_week",
            "worst_4w", "share_positive_weeks", "apr_ex_top3", "apr_ex_top10", "funding_pa", "turnover_pa", "ci90_mean_lo", "ci90_mean_hi"]
    parts = [f"# Stage T1 — таблицы прогона `{run.name}`\n\nСобрано из CSV прогона командой `report`. Доли, не проценты.\n"]
    for s in segs:
        parts.append(f"## Сводка: {s}\n\n{md(pd.read_csv(run / f'summary_{s}.csv')[keep], digits=3)}\n")
    for name in ("cost_sensitivity", "by_year", "by_regime", "attribution", "alpha_beta", "leave_one_out"):
        if (run / f"{name}.csv").exists():
            parts.append(f"## {name}\n\n{md(pd.read_csv(run / f'{name}.csv'), digits=3)}\n")
    for s in segs:
        for name in ("holm", "ladder_risk"):
            if (run / f"{name}_{s}.csv").exists():
                parts.append(f"## {name}_{s}\n\n{md(pd.read_csv(run / f'{name}_{s}.csv'), digits=3)}\n")
    parts += [f"![{f}]({run.name}/figures/{f})" for f in figs]
    (run / "results_T1.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"written {run / 'results_T1.md'}; figures: {figs}")


def verdict(cfg: dict[str, Any], run: Path) -> None:
    from .verdict_text import write
    write(cfg, run, json.loads((run / "decisions_full.json").read_text(encoding="utf-8")))
