"""Step 3: rebuild each settled funding rate from 1-minute premium-index candles and check it (dev only).

Bybit docs: F = clamp(P + clamp(I - P, -0.05%, 0.05%), lower, upper), P = linearly weighted mean of the
minute premium index since the previous settlement, I = 0.03%/day scaled to the interval.
"""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import md, CLEAN, FIG, REPORTS, log_attempt, window

BP = 1e4


def minute_array(df: pd.DataFrame, col: str, t0: pd.Timestamp, t1: pd.Timestamp) -> np.ndarray:
    """Dense array on the minute grid [t0, t1), NaN where the candle is missing."""
    n = int((t1 - t0) / pd.Timedelta(minutes=1))
    out = np.full(n, np.nan)
    idx = ((df["ts"] - t0) // pd.Timedelta(minutes=1)).to_numpy()
    ok = (idx >= 0) & (idx < n)
    out[idx[ok]] = df[col].to_numpy()[ok]
    return out


def weighted_premium(prem: np.ndarray, end_idx: int, n: int, weights: str, upto: int | None = None) -> float:
    """Weighted mean of prem[end_idx-n : end_idx-n+upto] with Bybit weights 1..n (or flat); NaN if >5% missing."""
    upto = n if upto is None else upto
    lo = end_idx - n
    if lo < 0 or upto <= 0:
        return np.nan
    seg = prem[lo:lo + upto]
    w = np.arange(1, upto + 1, dtype=float) if weights == "linear" else np.ones(upto)
    ok = ~np.isnan(seg)
    if ok.mean() < 0.95:
        return np.nan
    return float(np.dot(seg[ok], w[ok]) / w[ok].sum())


def formula(P: float, interval_min: int, upper: float, lower: float, cfg: dict[str, Any]) -> float:
    rc = cfg["reconstruction"]
    I = rc["interest_rate_per_day"] * interval_min / 1440
    return float(np.clip(P + np.clip(I - P, -rc["clamp"], rc["clamp"]), lower, upper))


def rebuild(cfg: dict[str, Any], t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    fund = pd.read_parquet(CLEAN / "funding.parquet")
    fund = fund[(fund.ts >= t0) & (fund.ts < t1)]
    rows = []
    for sym, f in fund.groupby("symbol"):
        prem = pd.read_parquet(CLEAN / "kline" / "premium" / f"{sym}.parquet")
        arrs = {c: minute_array(prem, c, t0, t1) for c in ("open", "close")}
        end_idx = ((f["ts"] - t0) // pd.Timedelta(minutes=1)).to_numpy()
        for name, v in cfg["reconstruction"]["variants"].items():
            for (_, r), e in zip(f.iterrows(), end_idx):
                P = weighted_premium(arrs[v["price"]], int(e), int(r.interval_min), v["weights"])
                rec = formula(P, int(r.interval_min), r.upper, r.lower, cfg) if np.isfinite(P) else np.nan
                rows.append((sym, r.ts, int(r.interval_min), name, r.rate, rec, P, bool(r.at_bound)))
    return pd.DataFrame(rows, columns=["symbol", "ts", "interval_min", "variant", "actual", "recon", "P", "at_bound"])


def metrics(g: pd.DataFrame, tight: float) -> pd.Series:
    g = g.dropna(subset=["recon"])
    err = (g["recon"] - g["actual"]).abs() * BP
    corr = g["recon"].corr(g["actual"]) if g["actual"].std() > 0 and g["recon"].std() > 0 else np.nan
    return pd.Series({"n": len(g), "median_abs_err_bp": err.median(), "p95_abs_err_bp": err.quantile(0.95),
                      "corr": corr, "share_err_le_tight": (err <= tight).mean()})


def run(cfg: dict[str, Any]) -> None:
    t0, t1 = window(cfg, "dev")
    gate = cfg["reconstruction"]["gate"]
    rec = rebuild(cfg, t0, t1)
    rec.to_parquet(CLEAN / "reconstruction_dev.parquet", index=False)
    by_sym = rec.groupby(["variant", "symbol"]).apply(metrics, gate["tight_err_bp"], include_groups=False).reset_index()
    by_int = rec.groupby(["variant", "symbol", "interval_min"]).apply(metrics, gate["tight_err_bp"], include_groups=False).reset_index()
    by_sym["pass"] = (by_sym.median_abs_err_bp <= gate["max_median_abs_err_bp"]) & (by_sym["corr"] >= gate["min_corr"])
    share = by_sym.groupby("variant")["pass"].mean()
    for v, s in share.items():
        log_attempt("reconstruction", v, "dev", f"share_symbols_pass={s:.3f}")
    best = share.idxmax()
    passed = bool(share[best] >= gate["min_share_symbols"])
    main = cfg["reconstruction"]["main_variant"]
    by_sym.to_csv(REPORTS / "reconstruction_by_symbol.csv", index=False)
    by_int.to_csv(REPORTS / "reconstruction_by_interval.csv", index=False)

    # where does it diverge? (best variant)
    b = rec[rec.variant == best].dropna(subset=["recon"]).copy()
    b["abs_err_bp"] = (b.recon - b.actual).abs() * BP
    I = cfg["reconstruction"]["interest_rate_per_day"] * b.interval_min / 1440
    b["regime"] = np.where(b.at_bound, "at bound", np.where((b.actual - I).abs() < 1e-9, "clamped to I", "premium-driven"))
    split = b.groupby("regime").abs_err_bp.describe(percentiles=[0.5, 0.95])[["count", "50%", "95%"]]
    split_int = b.groupby("interval_min").abs_err_bp.describe(percentiles=[0.5, 0.95])[["count", "50%", "95%"]]
    pooled = rec.groupby("variant").apply(metrics, gate["tight_err_bp"], include_groups=False)
    missing = rec[rec.variant == best].recon.isna().mean()

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].hist(np.clip(b.abs_err_bp, 0, 5), bins=100, color="#3b6ea5")
    ax[0].set(yscale="log", xlabel="|восстановленный − фактический|, б.п. (обрезано на 5)", ylabel="число расчётов",
              title=f"Ошибка восстановления ({best})")
    ax[1].scatter(b.actual * BP, b.recon * BP, s=2, alpha=0.3, color="#3b6ea5")
    lim = np.nanpercentile(np.abs(b.actual * BP), 99.9)
    ax[1].plot([-lim, lim], [-lim, lim], color="#c44", lw=0.8)
    ax[1].set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="фактический, б.п.", ylabel="восстановленный, б.п.",
              title="Восстановленный против фактического")
    fig.tight_layout()
    fig.savefig(FIG / "reconstruction_error.png", dpi=120)
    plt.close(fig)

    top = by_sym[by_sym.variant == best].sort_values("median_abs_err_bp")
    text = f"""# Восстановление фандинга из минутного премиум-индекса

Период: разработка, {t0:%Y-%m-%d} — {t1:%Y-%m-%d}. Контрольный период не использовался.
Формула (сверена с документацией, см. `doc_check.md`): `F = clamp(P + clamp(I − P, −0,05%, +0,05%), нижняя, верхняя)`,
`P` — среднее минутного премиум-индекса с весами 1…N (N = число минут с прошлого расчёта), `I = 0,03%/сутки × интервал`.
Границы — текущие из `instruments-info` (истории границ нет). Расчёт пропускается, если в окне нет > 5% минут
(доля пропущенных расчётов у лучшего варианта: {missing:.1%}).

## Гейт
Порог: у ≥ {gate['min_share_symbols']:.0%} символов медианная |ошибка| ≤ {gate['max_median_abs_err_bp']} б.п. и корреляция ≥ {gate['min_corr']}.

| вариант | доля символов, прошедших порог |
|---|---|
""" + "\n".join(f"| {v}{' (основной)' if v == main else ''} | {s:.1%} |" for v, s in share.items()) + f"""

Испробовано вариантов: {len(share)} (все в `logs/attempts.csv`). Для гейта взят лучший вариант на разработке: **{best}**.

**Гейт {'ПРОЙДЕН' if passed else 'НЕ ПРОЙДЕН'}.**
{'' if passed else 'Минутную историю надёжно восстановить не удалось; шаг 5 пропускается. Для внутрипериодных данных нужна живая запись (метод 2).'}

## Сводно по всем расчётам (все символы)
{md(pooled.round(4))}

## Где расходится (вариант {best})
Режим: «clamped to I» — фактический фандинг равен процентной ставке (премиум внутри коридора);
«at bound» — упёрся в текущую границу; остальное — «premium-driven».

{md(split.round(3))}

По интервалам (минуты):

{md(split_int.round(3))}

## По символам (вариант {best})
{md(top.drop(columns='variant').round(4), index=False)}

Полные таблицы: `reports/reconstruction_by_symbol.csv`, `reports/reconstruction_by_interval.csv` (по каждому интервалу отдельно).

![ошибка](figures/reconstruction_error.png)
"""
    (REPORTS / "reconstruction.md").write_text(text, encoding="utf-8")
    (CLEAN / "gate.txt").write_text(f"{'PASS' if passed else 'FAIL'} {best}\n", encoding="utf-8")
    print(text[:3000])
