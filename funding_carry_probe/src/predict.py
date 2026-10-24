"""Step 5 (only if the reconstruction gate passed): does intra-period information predict the next funding?

Target: next settled funding per hour (bp/h). Decision time tau = t_k + frac x (t_{k+1} - t_k); features use
only data with time stamp < tau (premium candles that closed before tau). Simple models only.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .common import md, CLEAN, LOGS, REPORTS, log_attempt, now_utc, window
from .reconstruct import formula, minute_array, weighted_premium

BP = 1e4


def features(cfg: dict[str, Any], t0: pd.Timestamp, t1: pd.Timestamp, frac: float) -> pd.DataFrame:
    fund = pd.read_parquet(CLEAN / "funding.parquet")
    fund = fund[(fund.ts >= t0) & (fund.ts < t1)]
    rows = []
    for sym, f in fund.groupby("symbol"):
        f = f.reset_index(drop=True)
        prem = pd.read_parquet(CLEAN / "kline" / "premium" / f"{sym}.parquet")
        close = minute_array(prem, "close", t0, t1)
        rph = f.rate_per_h.to_numpy() * BP
        ma = {k: f.rate_per_h.rolling(k, min_periods=k).mean().to_numpy() * BP for k in cfg["predictability"]["k"]}
        bar = ((f.ts - t0) // pd.Timedelta(minutes=1)).to_numpy()
        for k in range(len(f) - 1):
            n_next = int(f.interval_min[k + 1])
            seen = int(np.floor(frac * n_next))            # minutes of the next period whose candle has closed
            end_next = int(bar[k + 1])
            # the candle starting at minute m closes at m+1; at tau = start + seen we know candles 0..seen-1
            cur = close[end_next - n_next + seen - 1] if seen > 0 else close[int(bar[k]) - 1]
            P = weighted_premium(close, end_next, n_next, "linear", upto=seen) if seen > 0 else np.nan
            implied = formula(P, n_next, f.upper[k], f.lower[k], cfg) / (n_next / 60) * BP if np.isfinite(P) else np.nan
            rows.append({"symbol": sym, "ts": f.ts[k + 1], "y": rph[k + 1], "last": rph[k],
                         **{f"ma{k_}": ma[k_][k] for k_ in ma},
                         "prem_now_bp": cur * BP, "implied_partial": implied})
    return pd.DataFrame(rows).dropna(subset=["y", "last"])


def walk_forward_ridge(df: pd.DataFrame, cols: list[str], win: int, alpha: float, refit: int = 50) -> np.ndarray:
    """Per symbol, time-ordered: predict point i from a model fit on [i-win, i). No shuffling."""
    pred = np.full(len(df), np.nan)
    for _, g in df.groupby("symbol"):
        idx = g.index.to_numpy()
        X, y = g[cols].to_numpy(), g["y"].to_numpy()
        model = None
        for j in range(len(g)):
            if j >= 50 and (model is None or j % refit == 0):
                lo = max(0, j - win)
                ok = ~np.isnan(X[lo:j]).any(axis=1)
                if ok.sum() >= 30:
                    model = Ridge(alpha=alpha).fit(X[lo:j][ok], y[lo:j][ok])
            if model is not None and not np.isnan(X[j]).any():
                pred[idx[j]] = model.predict(X[j:j + 1])[0]   # df has a 0..n-1 index
    return pred


def score(df: pd.DataFrame, pred_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.dropna(subset=pred_cols + ["y"])
    sst = ((d.y - d.y.mean()) ** 2).sum()
    pooled = pd.DataFrame({c: {"r2": 1 - ((d.y - d[c]) ** 2).sum() / sst, "mae_bp_h": (d.y - d[c]).abs().mean()} for c in pred_cols}).T
    per = d.groupby("symbol").apply(lambda g: pd.Series({c: ((g.y - g[c]) ** 2).mean() for c in pred_cols}), include_groups=False)
    return pooled, per


def predictions(cfg, t0, t1, frac):
    pc = cfg["predictability"]
    df = features(cfg, t0, t1, frac).reset_index(drop=True)
    cols = ["last"] + [f"ma{k}" for k in pc["k"]] + ["prem_now_bp"] + (["implied_partial"] if frac > 0 else [])
    df["p_base"] = df["last"]
    for k in pc["k"]:
        df[f"p_ma{k}"] = df[f"ma{k}"]
    if frac > 0:
        df["p_intra"] = df["implied_partial"]
    df["p_ridge"] = walk_forward_ridge(df, cols, pc["train_window_settlements"], pc["ridge_alpha"])
    return df, [c for c in df if c.startswith("p_")]


def run_dev(cfg: dict[str, Any]) -> None:
    if not (CLEAN / "gate.txt").read_text().startswith("PASS"):
        raise SystemExit("reconstruction gate failed: step 5 is skipped by the frozen protocol")
    t0, t1 = window(cfg, "dev")
    chosen, parts = {}, []
    for frac in cfg["predictability"]["horizons_frac"]:
        df, preds = predictions(cfg, t0, t1, frac)
        pooled, _ = score(df, preds)
        for c in preds:
            log_attempt("predict", f"{c} frac={frac}", "dev", f"r2={pooled.at[c, 'r2']:.4f}")
        cands = pooled.drop(index="p_base")
        chosen[str(frac)] = cands.r2.idxmax()
        parts.append(f"### Доля периода {frac:.1%} (разработка)\n\n{md(pooled.round(4))}\n")
    (LOGS / "predict_selected.json").write_text(json.dumps({"utc": now_utc(), "chosen": chosen}, indent=1), encoding="utf-8")
    (REPORTS / "predictability_dev.md").write_text("\n".join(parts), encoding="utf-8")
    print(chosen)


def run_holdout(cfg: dict[str, Any]) -> dict[str, Any]:
    t0, t1 = window(cfg, "holdout")
    chosen = json.loads((LOGS / "predict_selected.json").read_text(encoding="utf-8"))["chosen"]
    res, parts = {}, []
    for frac in cfg["predictability"]["horizons_frac"]:
        df, preds = predictions(cfg, t0, t1, frac)   # ridge keeps walking forward inside the holdout, no refit on future
        m = chosen[str(frac)]
        pooled, per = score(df, ["p_base", m])
        gain = pooled.at[m, "r2"] - pooled.at["p_base", "r2"]
        better = float((per[m] < per["p_base"]).mean())
        res[str(frac)] = {"model": m, "r2_base": pooled.at["p_base", "r2"], "r2_model": pooled.at[m, "r2"], "r2_gain": gain,
                          "mae_base": pooled.at["p_base", "mae_bp_h"], "mae_model": pooled.at[m, "mae_bp_h"], "share_symbols_better": better}
        log_attempt("predict", f"{m} frac={frac}", "holdout", f"gain={gain:.4f} better={better:.2f}")
        parts.append(f"| {frac:.1%} | {m} | {pooled.at['p_base', 'r2']:.4f} | {pooled.at[m, 'r2']:.4f} | {gain:+.4f} | "
                     f"{pooled.at['p_base', 'mae_bp_h'] * 8:.3f} | {pooled.at[m, 'mae_bp_h'] * 8:.3f} | {better:.0%} |")
    (LOGS / "predict_holdout.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    dev = (REPORTS / "predictability_dev.md").read_text(encoding="utf-8")
    text = ("# Помогает ли внутрипериодная информация предсказывать следующий фандинг\n\n"
            "Цель — следующий расчётный фандинг в б.п. в час. Базовый прогноз — последнее расчётное значение (персистентность).\n"
            "R² вне выборки — доля объяснённой дисперсии (1 = идеально, 0 = не лучше среднего). Ridge — линейная модель со штрафом "
            "на размер коэффициентов, обучение скользящим окном 500 расчётов назад по каждому символу, без перемешивания.\n"
            "При 87,5% периода прогноз почти тривиален (известно 7/8 взвешенного среднего); интересны 0% и 50%.\n\n"
            "## Контрольный период (замороженная модель, выбрана на разработке)\n\n"
            "| доля периода | модель | R² базовый | R² модели | прирост | MAE базовый, б.п. за 8 ч | MAE модели, б.п. за 8 ч | доля символов, где лучше |\n"
            "|---|---|---|---|---|---|---|---|\n" + "\n".join(parts) + "\n\n## Разработка (все предикторы)\n\n" + dev)
    (REPORTS / "predictability.md").write_text(text, encoding="utf-8")
    print(text[:2500])
    return res
