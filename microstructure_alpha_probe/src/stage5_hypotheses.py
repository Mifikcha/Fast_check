"""Stage 5 hypotheses H1-H6 and H8 on the archive grid; development run and the one-time holdout run.

Each step writes immutable tables to ``runs/stage5/<UTC>/parts/``; dev and holdout never share a file.
Choices that the holdout reuses (baseline OBI, best OFI variant, hyperparameters) are written by the
dev run to ``parts/selection_dev.json`` and only read afterwards.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import lfilter

from . import stage5_archive as archive
from .config import PROJECT_ROOT
from .io_utils import atomic_write_dataframe, atomic_write_json, git_commit
from .stage5_protocol import STAGE5_RUNS, code_sha256
from .stage5_signals import (
    build_symbol_grids, daily_ic, feature_names, ic_pairs, last_index, load_grid, spearman, target_name,
)
from .statistics import hac_mean_inference


# --------------------------------------------------------------------------- run folder and parts

def log(message: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {message}", flush=True)


def new_run(smoke: bool) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = STAGE5_RUNS / (stamp + ("_smoke" if smoke else ""))
    (run / "parts").mkdir(parents=True, exist_ok=False)
    return run


def write_part(run: Path, name: str, value: Any) -> Path:
    path = run / "parts" / name
    if path.exists():
        raise FileExistsError(f"immutable part already exists: {path}")
    if isinstance(value, pd.DataFrame):
        if name.endswith(".parquet"):
            atomic_write_dataframe(value, path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            value.to_csv(path, index=False)
    else:
        atomic_write_json(value, path)
    return path


def read_part(run: Path, name: str) -> Any:
    path = run / "parts" / name
    if not path.exists():
        return None
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith(".csv"):
        return pd.read_csv(path) if path.stat().st_size > 2 else pd.DataFrame()
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- statistics helpers

def nw(values: Any, lags: int) -> dict[str, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    r = hac_mean_inference(v, max_lag=min(lags, max(len(v) - 3, 0)))
    return {"mean": r["estimate"], "t": r["t_hac"], "p": r["p_value_hac"], "n_days": len(v),
            "share_pos": float((v > 0).mean()) if len(v) else np.nan}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    items = sorted(((p, k) for k, p in pvalues.items() if np.isfinite(p)))
    m, running, out = len(items), 0.0, {k: np.nan for k in pvalues}
    for rank, (p, key) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        out[key] = running
    return out


def one_sided(t: float) -> float:
    return float(stats.norm.sf(t)) if np.isfinite(t) else np.nan


def summarize(frame: pd.DataFrame, value: str, keys: list[str], lags: int, *, pooled_label: str | None = None) -> pd.DataFrame:
    """Per group: daily series (mean over symbols when 'symbol' is not a key) -> NW mean, t, share > 0."""
    data = frame if pooled_label is None else frame.assign(symbol=pooled_label)
    rows = []
    for key, group in data.groupby(keys, sort=False):
        series = group.groupby("day")[value].mean().sort_index()
        rows.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))), **nw(series.to_numpy(), lags)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- data preparation

def tick_sizes(section: dict[str, Any]) -> dict[str, float]:
    universe = pd.read_csv(PROJECT_ROOT / section["symbols"]["stage4_run"] / "universe.csv")
    return dict(zip(universe["symbol"], universe["tick_size"].astype(float)))


def included(quality: pd.DataFrame) -> dict[str, list[str]]:
    ok = quality[~quality["excluded"]]
    return {s: sorted(g["day"].tolist()) for s, g in ok.groupby("symbol")}


def _grid_job(args: tuple) -> str:
    section, symbol, days, prior = args
    build_symbol_grids(section, symbol, days, prior_days=prior)
    return symbol


def build_grids(section: dict[str, Any], sym_days: dict[str, list[str]], prior: dict[str, list[str]], workers: int) -> None:
    jobs = [(section, s, d, prior.get(s, [])) for s, d in sym_days.items() if d]
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        list(pool.map(_grid_job, jobs))


def _ic_job(args: tuple) -> tuple[list[dict], dict]:
    section, symbol, day, tick = args
    grid = load_grid(symbol, day)
    rows = [{"symbol": symbol, "day": day, **r} for r in daily_ic(grid, ic_pairs(section))]
    q = json.loads(archive.compact_path("ob10", symbol, day).with_suffix(".quality.json").read_text(encoding="utf-8"))
    trades = archive.load_trades(symbol, day)
    cov = grid["covered"].to_numpy(bool)
    r1 = np.diff(np.log(grid["mid"].to_numpy(float)), prepend=np.nan) * 1e4
    stats_row = {"symbol": symbol, "day": day, "messages": q["messages"], "mid_changes": float(grid["mid_changes"].iloc[0]),
                 "updates_per_mid_change": q["messages"] / max(float(grid["mid_changes"].iloc[0]), 1.0),
                 "spread_ticks_median": float(np.nanmedian(grid["spread"].to_numpy(float)[cov] / tick)),
                 "l1_size_mean": float(np.nanmean(grid["l1_size"].to_numpy(float)[cov])),
                 "trade_size_mean": float(trades["size"].mean()) if trades is not None and len(trades) else np.nan,
                 "rv_daily_bps": float(np.sqrt(np.nansum(r1[1:] ** 2))),
                 "covered_share": float(cov.mean())}
    stats_row["l1_over_trade_size"] = stats_row["l1_size_mean"] / stats_row["trade_size_mean"]
    for k in section["horizons"]["event_mid_changes"]:
        stats_row[f"elapsed_{k}ev_median_s"] = float(np.nanmedian(grid[f"elapsed_{k}ev"].to_numpy(float)))
    return rows, stats_row


def ic_table(section: dict[str, Any], sym_days: dict[str, list[str]], workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ticks = tick_sizes(section)
    jobs = [(section, s, d, ticks[s]) for s, days in sym_days.items() for d in days]
    rows, day_stats = [], []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        for r, st in pool.map(_ic_job, jobs, chunksize=2):
            rows += r
            day_stats.append(st)
    return pd.DataFrame(rows), pd.DataFrame(day_stats)


# --------------------------------------------------------------------------- H1: latency buffer

def h1_table(ic: pd.DataFrame, section: dict[str, Any], period: str) -> pd.DataFrame:
    lags = section["evaluation"]["newey_west_lags"]
    clock = [f"{h}s" for h in section["horizons"]["clock_s"]]
    sub = ic[ic["feature"].isin(feature_names(section)["obi"]) & ic["horizon"].isin(clock)]
    keys = ["symbol", "feature", "buffer_ms", "horizon"]
    table = pd.concat([summarize(sub, "ic", keys, lags), summarize(sub, "ic", keys, lags, pooled_label="ALL")])
    zero = table[table["buffer_ms"] == 0].set_index(["symbol", "feature", "horizon"])["mean"]
    table["ratio_vs_zero_buffer"] = [m / zero.get((s, f, h), np.nan) for s, f, h, m in
                                     table[["symbol", "feature", "horizon", "mean"]].itertuples(index=False)]
    return table.assign(period=period)


def h1_verdict(table: pd.DataFrame, section: dict[str, Any]) -> dict[str, Any]:
    rule, p = section["rules"]["h1"], section["primary"]
    cells = []
    for symbol in p["h1_symbols"]:
        for level in p["h1_obi_levels"]:
            row = table[(table["symbol"] == symbol) & (table["feature"] == f"obi_l{level}")
                        & (table["buffer_ms"] == section["base_latency_buffer_ms"]) & (table["horizon"] == f"{p['horizon_s']}s")]
            if row.empty:
                cells.append({"symbol": symbol, "feature": f"obi_l{level}", "pass": False, "reason": "no data"})
                continue
            r = row.iloc[0]
            ok = bool(r["ratio_vs_zero_buffer"] >= rule["min_ratio_vs_zero_buffer"] and r["share_pos"] >= rule["min_positive_day_share"])
            cells.append({"symbol": symbol, "feature": r["feature"], "mean_ic": r["mean"], "ratio": r["ratio_vs_zero_buffer"],
                          "share_pos": r["share_pos"], "t": r["t"], "pass": ok})
    passed = bool(cells) and all(c["pass"] for c in cells)
    pv = [one_sided(c.get("t", np.nan)) for c in cells]
    return {"pass": passed, "cells": cells, "p_one_sided": float(np.nanmax(pv)) if cells else np.nan}


# --------------------------------------------------------------------------- H2: OFI vs OBI (pairwise)

def primary_slice(ic: pd.DataFrame, section: dict[str, Any]) -> pd.DataFrame:
    return ic[(ic["buffer_ms"] == section["base_latency_buffer_ms"]) & (ic["horizon"] == f"{section['primary']['horizon_s']}s")]


def h2_baselines(ic_dev: pd.DataFrame, section: dict[str, Any]) -> dict[str, str]:
    prim = primary_slice(ic_dev, section)
    obi = prim[prim["feature"].isin(feature_names(section)["obi"])]
    means = obi.groupby(["symbol", "feature"])["ic"].mean().reset_index()
    return {s: g.sort_values("ic").iloc[-1]["feature"] for s, g in means.groupby("symbol")}


def h2_pairwise(ic: pd.DataFrame, baselines: dict[str, str], section: dict[str, Any], period: str) -> pd.DataFrame:
    lags = section["evaluation"]["newey_west_lags"]
    names = feature_names(section)
    piv = primary_slice(ic, section).pivot_table(index=["symbol", "day"], columns="feature", values="ic")
    base = pd.Series([piv.loc[(s, d), baselines[s]] if s in baselines else np.nan for s, d in piv.index], index=piv.index)
    rows = []
    for variant in names["ofi_scalar"] + names["tfi"]:
        diff = (piv[variant] - base).groupby(level="day").mean()
        rows.append({"variant": variant, "family": "holm" if variant in names["ofi_scalar"] else "descriptive",
                     "mean_ic_variant": float(piv[variant].groupby(level="day").mean().mean()),
                     "mean_ic_baseline": float(base.groupby(level="day").mean().mean()),
                     **{f"diff_{k}": v for k, v in nw(diff.to_numpy(), lags).items()}})
    table = pd.DataFrame(rows)
    fam = table["family"] == "holm"
    adjusted = holm(dict(zip(table.loc[fam, "variant"], table.loc[fam, "diff_p"])))
    table["diff_p_holm"] = table["variant"].map(adjusted)
    return table.assign(period=period)


def h2_best(table: pd.DataFrame, alpha: float) -> dict[str, Any]:
    fam = table[table["family"] == "holm"]
    sig = fam[(fam["diff_mean"] > 0) & (fam["diff_p_holm"] < alpha)]
    pick = (sig if len(sig) else fam).sort_values("diff_t").iloc[-1]
    return {"variant": pick["variant"], "dev_significant": bool(len(sig) > 0), "dev_t": float(pick["diff_t"]),
            "best_ic_variant": fam.sort_values("mean_ic_variant").iloc[-1]["variant"]}


# --------------------------------------------------------------------------- models (rolling 4/1/1)

def model_sets(section: dict[str, Any]) -> dict[str, list[str]]:
    n = feature_names(section)
    placebo = [f"placebo_{k}" for k in range(section["evaluation"]["placebo_features"])]
    return {"obi": n["obi"], "ofi": n["ofi_dn"] + n["sides"], "both": n["obi"] + n["ofi_dn"] + n["sides"] + placebo}


def _seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def model_frame(section: dict[str, Any], symbol: str, day: str) -> pd.DataFrame:
    """Subsampled rows with features, the scaled target z = y / (sigma sqrt h) and raw y (bps)."""
    sets = model_sets(section)
    real = sorted(set(sets["obi"] + sets["ofi"]))
    h, step = section["primary"]["horizon_s"], section["models"]["train_subsample_s"]
    y_col = target_name(section["base_latency_buffer_ms"], f"{h}s")
    g = load_grid(symbol, day, ["t", "sigma", y_col, *real])
    g = g[(g["t"] % step == 0)].reset_index(drop=True)
    g["y"] = g[y_col].astype(float)
    g["z"] = g["y"] / (g["sigma"].astype(float) * np.sqrt(h))
    # placebos: AR(1) noise with the mean lag-1 autocorrelation of the real features (same rows)
    phi = float(np.nanmean([pd.Series(g[c]).autocorr(1) for c in real]))
    phi = float(np.clip(phi if np.isfinite(phi) else 0.0, -0.99, 0.99))
    rng = np.random.default_rng(_seed("placebo", symbol, day))
    for k in range(section["evaluation"]["placebo_features"]):
        g[f"placebo_{k}"] = lfilter([1.0], [1.0, -phi], rng.standard_normal(len(g)))
    cols = sets["both"]
    keep = np.isfinite(g[cols].to_numpy(float)).all(1) & np.isfinite(g["z"]) & np.isfinite(g["y"]) & (g["sigma"] > 0)
    g = g[keep].reset_index(drop=True)
    g[cols] = g[cols].astype("float32")
    return g.assign(symbol=symbol, day=day)[["symbol", "day", "y", "z", *cols]]


def block_of(day: str, start: str, smoke_days: list[str] | None) -> int:
    if smoke_days is not None:
        return smoke_days.index(day)
    return (date.fromisoformat(day) - date.fromisoformat(start)).days // 7


def make_folds(blocks: list[int], section: dict[str, Any], smoke: bool, test_blocks: list[int] | None = None) -> list[dict[str, Any]]:
    r = section["rolling"]
    tw, vw = (1, 1) if smoke else (r["train_weeks"], r["val_weeks"])
    present = sorted(set(blocks))
    targets = test_blocks if test_blocks is not None else [b for b in present if b - tw - vw >= present[0]]
    return [{"train": list(range(k - vw - tw, k - vw)), "val": list(range(k - vw, k)), "test": k}
            for k in targets if k in present]


def hyper_grid(section: dict[str, Any]) -> list[tuple[str, Any]]:
    m = section["models"]
    return [("ridge", a) for a in m["ridge"]["alphas"]] + [("gbm", n) for n in m["gbm"]["n_estimators"]]


def fit_predict(section: dict[str, Any], kind: str, hyper: Any, X: np.ndarray, z: np.ndarray, tests: list[np.ndarray],
                threads: int = 2) -> tuple[list[np.ndarray], np.ndarray]:
    m = section["models"]
    if kind == "ridge":
        from sklearn.linear_model import HuberRegressor
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        model = HuberRegressor(epsilon=m["huber_epsilon"], alpha=float(hyper), max_iter=300).fit((X - mu) / sd, z)
        importance = np.abs(model.coef_)
        return [model.predict((T - mu) / sd) for T in tests], importance / max(importance.sum(), 1e-12)
    import lightgbm as lgb
    g = m["gbm"]
    model = lgb.LGBMRegressor(objective="huber", alpha=m["huber_epsilon"], max_depth=g["max_depth"], num_leaves=2 ** g["max_depth"],
                              n_estimators=int(hyper), learning_rate=g["learning_rate"], random_state=m["seed"],
                              n_jobs=threads, verbose=-1, importance_type="gain").fit(X, z)
    importance = model.feature_importances_.astype(float)
    return [model.predict(T) for T in tests], importance / max(importance.sum(), 1e-12)


def day_metrics(frame: pd.DataFrame, pred: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for day, idx in frame.groupby("day").indices.items():
        z, p = frame["z"].to_numpy()[idx], pred[idx]
        ic, n = spearman(p, frame["y"].to_numpy()[idx], min_n=200)
        rows.append({"day": day, "ic": ic, "sse": float(((z - p) ** 2).sum()), "sst": float((z ** 2).sum()), "n": n})
    return rows


def _frames(section: dict[str, Any], symbol: str, days: list[str]) -> pd.DataFrame:
    return pd.concat([model_frame(section, symbol, d) for d in days], ignore_index=True)


def run_fold_models(section: dict[str, Any], train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                    set_name: str, frozen: dict[str, Any] | None, threads: int = 2) -> tuple[list[dict], list[dict]]:
    """Fit every (kind, hyper) on train, pick by mean daily val IC (or use frozen), score test days."""
    cols = model_sets(section)[set_name]
    Xtr, ztr = train[cols].to_numpy(float), train["z"].to_numpy(float)
    rows, imps = [], []
    for kind in ("ridge", "gbm"):
        grid = [(k, h) for k, h in hyper_grid(section) if k == kind]
        if frozen is not None:
            grid = [(kind, frozen[kind])]
        best = None
        for _, hyper in grid:
            preds, imp = fit_predict(section, kind, hyper, Xtr, ztr, [val[cols].to_numpy(float), test[cols].to_numpy(float)], threads)
            score = np.nanmean([r["ic"] for r in day_metrics(val, preds[0])]) if len(val) else 0.0
            if best is None or (np.isfinite(score) and score > best[0]):
                best = (score if np.isfinite(score) else -np.inf, hyper, preds[1], imp)
        _, hyper, pred, imp = best
        for r in day_metrics(test, pred):
            rows.append({"set": set_name, "model": kind, "hyper": hyper, **r})
        placebo = sum(v for c, v in zip(cols, imp) if c.startswith("placebo_"))
        n_placebo = sum(c.startswith("placebo_") for c in cols)
        per_feature = (placebo / n_placebo) / ((1 - placebo) / (len(cols) - n_placebo)) if n_placebo and placebo < 1 else np.nan
        imps.append({"set": set_name, "model": kind, "hyper": hyper, "placebo_importance_share": float(placebo),
                     "placebo_vs_real_per_feature": float(per_feature),
                     "top_features": ",".join(c for _, c in sorted(zip(imp, cols), reverse=True)[:5])})
    return rows, imps


def _own_job(args: tuple) -> tuple[list[dict], list[dict]]:
    section, symbol, days, folds, block, frozen = args
    data = _frames(section, symbol, days)
    data["block"] = data["day"].map(block)
    rows, imps = [], []
    for fold in folds:
        tr, va, te = (data[data["block"].isin(fold[k] if k != "test" else [fold[k]])] for k in ("train", "val", "test"))
        if tr["day"].nunique() < max(1, len(fold["train"]) * 3 // 2) or te.empty:
            continue
        for set_name in model_sets(section):
            fz = (frozen or {}).get(f"{symbol}|{set_name}")
            r, i = run_fold_models(section, tr, va, te, set_name, fz)
            rows += [{"symbol": symbol, "fold": fold["test"], **x} for x in r]
            imps += [{"symbol": symbol, "fold": fold["test"], **x} for x in i]
    return rows, imps


def own_models(section: dict[str, Any], sym_days: dict[str, list[str]], period_days: dict[str, list[str]], start: str,
               smoke_days: list[str] | None, frozen: dict | None, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = []
    for symbol, days in sym_days.items():
        block = {d: block_of(d, start, smoke_days) for d in days}
        test_blocks = sorted({block[d] for d in period_days.get(symbol, [])})
        folds = make_folds(list(block.values()), section, smoke_days is not None, test_blocks)
        jobs.append((section, symbol, days, folds, block, frozen))
    rows, imps = [], []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        for r, i in pool.map(_own_job, jobs):
            rows += r
            imps += i
    return pd.DataFrame(rows), pd.DataFrame(imps)


def loso_models(section: dict[str, Any], sym_days: dict[str, list[str]], period_days: dict[str, list[str]], start: str,
                smoke_days: list[str] | None, frozen: dict | None) -> pd.DataFrame:
    """Leave-one-symbol-out: pooled model of the other symbols, tested on the held-out symbol."""
    if len(sym_days) < 2:
        return pd.DataFrame()
    data = pd.concat([_frames(section, s, d) for s, d in sym_days.items()], ignore_index=True)
    data["block"] = [block_of(d, start, smoke_days) for d in data["day"]]
    rows = []
    for symbol in sym_days:
        test_blocks = sorted({block_of(d, start, smoke_days) for d in period_days.get(symbol, [])})
        for fold in make_folds(data["block"].tolist(), section, smoke_days is not None, test_blocks):
            others, own = data[data["symbol"] != symbol], data[data["symbol"] == symbol]
            tr, va = others[others["block"].isin(fold["train"])], others[others["block"].isin(fold["val"])]
            te = own[own["block"] == fold["test"]]
            if tr.empty or te.empty:
                continue
            r, _ = run_fold_models(section, tr, va, te, "both", (frozen or {}).get(f"LOSO|{symbol}"), threads=8)
            rows += [{"symbol": symbol, "fold": fold["test"], **x} for x in r]
    return pd.DataFrame(rows)


def chosen_hypers(own: pd.DataFrame, loso: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Most frequently chosen hyperparameter per (symbol, set, model) in dev folds -> frozen for holdout."""
    out: dict[str, dict[str, Any]] = {}
    for (symbol, set_name, kind), g in own.drop_duplicates(["symbol", "fold", "set", "model"]).groupby(["symbol", "set", "model"]):
        out.setdefault(f"{symbol}|{set_name}", {})[kind] = Counter(g["hyper"]).most_common(1)[0][0]
    if len(loso):
        for (symbol, kind), g in loso.drop_duplicates(["symbol", "fold", "model"]).groupby(["symbol", "model"]):
            out.setdefault(f"LOSO|{symbol}", {})[kind] = Counter(g["hyper"]).most_common(1)[0][0]
    return out


def model_summary(own: pd.DataFrame, loso: pd.DataFrame, section: dict[str, Any], period: str) -> pd.DataFrame:
    """Daily IC, R2_oos vs zero and Diebold-Mariano (squared error, daily) for every set/model."""
    lags = section["evaluation"]["newey_west_lags"]
    frames = [own.assign(scheme="own")]
    if len(loso):
        frames.append(loso.assign(scheme="loso"))
    data = pd.concat(frames, ignore_index=True)
    rows = []
    for (scheme, set_name, kind), g in data.groupby(["scheme", "set", "model"]):
        for symbol, s in list(g.groupby("symbol")) + [("ALL", g)]:
            series = s.groupby("day")["ic"].mean()
            rows.append({"scheme": scheme, "set": set_name, "model": kind, "symbol": symbol,
                         "r2_oos": 1 - s["sse"].sum() / s["sst"].sum(), **{f"ic_{k}": v for k, v in nw(series, lags).items()}})
    table = pd.DataFrame(rows)
    dm = []
    own_ = data[data["scheme"] == "own"]
    for kind in ("ridge", "gbm"):
        for a, b in (("both", "obi"), ("ofi", "obi"), ("both", "ofi")):
            x = own_[(own_["model"] == kind)].pivot_table(index=["symbol", "day"], columns="set", values="sse")
            n = own_[(own_["model"] == kind)].pivot_table(index=["symbol", "day"], columns="set", values="n")
            if a not in x or b not in x:
                continue
            d = ((x[b] - x[a]) / n[a]).groupby(level="day").mean()      # > 0: a has lower loss
            dm.append({"scheme": "dm", "set": f"{a}_vs_{b}", "model": kind, "symbol": "ALL",
                       **{f"dm_{k}": v for k, v in nw(d.to_numpy(), lags).items()}})
    return pd.concat([table, pd.DataFrame(dm)], ignore_index=True).assign(period=period)


# --------------------------------------------------------------------------- H3, H4, H5 (time)

def h3_table(ic: pd.DataFrame, day_stats: pd.DataFrame, baselines: dict[str, str], best: str, section: dict[str, Any], period: str) -> pd.DataFrame:
    lags = section["evaluation"]["newey_west_lags"]
    base = section["base_latency_buffer_ms"]
    sub = ic[ic["buffer_ms"] == base]
    rows = []
    for symbol, g in sub.groupby("symbol"):
        for role, feature in (("baseline_obi", baselines.get(symbol)), ("best_ofi", best)):
            for horizon, s in g[g["feature"] == feature].groupby("horizon"):
                rows.append({"symbol": symbol, "role": role, "feature": feature, "horizon": horizon,
                             "kind": "events" if horizon.endswith("ev") else "seconds", **nw(s.sort_values("day")["ic"], lags)})
    table = pd.DataFrame(rows)
    secs = day_stats.groupby("symbol")[[c for c in day_stats if c.startswith("elapsed_")]].median()
    table["median_seconds_for_events"] = [secs.loc[s, f"elapsed_{h[:-2]}ev_median_s"] if h.endswith("ev") and s in secs.index else np.nan
                                          for s, h in table[["symbol", "horizon"]].itertuples(index=False)]
    peak = table.loc[table.groupby(["symbol", "role", "kind"])["mean"].idxmax()][["symbol", "role", "kind", "horizon"]]
    table = table.merge(peak.rename(columns={"horizon": "peak_horizon"}), on=["symbol", "role", "kind"], how="left")
    return table.assign(period=period)


def h4_table(ic: pd.DataFrame, day_stats: pd.DataFrame, section: dict[str, Any], period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    prim = primary_slice(ic, section)
    target = prim[prim["feature"] == section["primary"]["h4_feature"]][["symbol", "day", "ic"]]
    data = day_stats.merge(target, on=["symbol", "day"])
    drivers = ["updates_per_mid_change", "spread_ticks_median", "l1_over_trade_size", "rv_daily_bps"]
    by_symbol = data.groupby("symbol")[drivers + ["ic"]].mean()
    rows = []
    for d in drivers:
        rho_s, p_s = stats.spearmanr(by_symbol[d], by_symbol["ic"]) if len(by_symbol) > 2 else (np.nan, np.nan)
        rho_d, p_d = stats.spearmanr(data[d], data["ic"], nan_policy="omit") if len(data) > 2 else (np.nan, np.nan)
        within = [stats.spearmanr(g[d], g["ic"], nan_policy="omit")[0] for _, g in data.groupby("symbol") if len(g) > 4]
        rows.append({"driver": d, "rho_by_symbol": rho_s, "p_by_symbol": p_s, "n_symbols": len(by_symbol),
                     "rho_by_symbol_day": rho_d, "p_by_symbol_day": p_d, "n_symbol_days": len(data),
                     "rho_within_symbol_mean": float(np.nanmean(within)) if within else np.nan})
    return pd.DataFrame(rows).assign(period=period), by_symbol.reset_index().assign(period=period)


def h5_time(ic: pd.DataFrame, features: list[str], section: dict[str, Any], start: str, period: str) -> pd.DataFrame:
    prim = primary_slice(ic, section)
    rows = []
    for feature in features:
        f = prim[prim["feature"] == feature].copy()
        f["week"] = [block_of(d, start, None) for d in f["day"]]
        for symbol, g in list(f.groupby("symbol")) + [("ALL", f)]:
            weekly = g.groupby("week")["ic"].mean()
            days = g.groupby("day")["ic"].mean().sort_index()
            half = len(days) // 2
            rho, p = stats.spearmanr(weekly.index, weekly.values) if len(weekly) > 2 else (np.nan, np.nan)
            t, pt = stats.ttest_ind(days.iloc[:half], days.iloc[half:], equal_var=False) if half >= 2 else (np.nan, np.nan)
            rows += [{"symbol": symbol, "feature": feature, "week": int(w), "weekly_ic": v, "trend_rho": rho, "trend_p": p,
                      "half1_ic": days.iloc[:half].mean(), "half2_ic": days.iloc[half:].mean(), "halves_t": t, "halves_p": pt}
                     for w, v in weekly.items()]
    return pd.DataFrame(rows).assign(period=period)


def h5_verdict(summary: pd.DataFrame, own: pd.DataFrame, loso: pd.DataFrame, section: dict[str, Any]) -> dict[str, Any]:
    rule = section["rules"]["h5"]
    if loso is None or not len(loso):
        return {"pass": False, "reason": "no LOSO results", "p_one_sided": np.nan}
    pick = lambda s, scheme: s[(s["scheme"] == scheme) & (s["set"] == "both") & (s["model"] == "ridge") & (s["symbol"] == "ALL")]
    o, l = pick(summary, "own"), pick(summary, "loso")
    ratio = float(l["ic_mean"].iloc[0] / o["ic_mean"].iloc[0]) if len(o) and len(l) else np.nan
    share = float(l["ic_share_pos"].iloc[0]) if len(l) else np.nan
    per_symbol = summary[(summary["scheme"].isin(["own", "loso"])) & (summary["set"] == "both") & (summary["model"] == "ridge")
                         & (summary["symbol"] != "ALL")].pivot_table(index="symbol", columns="scheme", values="ic_mean")
    return {"pass": bool(ratio >= rule["min_ic_ratio_vs_own"] and share >= rule["min_positive_day_share"]),
            "ratio_loso_vs_own": ratio, "loso_share_pos": share, "p_one_sided": one_sided(float(l["ic_t"].iloc[0])) if len(l) else np.nan,
            "per_symbol": per_symbol.reset_index().to_dict("records")}


# --------------------------------------------------------------------------- H6: maker simulation

def _mid(book: dict[str, np.ndarray], at_ms: np.ndarray) -> np.ndarray:
    k = last_index(book["ts"], at_ms)
    ok = (k >= 0) & book["valid"][np.clip(k, 0, None)] & (at_ms <= book["ts"][-1] + 60_000)
    return np.where(ok, book["mid"][np.clip(k, 0, None)], np.nan)


def simulate_orders(book: dict[str, np.ndarray], trades: dict[str, np.ndarray], times_s: np.ndarray, sides: np.ndarray,
                    section: dict[str, Any], limit: int | None = None) -> list[dict[str, Any]]:
    """Passive order at the touch on ``side`` placed at t + buffer, alive ``order_lifetime_s``; one at a time.

    conservative fill: a non-RPI aggressor trade strictly through our price (sell below our bid / buy above our ask).
    soft fill: also when non-RPI aggressor volume at exactly our price exceeds the queue ahead at placement.
    """
    rule = section["rules"]["h6"]
    life = rule["order_lifetime_s"] * 1000
    buffer = section["base_latency_buffer_ms"]
    fee = section["fees_bps_per_side"]
    out, busy_until = [], -1
    tts, tside, tsize, tprice, trpi = trades["ts"], trades["side"], trades["size"], trades["price"], trades["rpi"]
    for t, d in zip(times_s, sides):
        placed = int(t) * 1000 + buffer
        if placed < busy_until or d == 0:
            continue
        k = last_index(book["ts"], np.array([placed]))[0]
        if k < 0 or not book["valid"][k]:
            continue
        price = book["bp1"][k] if d > 0 else book["ap1"][k]
        queue = book["bs1"][k] if d > 0 else book["as1"][k]
        lo, hi = np.searchsorted(tts, placed, side="right"), np.searchsorted(tts, placed + life, side="right")
        s, sz, p, rp, tt = tside[lo:hi], tsize[lo:hi], tprice[lo:hi], trpi[lo:hi], tts[lo:hi]
        hits = (s == -d) & (rp == 0)                       # aggressor on the other side, not RPI
        through = hits & ((p < price) if d > 0 else (p > price))
        at_price = np.cumsum(np.where(hits & (p == price), sz, 0.0)) > queue
        first = lambda m: int(tt[np.argmax(m)]) if m.any() else None
        cons, soft_q = first(through), first(at_price)
        soft = min(x for x in (cons, soft_q) if x is not None) if (cons or soft_q) else None
        busy_until = placed + life if cons is None else cons
        row = {"t": int(t), "side": int(d), "placed_ms": placed, "price": price, "queue_ahead": queue,
               "filled_cons": cons is not None, "filled_soft": soft is not None, "fill_ms_cons": cons, "fill_ms_soft": soft}
        for tag, fill in (("cons", cons), ("soft", soft)):
            if fill is None:
                continue
            m0 = _mid(book, np.array([fill]))[0]
            for h in rule["markouts_s"]:
                m1 = _mid(book, np.array([fill + h * 1000]))[0]
                row[f"{tag}_mo{h}_vs_price"] = d * 1e4 * (m1 - price) / price
                row[f"{tag}_mo{h}_vs_mid"] = d * 1e4 * np.log(m1 / m0)
            h = rule["pnl_markout_s"]
            m1 = _mid(book, np.array([fill + h * 1000]))[0]
            kx = last_index(book["ts"], np.array([fill + h * 1000]))[0]
            exit_touch = book["bp1"][kx] if d > 0 else book["ap1"][kx]
            row[f"{tag}_net_maker_maker"] = d * 1e4 * (m1 - price) / price - 2 * fee["maker"]
            row[f"{tag}_net_maker_taker"] = d * 1e4 * (exit_touch - price) / price - fee["maker"] - fee["taker"]
        out.append(row)
        if limit is not None and len(out) >= limit:
            break
    return out


def _h6_job(args: tuple) -> list[dict]:
    section, symbol, history_days, days = args
    rule = section["rules"]["h6"]
    q = rule["signal_quantile"]
    history = [float(np.nanquantile(np.abs(load_grid(symbol, d, ["obi_l5"])["obi_l5"].to_numpy(float)), q)) for d in history_days]
    rows = []
    for day in days:
        g = load_grid(symbol, day, ["t", "covered", rule["signal"]])
        sig = g[rule["signal"]].to_numpy(float)
        if history:
            thr = float(np.mean(history))
            b = archive.load_book(symbol, day)
            tr = archive.load_trades(symbol, day)
            if tr is not None and len(tr):
                book = {"ts": b["ts"].to_numpy(np.int64), "valid": b["valid"].to_numpy(bool),
                        "mid": ((b["bp1"] + b["ap1"]) / 2).to_numpy(float), "bp1": b["bp1"].to_numpy(float),
                        "ap1": b["ap1"].to_numpy(float), "bs1": b["bs1"].to_numpy(float), "as1": b["as1"].to_numpy(float)}
                trades = {"ts": (tr["ts_us"].to_numpy(np.int64) // 1000), "side": tr["side"].to_numpy(np.int8),
                          "size": tr["size"].to_numpy(float), "price": tr["price"].to_numpy(float), "rpi": tr["rpi"].to_numpy(np.int8)}
                cov = g["covered"].to_numpy(bool)
                mask = cov & np.isfinite(sig) & (np.abs(sig) >= thr)
                signal = simulate_orders(book, trades, g["t"].to_numpy()[mask], np.sign(sig[mask]).astype(int), section)
                rng = np.random.default_rng(_seed("h6", symbol, day))
                cand = np.sort(rng.choice(g["t"].to_numpy()[cov], size=min(int(cov.sum()), 20 * max(len(signal), 1)), replace=False))
                random = simulate_orders(book, trades, cand, rng.choice([-1, 1], size=len(cand)), section,
                                         limit=len(signal)) if signal else []
                rows += [{"symbol": symbol, "day": day, "kind": "signal", "threshold": thr, **r} for r in signal]
                rows += [{"symbol": symbol, "day": day, "kind": "random", "threshold": thr, **r} for r in random]
        history.append(float(np.nanquantile(np.abs(sig), q)))
    return rows


def h6_orders(section: dict[str, Any], sym_days: dict[str, list[str]], history: dict[str, list[str]], workers: int) -> pd.DataFrame:
    jobs = [(section, s, history.get(s, []), d) for s, d in sym_days.items()]
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        rows = [r for part in pool.map(_h6_job, jobs) for r in part]
    return pd.DataFrame(rows)


def h6_table(orders: pd.DataFrame, section: dict[str, Any], period: str) -> pd.DataFrame:
    lags = section["evaluation"]["newey_west_lags"]
    rule = section["rules"]["h6"]
    rows = []
    if orders.empty:
        return pd.DataFrame()
    for (kind, symbol), g in list(orders.groupby(["kind", "symbol"])) + [((k, "ALL"), g) for k, g in orders.groupby("kind")]:
        for tag in ("cons", "soft"):
            filled = g[g[f"filled_{tag}"]]
            row = {"kind": kind, "symbol": symbol, "fill_rule": tag, "orders": len(g), "fills": len(filled),
                   "fill_rate": len(filled) / max(len(g), 1)}
            for h in rule["markouts_s"]:
                for ref in ("price", "mid"):
                    col = f"{tag}_mo{h}_vs_{ref}"
                    row[f"markout_{h}s_vs_{ref}_bps"] = float(filled[col].mean()) if col in filled else np.nan
            for scen in ("maker_maker", "maker_taker"):
                col = f"{tag}_net_{scen}"
                daily = filled.groupby("day")[col].mean() if col in filled else pd.Series(dtype=float)
                r = nw(daily.to_numpy(), lags)
                row.update({f"net_{scen}_bps": float(filled[col].mean()) if col in filled else np.nan,
                            f"net_{scen}_daily_t": r["t"], f"net_{scen}_n_days": r["n_days"]})
            rows.append(row)
    table = pd.DataFrame(rows)
    sig = table.set_index(["kind", "symbol", "fill_rule"])
    for h in rule["markouts_s"]:
        col = f"markout_{h}s_vs_mid_bps"
        table[f"signal_minus_random_{h}s_vs_mid"] = [sig[col].get(("signal", s, f), np.nan) - sig[col].get(("random", s, f), np.nan)
                                                      for s, f in table[["symbol", "fill_rule"]].itertuples(index=False)]
    return table.assign(period=period)


def h6_verdict(table: pd.DataFrame, orders: pd.DataFrame, section: dict[str, Any]) -> dict[str, Any]:
    if table is None or table.empty:
        return {"pass": False, "reason": "no orders", "p_one_sided": np.nan}
    row = table[(table["kind"] == "signal") & (table["symbol"] == "ALL") & (table["fill_rule"] == "cons")].iloc[0]
    t = row["net_maker_maker_daily_t"]
    return {"pass": bool(row["net_maker_maker_bps"] > 0 and t > 2), "net_maker_maker_bps": row["net_maker_maker_bps"],
            "net_maker_taker_bps": row["net_maker_taker_bps"], "fill_rate": row["fill_rate"], "daily_t": t,
            "p_one_sided": one_sided(t)}


# --------------------------------------------------------------------------- H8: venue lead-lag (trades)

def price_changes(ts_us: np.ndarray, price: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(time of change in us, log price change) of the last trade price per timestamp."""
    last = np.r_[ts_us[1:] != ts_us[:-1], True]
    t, p = ts_us[last], np.log(price[last])
    idx = np.flatnonzero(np.diff(p) != 0) + 1
    return t[idx], p[idx] - p[idx - 1]


def hayashi_yoshida(tx: np.ndarray, dx: np.ndarray, ty: np.ndarray, dy: np.ndarray) -> float:
    """HY correlation: sum of dx_i dy_j over overlapping intervals (t_{i-1}, t_i], normalised."""
    if len(tx) < 3 or len(ty) < 3:
        return np.nan
    ax, bx = tx[:-1], tx[1:]                 # intervals of x changes 1..n-1
    ay, by = ty[:-1], ty[1:]
    dx, dy = dx[1:], dy[1:]
    cum = np.r_[0.0, np.cumsum(dy)]
    lo = np.searchsorted(by, ax, side="right")   # first y interval ending after x start
    hi = np.searchsorted(ay, bx, side="left")    # y intervals starting before x end
    cov = float(np.sum(dx * (cum[np.maximum(hi, lo)] - cum[lo])))
    return cov / np.sqrt(float(np.sum(dx ** 2)) * float(np.sum(dy ** 2)))


def h8_day(section: dict[str, Any], day: str, best: str) -> tuple[list[dict], dict]:
    symbol = section["h8"]["symbol"]
    by, bn = archive.load_trades(symbol, day), archive.load_trades(symbol, day, "binance_trades")
    if by is None or bn is None:
        return [], {}
    tx, dx = price_changes(by["ts_us"].to_numpy(np.int64), by["price"].to_numpy(float))
    ty, dy = price_changes(bn["ts_us"].to_numpy(np.int64), bn["price"].to_numpy(float))
    lag = section["h8"]["lags_ms"]
    curve = [{"day": day, "lag_ms": l, "hy_corr": hayashi_yoshida(tx, dx, ty + l * 1000, dy)}
             for l in range(lag["min"], lag["max"] + 1, lag["step"])]
    # does Binance trade flow add to Bybit's best OFI? partial rank IC on the 1 s grid
    h = section["primary"]["horizon_s"]
    g = load_grid(symbol, day, ["t", best, target_name(section["base_latency_buffer_ms"], f"{h}s")])
    t_ms = g["t"].to_numpy(np.int64) * 1000
    tb = bn["ts_us"].to_numpy(np.int64) // 1000
    cs = np.cumsum(bn["side"].to_numpy(float) * bn["size"].to_numpy(float))
    out = {"day": day}
    for w in (1, 5):
        hi, lo = last_index(tb, t_ms), last_index(tb, t_ms - w * 1000)
        flow = np.where(lo >= 0, cs[np.clip(hi, 0, None)] - cs[np.clip(lo, 0, None)], np.nan)
        y, x = g.iloc[:, 2].to_numpy(float), g[best].to_numpy(float)
        ok = np.isfinite(flow) & np.isfinite(y) & np.isfinite(x)
        if ok.sum() < 1000:
            continue
        ry, rx, rf = (stats.rankdata(v[ok]) for v in (y, x, flow))
        res = lambda a: a - np.polyval(np.polyfit(rx, a, 1), rx)
        out[f"binance_flow_w{w}_ic"] = float(np.corrcoef(rf, ry)[0, 1])
        out[f"binance_flow_w{w}_partial_ic"] = float(np.corrcoef(res(rf), res(ry))[0, 1])
        out["bybit_best_ofi_ic"] = float(np.corrcoef(rx, ry)[0, 1])
    return curve, out


def h8_tables(section: dict[str, Any], days: list[str], best: str, period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, partial = [], []
    for day in days:
        c, p = h8_day(section, day, best)
        curves += c
        if p:
            partial.append(p)
    return pd.DataFrame(curves).assign(period=period), pd.DataFrame(partial).assign(period=period)


def h8_verdict(curve: pd.DataFrame, partial: pd.DataFrame, section: dict[str, Any]) -> dict[str, Any]:
    if curve.empty or partial.empty:
        return {"pass": False, "reason": "no Binance data", "p_one_sided": np.nan}
    mean = curve.groupby("lag_ms")["hy_corr"].mean()
    pos, neg = (mean[mean.index > 0] ** 2).sum(), (mean[mean.index < 0] ** 2).sum()
    col = "binance_flow_w1_partial_ic"
    r = nw(partial[col].to_numpy(), section["evaluation"]["newey_west_lags"]) if col in partial else {"mean": np.nan, "t": np.nan}
    peak = int(mean.idxmax())
    return {"peak_lag_ms": peak, "peak_hy_corr": float(mean.max()), "llr_binance_leads": float(pos / neg) if neg > 0 else np.nan,
            "lag_resolvable": abs(peak) >= section["h8"]["indistinguishable_lag_ms"],
            "partial_ic_mean": r["mean"], "partial_ic_t": r["t"], "pass": bool(r["mean"] > 0 and r["t"] > 2),
            "p_one_sided": one_sided(r["t"])}


# --------------------------------------------------------------------------- calibration vs our Stage 2 recording

def calibrate(section: dict[str, Any], run: Path) -> dict[str, Any]:
    cal = section["calibration"]
    days = archive.period_days(section, "pilot_calibration")
    symbol = section["day_sample"]["calibration_symbols"][0]
    quality = archive.quality_table(section, [symbol], days)
    ok_days = [d for d in days if archive.compact_path("ob10", symbol, d).exists()]
    build_symbol_grids(section, symbol, ok_days)
    tick = tick_sizes(section)[symbol]
    processed = PROJECT_ROOT / "data" / "processed"
    raw_book = PROJECT_ROOT / "data" / "raw" / "orderbook"
    out_days = []
    for day in ok_days:
        stamp = day.replace("-", "") + "T000000"
        tables = sorted(processed.glob(f"{stamp}*/research_table.parquet"))
        if not tables:
            continue
        ours = pd.read_parquet(tables[0], columns=["timestamp", "mid", "book_valid", "book_recv_utc_ns", "book_exchange_ts_ms"])
        grid = load_grid(symbol, day)
        t = ours["timestamp"].astype("int64").to_numpy() // 10**9
        g = grid.set_index("t")
        a = g["mid"].reindex(t).to_numpy(float)
        b = np.where(ours["book_valid"].to_numpy(bool), ours["mid"].to_numpy(float), np.nan)
        both = np.isfinite(a) & np.isfinite(b)
        latency_ms = float(np.nanmedian((ours["book_recv_utc_ns"].to_numpy(float) / 1e6 - ours["book_exchange_ts_ms"].to_numpy(float))))
        # archive state shifted by our receive latency (both clocks are exchange ts on the archive side)
        book = archive.load_book(symbol, day)
        k = last_index(book["ts"].to_numpy(np.int64), t * 1000 - int(round(latency_ms)))
        a_lag = np.where(k >= 0, ((book["bp1"] + book["ap1"]) / 2).to_numpy(float)[np.clip(k, 0, None)], np.nan)
        both_lag = np.isfinite(a_lag) & np.isfinite(b)
        raw_dirs = sorted(raw_book.glob(f"{stamp}*"))
        ours_msgs = None
        if raw_dirs:
            import pyarrow.parquet as pq
            ours_msgs = int(sum(pq.ParquetFile(p).metadata.num_rows for p in raw_dirs[0].glob("*.parquet")))
        stage2 = Path(PROJECT_ROOT / cal["stage2_daily_dir"] / day / "obi_baselines.csv")
        s2 = pd.read_csv(stage2) if stage2.exists() else pd.DataFrame()
        row = {"day": day, "points_compared": int(both.sum()),
               "mid_match_share": float((np.abs(a - b)[both] <= cal["mid_match_ticks"] * tick + 1e-9).mean()) if both.any() else np.nan,
               "mid_match_share_latency_shifted": float((np.abs(a_lag - b)[both_lag] <= cal["mid_match_ticks"] * tick + 1e-9).mean()) if both_lag.any() else np.nan,
               "median_receive_latency_ms": latency_ms,
               "archive_messages": int(json.loads(archive.compact_path("ob10", symbol, day).with_suffix(".quality.json").read_text())["messages"]),
               "stage2_raw_book_rows": ours_msgs}
        for level, s2name in ((1, "obi_1"), (5, "obi_5")):
            for h in (10, 30):
                ic, _ = spearman(grid[f"obi_l{level}"].to_numpy(float), grid[target_name(0, f"{h}s")].to_numpy(float))
                ref = s2[(s2["signal"] == s2name) & (s2["horizon_s"] == h)]["rank_ic"] if len(s2) else pd.Series(dtype=float)
                row[f"archive_ic_obi_l{level}_{h}s"] = ic
                row[f"stage2_ic_obi_l{level}_{h}s"] = float(ref.iloc[0]) if len(ref) else np.nan
        out_days.append(row)
    days_df = pd.DataFrame(out_days)
    summary: dict[str, Any] = {"symbol": symbol, "days": days_df.to_dict("records"),
                               "quality": quality.to_dict("records")}
    if len(days_df):
        share = float(days_df["mid_match_share"].mean())
        summary["mid_match_share_mean"] = share
        summary["mid_match_share_latency_shifted_mean"] = float(days_df["mid_match_share_latency_shifted"].mean())
        summary["mid_match_pass"] = bool(max(share, summary["mid_match_share_latency_shifted_mean"]) >= cal["min_mid_match_share"])
        ic_checks = {}
        for level in (1, 5):
            for h in (10, 30):
                a_ic, s_ic = days_df[f"archive_ic_obi_l{level}_{h}s"].mean(), days_df[f"stage2_ic_obi_l{level}_{h}s"].mean()
                rel = abs(a_ic - s_ic) / abs(s_ic) if s_ic else np.nan
                ic_checks[f"obi_l{level}_{h}s"] = {"archive": a_ic, "stage2": s_ic, "rel_diff": rel,
                                                    "within_tolerance": bool(rel <= cal["ic_rel_tolerance"])}
        summary["ic_checks"] = ic_checks
        msgs = days_df["archive_messages"].mean()
        summary["archive_messages_per_day"] = float(msgs)
        summary["archive_update_ms_mean"] = 86_400_000 / float(msgs)
        if days_df["stage2_raw_book_rows"].notna().any():
            ours = days_df["stage2_raw_book_rows"].mean()
            summary["stage2_book_rows_per_day"] = float(ours)
            summary["stage2_update_ms_mean"] = 86_400_000 / float(ours)
        warnings = [k for k, v in ic_checks.items() if not v["within_tolerance"]]
        if warnings:
            summary["warning"] = ("IC outside ±20% for " + ", ".join(warnings) + ": the archive is orderbook.200 every "
                                  "~100 ms with exchange timestamps, our Stage 2 record is orderbook.50 (~20 ms) "
                                  "sampled by local receive time, so archive L1 is coarser and shifted in time.")
    atomic_write_json(summary, run / "calibration_vs_pilot.json")
    return summary


# --------------------------------------------------------------------------- run orchestration

def manifest(run: Path, section: dict[str, Any], hashes: dict[str, str], sym_days: dict[str, list[str]], period: str) -> None:
    inputs = {}
    for s, days in sym_days.items():
        for d in days:
            side = archive.raw_path("bybit_orderbook", s, f"{d}_{s}_ob200.data.zip.json")
            if side.exists():
                inputs[f"bybit_orderbook/{s}/{d}"] = json.loads(side.read_text(encoding="utf-8"))["sha256"]
            side = archive.raw_path("bybit_trades", s, f"{s}{d}.csv.gz.json")
            if side.exists():
                inputs[f"bybit_trades/{s}/{d}"] = json.loads(side.read_text(encoding="utf-8"))["sha256"]
    write_part(run, f"manifest_{period}.json", {"period": period, "utc": datetime.now(timezone.utc).isoformat(), **hashes,
                                                 "code_sha256": code_sha256(), "git_commit": git_commit(PROJECT_ROOT),
                                                 "input_files_sha256": inputs})


def _analyse(section: dict[str, Any], run: Path, period: str, sym_days: dict[str, list[str]], prior: dict[str, list[str]],
             workers: int, smoke: bool, selection: dict[str, Any] | None) -> dict[str, Any]:
    alpha = section["evaluation"]["alpha"]
    start = section["periods"]["dev"]["start"]
    log(f"{period}: grids")
    build_grids(section, sym_days, prior, workers)
    log(f"{period}: daily IC")
    ic, day_stats = ic_table(section, sym_days, workers)
    write_part(run, f"ic_daily_{period}.parquet", ic)
    write_part(run, f"day_stats_{period}.csv", day_stats)
    h1 = h1_table(ic, section, period)
    write_part(run, f"h1_latency_{period}.csv", h1)
    if selection is None:
        baselines = h2_baselines(ic, section)
        pair = h2_pairwise(ic, baselines, section, period)
        best = h2_best(pair, alpha)
        selection = {"baselines": baselines, "best": best}
    else:
        pair = h2_pairwise(ic, selection["baselines"], section, period)
    write_part(run, f"h2_ofi_vs_obi_{period}.csv", pair)
    smoke_days = sorted({d for days in sym_days.values() for d in days}) if smoke else None
    every = {s: sorted(set(prior.get(s, [])) | set(d)) for s, d in sym_days.items()}
    frozen = selection.get("hypers")
    log(f"{period}: own models")
    own, imps = own_models(section, every, sym_days, start, smoke_days, frozen, workers)
    log(f"{period}: LOSO models")
    loso = loso_models(section, every, sym_days, start, smoke_days, frozen)
    write_part(run, f"models_daily_{period}.csv", pd.concat([own.assign(scheme="own"), loso.assign(scheme="loso")], ignore_index=True))
    write_part(run, f"models_importance_{period}.csv", imps)
    if "hypers" not in selection and len(own):
        selection["hypers"] = chosen_hypers(own, loso)
    msum = model_summary(own, loso, section, period) if len(own) else pd.DataFrame()
    write_part(run, f"models_summary_{period}.csv", msum)
    best = selection["best"]["variant"]
    write_part(run, f"h3_horizon_curve_{period}.csv", h3_table(ic, day_stats, selection["baselines"], best, section, period))
    h4, h4s = h4_table(ic, day_stats, section, period)
    write_part(run, f"h4_predictability_drivers_{period}.csv", h4)
    write_part(run, f"h4_by_symbol_{period}.csv", h4s)
    write_part(run, f"h5_time_{period}.csv", h5_time(ic, [section["primary"]["h4_feature"], best], section, start, period))
    log(f"{period}: H6 maker simulation")
    orders = h6_orders(section, sym_days, prior, workers)
    write_part(run, f"h6_orders_{period}.parquet", orders)
    h6 = h6_table(orders, section, period)
    write_part(run, f"h6_maker_markout_{period}.csv", h6)
    verdicts = {"h1": h1_verdict(h1, section), "h5": h5_verdict(msum, own, loso, section) if len(msum) else {"pass": False},
                "h6": h6_verdict(h6, orders, section)}
    if not smoke:
        h8_days = sym_days.get(section["h8"]["symbol"], [])
        log(f"{period}: H8")
        curve, partial = h8_tables(section, h8_days, best, period)
        write_part(run, f"h8_lead_lag_{period}.csv", curve)
        write_part(run, f"h8_partial_ic_{period}.csv", partial)
        verdicts["h8"] = h8_verdict(curve, partial, section)
    write_part(run, f"verdicts_{period}.json", verdicts)
    return selection


def run_dev(section: dict[str, Any], hashes: dict[str, str], *, smoke: bool = False, workers: int = 8) -> Path:
    run = new_run(smoke)
    symbols = archive.symbols(section)
    days = archive.period_days(section, "dev")
    quality = archive.quality_table(section, symbols, days)
    write_part(run, "archive_quality_dev.csv", quality)
    sym_days = included(quality)
    if smoke:
        sym_days = {"BTCUSDT": sym_days.get("BTCUSDT", [])[:3]}
    manifest(run, section, hashes, sym_days, "dev")
    selection = _analyse(section, run, "dev", sym_days, {}, workers, smoke, None)
    write_part(run, "selection_dev.json", selection)
    if not smoke:
        from .stage5_flow import run_h7
        run_h7(section, run, "dev")
        calibrate(section, run)
    return run


def run_holdout(section: dict[str, Any], hashes: dict[str, str], run: Path, *, workers: int = 8) -> Path:
    selection = read_part(run, "selection_dev.json")
    if selection is None:
        raise RuntimeError("selection_dev.json missing: run-dev must finish first")
    symbols = archive.symbols(section)
    quality = archive.quality_table(section, symbols, archive.period_days(section, "holdout"))
    write_part(run, "archive_quality_holdout.csv", quality)
    sym_days = included(quality)
    prior = included(read_part(run, "archive_quality_dev.csv").assign(excluded=lambda q: q["excluded"].astype(bool)))
    manifest(run, section, hashes, sym_days, "holdout")
    _analyse(section, run, "holdout", sym_days, prior, workers, False, selection)
    from .stage5_flow import run_h7
    run_h7(section, run, "holdout")
    return run
