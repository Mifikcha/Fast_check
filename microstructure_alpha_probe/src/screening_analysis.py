"""Stage 4 analysis: move size versus full cost per symbol, halves stability, finalists.

Descriptive and model-free. Reuses Stage 3 `required_accuracy`, `accuracy_class` and
`phase_offsets` unchanged. Parameters come from the frozen Stage 4 config; the parameter
lock (with hashes) is written before any computation.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import PROJECT_ROOT
from .io_utils import atomic_write_dataframe, atomic_write_json, atomic_write_text, environment_manifest, git_commit, sha256_file
from .move_ceiling import accuracy_class, phase_offsets, required_accuracy
from .screening_data import (
    MINUTE_MS, SCREENING_ROOT, assemble_klines, kline_quality, l1_metrics, latest_recording, latest_universe,
    load_screening_config, to_ms,
)


REGIMES = ("all", "low", "mid", "high")
TERCILES = ("low", "mid", "high")
SCOPES = ("full", "H1", "H2")
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TABLES = ["universe.csv", "kline_quality.csv", "spread_depth.csv", "spread_by_hour.csv", "move_by_symbol.csv",
          "required_accuracy_by_symbol.csv", "halves_stability.csv", "regime_edges.csv"]


# --------------------------------------------------------------------------- moves

def causal_rv(close: np.ndarray, lookback: int) -> np.ndarray:
    """sqrt(sum of squared 1-min log returns over (t - lookback, t]); full window required."""
    series = pd.Series(np.asarray(close, float))
    returns = np.log(series / series.shift(1))
    return np.sqrt((returns ** 2).rolling(lookback, min_periods=lookback).sum()).to_numpy()


def move_points(frame: pd.DataFrame, horizon: int, offsets: np.ndarray, *, start_ms: int, end_ms: int,
                split_ms: int, rv: np.ndarray, rv_edges: np.ndarray) -> pd.DataFrame:
    """Non-overlapping entries (UTC phase grid in minutes); every minute of [t, t+h] must exist."""
    close = frame["close"].to_numpy(float)
    start = frame["start_ms"].to_numpy(np.int64)
    missing = frame["missing"].to_numpy(bool)
    n = len(close)
    if n <= horizon:
        return pd.DataFrame(columns=["start_ms", "phase", "half", "regime", "move", "abs_move"])
    prefix = np.r_[0, np.cumsum(missing)]
    entry = np.arange(n - horizon)
    clean = (prefix[entry + horizon + 1] - prefix[entry]) == 0
    minute = start[entry] // MINUTE_MS
    phase = minute % horizon
    use = clean & np.isin(phase, offsets) & (start[entry] >= start_ms) & (start[entry] < end_ms)
    idx = entry[use]
    move = 1e4 * np.log(close[idx + horizon] / close[idx])
    regime = np.full(len(idx), None, dtype=object)
    values = rv[idx]
    finite = np.isfinite(values)
    if len(rv_edges) == 2:
        bucket = np.searchsorted(rv_edges, values[finite], side="right")
        regime[finite] = np.asarray(TERCILES, dtype=object)[np.clip(bucket, 0, 2)]
    return pd.DataFrame({"start_ms": start[idx], "phase": phase[use], "half": np.where(start[idx] < split_ms, "H1", "H2"),
                         "regime": regime, "move": move, "abs_move": np.abs(move)})


def phase_table(points: pd.DataFrame, quantiles: list[float]) -> pd.DataFrame:
    """Per (scope, regime, phase): n, mean |m|, quantiles. Scopes full/H1/H2, regimes all + terciles."""
    if points.empty:
        return pd.DataFrame()
    full = points.assign(scope="full")
    halves = points.assign(scope=points["half"])
    expanded = pd.concat([full, halves], ignore_index=True)
    with_regime = pd.concat([expanded.assign(regime="all"), expanded.dropna(subset=["regime"])], ignore_index=True)
    g = with_regime.groupby(["scope", "regime", "phase"], sort=True)
    out = g.agg(n=("abs_move", "size"), abs_move_mean=("abs_move", "mean"), abs_move_std=("abs_move", "std"),
                move_mean=("move", "mean"))
    q = g["abs_move"].quantile(quantiles).unstack()
    q.columns = [f"abs_move_q{int(round(x * 100))}" for x in q.columns]
    return out.join(q).reset_index()


def summarize_moves(phases: pd.DataFrame, minimum_n: int) -> pd.DataFrame:
    keys = [c for c in ("symbol", "horizon_min", "scope", "regime") if c in phases]
    metrics = [c for c in phases if c.startswith(("abs_move", "move_mean"))]
    g = phases.groupby(keys, sort=True)
    out = g.agg(n_phases=("phase", "nunique"), n_median=("n", "median"), n_min=("n", "min"))
    out = out.join(g[metrics].median().add_suffix("_median"))
    out = out.join(g["abs_move_mean"].min().rename("abs_move_mean_phase_min"))
    out = out.join(g["abs_move_mean"].max().rename("abs_move_mean_phase_max")).reset_index()
    out["insufficient"] = out["n_median"] < minimum_n
    return out


# --------------------------------------------------------------------------- costs / p*

def cost_table(spread_depth: pd.DataFrame, symbols: Iterable[str], section: dict[str, Any]) -> pd.DataFrame:
    """Round-trip cost = fee + k_taker * (fraction * median spread + impact beyond touch(N))."""
    rows = []
    fraction = float(section["spread_fraction_per_taker_side"])
    sd = spread_depth.set_index("symbol") if len(spread_depth) else pd.DataFrame()
    for symbol in symbols:
        for scenario, fee in section["cost_scenarios"].items():
            k = int(section["taker_sides"][scenario])
            for notional in [float(x) for x in section["notional_usd"]]:
                label = str(int(notional))
                spread = float(sd.at[symbol, "median_spread_bps"]) if symbol in sd.index else np.nan
                impact = float(sd.at[symbol, f"impact_beyond_touch_median_bps_{label}"]) \
                    if symbol in sd.index and f"impact_beyond_touch_median_bps_{label}" in sd else np.nan
                per_side = fraction * spread + impact
                execution = k * per_side if k else 0.0
                rows.append({"symbol": symbol, "scenario": scenario, "notional_usd": notional, "fee_round_trip_bps": float(fee),
                             "taker_sides": k, "spread_per_taker_side_bps": fraction * spread if k else 0.0,
                             "impact_per_taker_side_bps": impact if k else 0.0,
                             "execution_cost_bps": execution, "total_cost_bps": float(fee) + execution})
    return pd.DataFrame(rows)


def required_accuracy_table(phases: pd.DataFrame, costs: pd.DataFrame, section: dict[str, Any]) -> pd.DataFrame:
    """p* per phase via Stage 3 `required_accuracy`, then median and min/max across phases."""
    minimum_n = int(section["quality"]["min_nonoverlap_points"])
    bands = [0.55, float(section["finalists"]["p_star_threshold"])]
    merged = phases[["symbol", "horizon_min", "scope", "regime", "phase", "n", "abs_move_mean"]].merge(costs, on="symbol")
    # Stage 3 form: 0.5 + (E[s] + C) / (2 E|m|) with s = execution (spread + impact), C = fee.
    merged["p_star"] = required_accuracy(merged["abs_move_mean"].to_numpy(float),
                                         merged["execution_cost_bps"].to_numpy(float),
                                         merged["fee_round_trip_bps"].to_numpy(float))
    keys = ["symbol", "horizon_min", "scope", "regime", "scenario", "notional_usd"]
    g = merged.groupby(keys, sort=True)
    out = g.agg(n_phases=("phase", "nunique"), n_median=("n", "median"), abs_move_mean_median=("abs_move_mean", "median"),
                total_cost_bps=("total_cost_bps", "first"), execution_cost_bps=("execution_cost_bps", "first"),
                fee_round_trip_bps=("fee_round_trip_bps", "first"),
                p_star_median=("p_star", "median"), p_star_phase_min=("p_star", "min"), p_star_phase_max=("p_star", "max"))
    out = out.reset_index()
    out["insufficient"] = out["n_median"] < minimum_n
    out["accuracy_class"] = [accuracy_class(p, bands) for p in out["p_star_median"]]
    return out


def rank_metric(accuracy: pd.DataFrame, section: dict[str, Any], *, scenario: str = "taker_taker",
                regime: str = "high") -> pd.DataFrame:
    """Per (symbol, scope): min p* over rank horizons, sufficient cells only (NaN if none)."""
    rule = section["finalists"]
    base = float(section["base_notional_usd"])
    part = accuracy.loc[(accuracy["scenario"] == scenario) & (accuracy["regime"] == regime)
                        & (accuracy["notional_usd"] == base)
                        & accuracy["horizon_min"].isin([int(h) for h in rule["rank_horizons_min"]])
                        & ~accuracy["insufficient"] & np.isfinite(accuracy["p_star_median"])]
    if part.empty:
        return pd.DataFrame(columns=["symbol", "scope", "metric", "best_horizon_min"])
    best = part.sort_values(["symbol", "scope", "p_star_median", "horizon_min"], kind="stable").groupby(["symbol", "scope"]).head(1)
    return best.rename(columns={"p_star_median": "metric", "horizon_min": "best_horizon_min"})[
        ["symbol", "scope", "metric", "best_horizon_min"]].reset_index(drop=True)


def _rank(values: pd.Series) -> pd.Series:
    """1 = best (lowest p*); ties broken by symbol; NaN stays unranked."""
    frame = pd.DataFrame({"symbol": values.index, "v": values.to_numpy()}).dropna().sort_values(["v", "symbol"], kind="stable")
    return pd.Series(np.arange(1, len(frame) + 1), index=frame["symbol"]).reindex(values.index)


def select_finalists(metrics: pd.DataFrame, quality: pd.DataFrame, spread_depth: pd.DataFrame,
                     section: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministic rule from the frozen config; returns per-symbol table and finalists.json payload."""
    rule = section["finalists"]
    base = str(int(float(section["base_notional_usd"])))
    wide = metrics.pivot_table(index="symbol", columns="scope", values="metric", aggfunc="first")
    horizon = metrics.pivot_table(index="symbol", columns="scope", values="best_horizon_min", aggfunc="first")
    table = pd.DataFrame(index=sorted(set(quality["symbol"])))
    table.index.name = "symbol"
    for scope in SCOPES:
        table[f"metric_{scope}"] = wide[scope] if scope in wide else np.nan
        table[f"best_horizon_{scope}"] = horizon[scope] if scope in horizon else np.nan
    q = quality.set_index("symbol")
    sd = spread_depth.set_index("symbol") if len(spread_depth) else pd.DataFrame(index=table.index)
    table["excluded_quality"] = q["excluded_quality"].reindex(table.index).fillna(True).astype(bool)
    table["missing_l1"] = sd["missing_l1"].reindex(table.index).fillna(True).astype(bool) if "missing_l1" in sd else True
    depth_col = f"insufficient_depth_{base}"
    table["insufficient_depth"] = sd[depth_col].reindex(table.index).fillna(True).astype(bool) if depth_col in sd else True
    table["median_spread_bps"] = sd["median_spread_bps"].reindex(table.index) if "median_spread_bps" in sd else np.nan
    impact_col = f"impact_vs_mid_median_bps_{base}"
    table["impact_vs_mid_bps_base"] = sd[impact_col].reindex(table.index) if impact_col in sd else np.nan
    table["spread_ok"] = table["median_spread_bps"] <= float(rule["max_median_spread_bps"])
    table["impact_ok"] = table["impact_vs_mid_bps_base"] <= float(rule["max_impact_bps_at_base_notional"])
    table["eligible"] = (~table["excluded_quality"] & ~table["missing_l1"] & ~table["insufficient_depth"]
                         & table["spread_ok"] & table["impact_ok"])
    for scope in SCOPES:
        values = table[f"metric_{scope}"].where(table["eligible"])
        table[f"rank_{scope}"] = _rank(values.rename("v"))
    table["rank_shift"] = (table["rank_H1"] - table["rank_H2"]).abs()
    both = table[["metric_H1", "metric_H2"]].notna().all(axis=1)
    table["halves_ok"] = both & (table["rank_shift"] <= int(rule["max_rank_shift_between_halves"])) \
        if rule.get("require_both_halves", True) else True
    table["passes_rule"] = table["eligible"] & table["metric_full"].notna() & table["halves_ok"]
    benchmarks = list(rule["benchmarks"])
    pool = table.loc[table["passes_rule"] & ~table.index.isin(benchmarks)].reset_index()
    pool = pool.sort_values(["metric_full", "symbol"], kind="stable")
    chosen = list(pool["symbol"].head(int(rule["count"])))
    table["finalist"] = table.index.isin(chosen)
    table["benchmark"] = table.index.isin(benchmarks)

    def reasons(symbol: str) -> list[str]:
        row = table.loc[symbol]
        items = []
        if row["excluded_quality"]:
            items.append("excluded_quality")
        if row["missing_l1"]:
            items.append("missing_l1")
        if row["insufficient_depth"]:
            items.append("insufficient_depth")
        if not row["spread_ok"]:
            items.append("median_spread_above_limit")
        if not row["impact_ok"]:
            items.append("impact_above_limit")
        if pd.isna(row["metric_full"]):
            items.append("no_sufficient_high_vol_cell")
        if row["eligible"] and pd.notna(row["metric_full"]) and not row["halves_ok"]:
            items.append("halves_unstable_or_missing")   # halves are ranked only among eligible symbols
        return items

    table["rejection_reasons"] = [";".join(reasons(s)) for s in table.index]
    payload = {"rule": rule, "base_notional_usd": float(section["base_notional_usd"]), "finalists": [], "benchmarks": []}
    for symbol in chosen + [b for b in benchmarks if b in table.index]:
        row = table.loc[symbol]
        entry = {"symbol": symbol, "role": "finalist" if symbol in chosen else "benchmark",
                 "metric_full": row["metric_full"], "best_horizon_full_min": row["best_horizon_full"],
                 "metric_H1": row["metric_H1"], "metric_H2": row["metric_H2"],
                 "rank_full": row["rank_full"], "rank_H1": row["rank_H1"], "rank_H2": row["rank_H2"],
                 "rank_shift": row["rank_shift"], "median_spread_bps": row["median_spread_bps"],
                 "impact_vs_mid_bps_base": row["impact_vs_mid_bps_base"], "rule_failures": reasons(symbol),
                 "reachable_p_star_threshold": bool(row["metric_full"] <= float(rule["p_star_threshold"]))
                 if pd.notna(row["metric_full"]) else False}
        payload["finalists" if symbol in chosen else "benchmarks"].append(entry)
    return table.reset_index(), payload


# --------------------------------------------------------------------------- run

def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else (str(float(value)) if np.isinf(value) else None)
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def protected_hashes(root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Stage 1–3 configs, code and runs (excluding Stage 4 output) for before/after comparison."""
    files = [root / "configs" / name for name in ("pilot.yaml", "confirmatory_ridge30.yaml", "stage3_ceiling.yaml")]
    files += [root / "src" / name for name in ("move_ceiling.py", "long_pipeline.py", "long_analysis.py", "targets.py",
                                               "build_dataset.py", "collect.py", "features.py")]
    runs = root / "runs"
    if runs.exists():
        files += [p for p in runs.rglob("*") if p.is_file() and "screening" not in p.relative_to(runs).parts[:1]]
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(files) if p.exists()}


def analyze_symbol(symbol: str, section: dict[str, Any], *, start_ms: int, end_ms: int, split_ms: int,
                   root: Path) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    frame = assemble_klines(symbol, start_ms, end_ms, root=root)
    quality = {"symbol": symbol, **kline_quality(frame, section)}
    lookback = int(section["volatility_regime"]["lookback_min"])
    rv = causal_rv(frame["close"].to_numpy(float), lookback)
    finite = rv[np.isfinite(rv)]
    q = [float(x) for x in section["volatility_regime"]["quantiles"]]
    edges = np.quantile(finite, q) if len(finite) else np.array([])
    edge_row = {"symbol": symbol, "lookback_min": lookback, "n": int(len(finite)),
                **{f"edge_q{x:g}_bps": 1e4 * e for x, e in zip(q, edges)}}
    phases = []
    for horizon in [int(h) for h in section["horizons_min"]]:
        offsets = phase_offsets(horizon, int(section["max_phases"]))
        points = move_points(frame, horizon, offsets, start_ms=start_ms, end_ms=end_ms, split_ms=split_ms,
                             rv=rv, rv_edges=edges)
        table = phase_table(points, [float(x) for x in section["move_quantiles"]])
        if not table.empty:
            phases.append(table.assign(symbol=symbol, horizon_min=horizon))
    return (pd.concat(phases, ignore_index=True) if phases else pd.DataFrame()), quality, edge_row


def run_screening(*, config_path: Path | None = None, root: Path = SCREENING_ROOT, runs_root: Path | None = None,
                  universe_path: Path | None = None, recording: Path | None = None, symbols: list[str] | None = None,
                  last_days: float | None = None, project_root: Path = PROJECT_ROOT,
                  progress: Callable[[dict[str, Any]], None] | None = None) -> Path:
    section, hashes = load_screening_config(config_path)
    started = datetime.now(timezone.utc)
    before = protected_hashes(project_root)
    runs_root = runs_root or project_root / "runs" / "screening"
    output = runs_root / started.strftime("%Y%m%dT%H%M%SZ")
    suffix = 1
    while output.exists():
        output = runs_root / f"{started:%Y%m%dT%H%M%SZ}_{suffix}"
        suffix += 1
    output.mkdir(parents=True, exist_ok=False)
    universe_path = Path(universe_path or latest_universe(root))
    universe = pd.read_csv(universe_path)
    if symbols:
        universe = universe.loc[universe["symbol"].isin(symbols)].reset_index(drop=True)
    start_ms, end_ms = to_ms(section["period"]["start_utc"]), to_ms(section["period"]["end_utc"])
    split_ms = to_ms(section["period"]["halves_split_utc"])
    smoke = bool(symbols) or last_days is not None
    if last_days is not None:
        start_ms = end_ms - int(last_days * 1440) * MINUTE_MS
        split_ms = start_ms + ((end_ms - start_ms) // (2 * MINUTE_MS)) * MINUTE_MS
    recording = recording or latest_recording(root, prefer_full=not smoke)
    # Parameters, hashes and inputs are locked before any computation.
    atomic_write_json(_json_safe({"stage4_screening": section, **hashes, "mode": "SMOKE" if smoke else "full",
                                  "universe": str(universe_path), "universe_sha256": sha256_file(universe_path),
                                  "l1_recording": str(recording) if recording else None,
                                  "analysis_start_utc": pd.Timestamp(start_ms, unit="ms", tz="UTC"),
                                  "analysis_end_utc": pd.Timestamp(end_ms, unit="ms", tz="UTC"),
                                  "halves_split_utc": pd.Timestamp(split_ms, unit="ms", tz="UTC"),
                                  "locked_utc": started.isoformat()}), output / "screening_params.json")
    total = len(universe) + 4
    step = 0

    def report(message: str) -> None:
        nonlocal step
        step += 1
        if progress:
            progress({"phase": "screen", "step": step, "total": total, "message": message,
                      "elapsed_s": (datetime.now(timezone.utc) - started).total_seconds()})

    phase_frames, qualities, edges = [], [], []
    for symbol in universe["symbol"]:
        report(symbol)
        phases, quality, edge = analyze_symbol(symbol, section, start_ms=start_ms, end_ms=end_ms, split_ms=split_ms, root=root)
        if not phases.empty:
            phase_frames.append(phases)
        qualities.append(quality)
        edges.append(edge)
    phases = pd.concat(phase_frames, ignore_index=True)
    quality = pd.DataFrame(qualities)
    report("L1 spread and depth")
    if recording is not None:
        spread_depth, by_hour, l1_info = l1_metrics(Path(recording), universe, section)
        status_path = Path(recording) / "status.json"
        l1_info["status"] = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else None
        l1_info["planned_hours"] = json.loads((Path(recording) / "recording_manifest.json").read_text(encoding="utf-8"))["planned_hours"]
    else:
        spread_depth = pd.DataFrame({"symbol": universe["symbol"], "missing_l1": True, "median_spread_bps": np.nan})
        by_hour, l1_info = pd.DataFrame(), {"recording": None, "ticker_duration_h": 0.0}
    report("required accuracy, halves, finalists")
    moves = summarize_moves(phases, int(section["quality"]["min_nonoverlap_points"]))
    costs = cost_table(spread_depth, universe["symbol"], section)
    accuracy = required_accuracy_table(phases, costs, section)
    metrics = rank_metric(accuracy, section)
    table, finalists = select_finalists(metrics, quality, spread_depth, section)
    for scenario in section["cost_scenarios"]:
        if scenario == "taker_taker":
            continue
        extra = rank_metric(accuracy, section, scenario=scenario)
        wide = extra.pivot_table(index="symbol", columns="scope", values="metric", aggfunc="first")
        for scope in SCOPES:
            table[f"metric_{scenario}_{scope}"] = table["symbol"].map(wide[scope]) if scope in wide else np.nan
    overall = accuracy.loc[(accuracy["scenario"] == "taker_taker") & (accuracy["regime"] == "all")
                           & (accuracy["scope"] == "full") & (accuracy["notional_usd"] == float(section["base_notional_usd"]))
                           & ~accuracy["insufficient"]]
    best_all = overall.sort_values(["symbol", "p_star_median"]).groupby("symbol").head(1).set_index("symbol")
    table["best_p_star_all_regimes"] = table["symbol"].map(best_all["p_star_median"])
    table["best_horizon_all_regimes"] = table["symbol"].map(best_all["horizon_min"])
    eligible = table.loc[table["eligible"]]
    both = eligible[["metric_H1", "metric_H2"]].dropna()
    rho = stats.spearmanr(both["metric_H1"], both["metric_H2"]).statistic if len(both) >= 3 else np.nan
    finalists["halves_spearman_eligible"] = float(rho) if np.isfinite(rho) else None
    finalists["halves_spearman_n"] = int(len(both))
    report("sanity checks, tables, report")
    sanity = sanity_checks(section, root=root, accuracy=accuracy, spread_depth=spread_depth, universe=universe,
                           project_root=project_root, l1_info=l1_info)
    after = protected_hashes(project_root)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    sanity["stage1_3_hashes"] = {"files": len(before), "changed": changed, "passed": not changed}
    if changed:
        sanity["warnings"].append(f"Stage 1–3 files changed during the run: {changed}")
    universe_out = universe.copy()
    tables = {"universe.csv": universe_out, "kline_quality.csv": quality, "spread_depth.csv": spread_depth,
              "spread_by_hour.csv": by_hour, "move_by_symbol.csv": moves, "required_accuracy_by_symbol.csv": accuracy,
              "halves_stability.csv": table, "regime_edges.csv": pd.DataFrame(edges)}
    for name, frame in tables.items():
        atomic_write_dataframe(frame, output / name)
    atomic_write_json(_json_safe(finalists), output / "finalists.json")
    atomic_write_json(_json_safe(sanity), output / "sanity_checks.json")
    inputs = hashlib.sha256()
    kline_files = sorted((root / "raw" / "klines").rglob("*.parquet")) if (root / "raw" / "klines").exists() else []
    for path in kline_files:
        if path.parent.name in set(universe["symbol"]):
            inputs.update(path.name.encode())
            inputs.update(sha256_file(path).encode())
    atomic_write_json(_json_safe({
        "mode": "SMOKE ONLY" if smoke else "full", "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(), **hashes,
        "params_lock_sha256": sha256_file(output / "screening_params.json"), "stage4_screening": section,
        "universe": str(universe_path), "universe_sha256": sha256_file(universe_path), "symbols": list(universe["symbol"]),
        "analysis_start_utc": pd.Timestamp(start_ms, unit="ms", tz="UTC"), "analysis_end_utc": pd.Timestamp(end_ms, unit="ms", tz="UTC"),
        "halves_split_utc": pd.Timestamp(split_ms, unit="ms", tz="UTC"),
        "kline_parts": len(kline_files), "kline_parts_sha256": inputs.hexdigest(), "l1": l1_info,
        "git_commit": git_commit(project_root), "code_sha256": {name: sha256_file(Path(__file__).parent / name)
                                                               for name in ("screening_analysis.py", "screening_data.py", "move_ceiling.py")},
        "environment": environment_manifest(["numpy", "pandas", "pyarrow", "matplotlib", "websockets"]),
    }), output / "screening_manifest.json")
    render_screening_report(output)
    return output


# --------------------------------------------------------------------------- sanity

def sanity_checks(section: dict[str, Any], *, root: Path, accuracy: pd.DataFrame, spread_depth: pd.DataFrame,
                  universe: pd.DataFrame, project_root: Path, l1_info: dict[str, Any]) -> dict[str, Any]:
    warnings: list[str] = []
    result: dict[str, Any] = {"warnings": warnings}
    cal = section["calibration"]
    stage3 = project_root / cal["stage3_run"]
    symbol = cal["symbol"]
    if (stage3 / "move_distribution.csv").exists() and (root / "raw" / "klines" / symbol).exists():
        s3 = pd.read_csv(stage3 / "move_distribution.csv")
        s3 = s3.loc[s3["scope"] == "week"].set_index("horizon_s")
        s3_acc = pd.read_csv(stage3 / "required_accuracy.csv")
        s3_acc = s3_acc.loc[(s3_acc["scope"] == "week") & (s3_acc["cost_bps"] == float(section["cost_scenarios"]["taker_taker"]))]
        s3_acc = s3_acc.set_index("horizon_s")
        start, end = to_ms(cal["start_utc"]), to_ms(cal["end_utc"])
        frame = assemble_klines(symbol, start, end, root=root)
        rv = causal_rv(frame["close"].to_numpy(float), int(section["volatility_regime"]["lookback_min"]))
        rows = []
        for h in [int(x) for x in cal["horizons_min"]]:
            points = move_points(frame, h, phase_offsets(h, int(section["max_phases"])), start_ms=start, end_ms=end,
                                 split_ms=end, rv=rv, rv_edges=np.array([]))
            phases = phase_table(points, [0.5])
            ours = float(phases.loc[(phases["scope"] == "full") & (phases["regime"] == "all"), "abs_move_mean"].median()) \
                if len(phases) else np.nan
            reference = float(s3.at[h * 60, "abs_move_mean_median"]) if h * 60 in s3.index else np.nan
            relative = (ours - reference) / reference if reference else np.nan
            screen = accuracy.loc[(accuracy["symbol"] == symbol) & (accuracy["scenario"] == "taker_taker")
                                  & (accuracy["regime"] == "all") & (accuracy["scope"] == "full")
                                  & (accuracy["horizon_min"] == h) & (accuracy["notional_usd"] == float(section["base_notional_usd"]))]
            p_screen = float(screen["p_star_median"].iloc[0]) if len(screen) else np.nan
            p_stage3 = float(s3_acc.at[h * 60, "p_star_analytic_median"]) if h * 60 in s3_acc.index else np.nan
            rows.append({"horizon_min": h, "kline_close_abs_move_bps": ours, "stage3_mid_abs_move_bps": reference,
                         "relative_difference": relative, "within_tolerance": bool(abs(relative) <= float(cal["tolerance"])),
                         "screen_p_star_full_period": p_screen, "stage3_p_star_week": p_stage3,
                         "p_star_ratio": p_screen / p_stage3 if p_stage3 else np.nan})
        bad = [r for r in rows if not r["within_tolerance"]]
        for r in bad:
            warnings.append(f"BTC calibration h={r['horizon_min']} min: close-based E|m| differs from Stage 3 mid-based by "
                            f"{100 * r['relative_difference']:+.1f}% (close includes bid/ask bounce; Stage 3 excluded "
                            "paths across midnight and uses second-level phases)")
        ratios = [r["p_star_ratio"] for r in rows if np.isfinite(r["p_star_ratio"])]
        same_order = bool(ratios) and all(0.5 <= x <= 2.0 for x in ratios)
        if ratios and not same_order:
            warnings.append("BTC p* (taker_taker) differs from Stage 3 by more than a factor of 2 on some horizon")
        result["btc_calibration"] = {"window": [cal["start_utc"], cal["end_utc"]], "stage3_run": str(stage3),
                                     "tolerance": float(cal["tolerance"]), "rows": rows,
                                     "passed": not bad, "p_star_same_order_of_magnitude": same_order}
    else:
        result["btc_calibration"] = {"status": "skipped (Stage 3 run or BTC klines missing)"}
        warnings.append("BTC calibration skipped")
    labels = [str(int(float(x))) for x in sorted(float(v) for v in section["notional_usd"])]
    cols = [f"impact_vs_mid_median_bps_{label}" for label in labels]
    if all(c in spread_depth for c in cols):
        values = spread_depth[cols].to_numpy(float)
        ok = np.isfinite(values).all(axis=1)
        violations = spread_depth.loc[ok & (np.diff(values, axis=1) < -1e-9).any(axis=1), "symbol"].tolist()
        result["impact_monotone"] = {"symbols_checked": int(ok.sum()), "violations": violations, "passed": not violations}
        if violations:
            warnings.append(f"impact not increasing with notional for {violations}")
    if "share_spread_below_tick" in spread_depth:
        below = spread_depth.loc[spread_depth["share_spread_below_tick"] > 0.001, "symbol"].tolist()
        result["spread_at_least_one_tick"] = {"violations": below, "passed": not below,
                                              "min_median_spread_ticks": float(spread_depth["median_spread_ticks"].min())
                                              if spread_depth["median_spread_ticks"].notna().any() else None}
        if below:
            warnings.append(f"spread below one tick in >0.1% of samples for {below}")
    duration = float(l1_info.get("ticker_duration_h") or 0.0)
    planned = float(section["l1_depth_sampling"]["duration_hours"])
    result["l1_duration"] = {"actual_hours": duration, "planned_hours": planned, "complete": duration >= planned * 0.98}
    if duration < planned * 0.98:
        warnings.append(f"L1 recording covers only {duration:.1f} h of the planned {planned:g} h; spread/impact are interim")
    missing = spread_depth.loc[spread_depth.get("missing_l1", pd.Series(dtype=bool)).fillna(True).astype(bool), "symbol"].tolist() \
        if len(spread_depth) else []
    if missing:
        warnings.append(f"no L1 data for {missing}")
    return result


# --------------------------------------------------------------------------- report

def _style(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=MUTED)


def _num(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col].replace({"inf": np.inf}), errors="coerce")
    return frame


def _f(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if np.isinf(number):
        return "∞"
    return f"{number:.{digits}f}" if np.isfinite(number) else "n/a"


def _pct(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if np.isinf(number):
        return "недостижимо"
    return f"{100 * number:.1f}%" if np.isfinite(number) else "n/a"


def _read(analysis: Path, name: str) -> pd.DataFrame:
    path = analysis / name
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _plots(analysis: Path, data: dict[str, pd.DataFrame], section: dict[str, Any], finalists: dict[str, Any]) -> list[str]:
    figs = analysis / "plots"
    figs.mkdir(exist_ok=True)
    base = float(section["base_notional_usd"])
    acc, table, sd = data["required_accuracy_by_symbol.csv"], data["halves_stability.csv"], data["spread_depth.csv"]
    chosen = [f["symbol"] for f in finalists["finalists"]]
    marks = set(chosen) | set(section["finalists"]["benchmarks"])
    names: list[str] = []

    part = acc.loc[(acc["scenario"] == "taker_taker") & (acc["regime"] == "all") & (acc["scope"] == "full")
                   & (acc["horizon_min"] == 60) & (acc["notional_usd"] == base)]
    fig, ax = plt.subplots(figsize=(10, 7))
    x, y = part["abs_move_mean_median"].to_numpy(float), part["total_cost_bps"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    top = set(table.sort_values("metric_full")["symbol"].head(10)) | marks
    if ok.any():
        span = np.linspace(0, max(x[ok].max(), y[ok].max() / 0.1) * 1.05, 50)
        for i, p in enumerate((0.55, 0.60, 0.75, 1.0)):
            ax.plot(span, 2 * span * (p - 0.5), color=MUTED, lw=1, ls=["--", "-", ":", "-."][i],
                    label=f"p* = {p:.0%} (ниже линии — p* меньше)")
        colors = [PALETTE[1] if s in chosen else (PALETTE[0] if s in marks else "#9a9890") for s in part["symbol"]]
        ax.scatter(x[ok], y[ok], s=28, c=np.asarray(colors)[ok], edgecolor="white", linewidth=0.6, zorder=3)
        for sx, sy, s in zip(x, y, part["symbol"]):
            if s in top and np.isfinite(sx) and np.isfinite(sy):
                ax.annotate(s.replace("USDT", ""), (sx, sy), fontsize=7, color=INK, xytext=(3, 3), textcoords="offset points")
        ax.set_xlim(0, x[ok].max() * 1.1)
        ax.set_ylim(0, y[ok].max() * 1.2)
    _style(ax, f"E|m| за 60 мин против полных издержек taker_taker (${base:,.0f}); оранжевые — финалисты, синие — эталоны",
           "E|m| на 60 мин, б.п.", "полные издержки за круг, б.п.")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(figs / "1_move_vs_cost.png", dpi=140); plt.close(fig)
    names.append("1_move_vs_cost.png")

    order = table.sort_values(["metric_full", "symbol"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, max(6, 0.22 * len(order) + 1.5)))
    ypos = np.arange(len(order))[::-1]
    for i, (col, label) in enumerate((("metric_full", "taker_taker"), ("metric_maker_taker_full", "maker_taker"),
                                      ("metric_maker_maker_full", "maker_maker"))):
        if col in order:
            ax.scatter(np.minimum(order[col].astype(float), 1.5), ypos, s=18, color=PALETTE[i], label=label, zorder=3)
    for band in (0.55, 0.60):
        ax.axvline(band, color=MUTED, lw=1, ls="--")
    ax.set_yticks(ypos, [s.replace("USDT", "") + (" ★" if s in chosen else "") for s in order["symbol"]], fontsize=7)
    ax.set_xlim(0.45, 1.55)
    _style(ax, "Лучший p* (h 30–120 мин, высокая RV, база) по сценариям; срезано на 1,5", "p*", "")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(figs / "2_p_star_by_scenario.png", dpi=140); plt.close(fig)
    names.append("2_p_star_by_scenario.png")

    heat = acc.loc[(acc["scenario"] == "taker_taker") & (acc["regime"] == "high") & (acc["scope"] == "full")
                   & (acc["notional_usd"] == base)]
    matrix = heat.pivot_table(index="symbol", columns="horizon_min", values="p_star_median", aggfunc="first")
    matrix = matrix.reindex([s for s in order["symbol"] if s in matrix.index])
    if not matrix.empty:
        fig, ax = plt.subplots(figsize=(8, max(6, 0.22 * len(matrix) + 1.5)))
        shown = np.minimum(matrix.replace(np.inf, 1.0).to_numpy(float), 1.0)
        image = ax.imshow(shown, aspect="auto", cmap="Blues_r", vmin=0.5, vmax=1.0)
        for (r, c), value in np.ndenumerate(matrix.to_numpy(float)):
            text = "∞" if np.isinf(value) else ("" if not np.isfinite(value) else f"{value:.2f}")
            ax.text(c, r, text, ha="center", va="center", fontsize=6, color=INK if not shown[r, c] < 0.7 else "white")
        ax.set_xticks(range(matrix.shape[1]), [str(int(h)) for h in matrix.columns])
        ax.set_yticks(range(matrix.shape[0]), [s.replace("USDT", "") for s in matrix.index], fontsize=7)
        ax.set_title("p* taker_taker, высокая RV, база: символ × горизонт (мин)", loc="left", fontsize=11, color=INK)
        fig.colorbar(image, ax=ax, label="p* (цвет срезан на 1,0)")
        fig.tight_layout(); fig.savefig(figs / "3_p_star_heatmap.png", dpi=140); plt.close(fig)
        names.append("3_p_star_heatmap.png")

    fig, ax = plt.subplots(figsize=(8, 7))
    both = table.dropna(subset=["metric_H1", "metric_H2"])
    x, y = np.minimum(both["metric_H1"].astype(float), 1.5), np.minimum(both["metric_H2"].astype(float), 1.5)
    ax.scatter(x, y, s=24, c=[PALETTE[1] if s in chosen else (PALETTE[0] if s in marks else "#9a9890") for s in both["symbol"]],
               edgecolor="white", linewidth=0.6, zorder=3)
    for sx, sy, s in zip(x, y, both["symbol"]):
        if s in marks:
            ax.annotate(s.replace("USDT", ""), (sx, sy), fontsize=7, xytext=(3, 3), textcoords="offset points")
    values = np.r_[x, y]
    lims = [max(0.45, float(np.nanmin(values)) - 0.02), min(1.55, float(np.nanmax(values)) + 0.02)] if len(values) else [0.45, 1.55]
    ax.plot(lims, lims, color=MUTED, lw=1, ls="--")
    ax.set_xlim(lims); ax.set_ylim(lims)
    rho = finalists.get("halves_spearman_eligible")
    _style(ax, f"Метрика отбора: первая половина против второй (Spearman по допущенным = {_f(rho)})",
           "p* в H1", "p* в H2")
    fig.tight_layout(); fig.savefig(figs / "4_halves_stability.png", dpi=140); plt.close(fig)
    names.append("4_halves_stability.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    notionals = sorted(float(v) for v in section["notional_usd"])
    for i, symbol in enumerate(chosen + [s for s in section["finalists"]["benchmarks"] if s not in chosen]):
        row = sd.loc[sd["symbol"] == symbol]
        if row.empty:
            continue
        values = [float(row[f"impact_vs_mid_median_bps_{int(n)}"].iloc[0]) for n in notionals]
        ax.plot(notionals, values, marker="o", ms=4, lw=2, color=PALETTE[i % 8], label=symbol.replace("USDT", ""))
    ax.axhline(float(section["finalists"]["max_impact_bps_at_base_notional"]), color=MUTED, lw=1, ls="--")
    ax.set_xscale("log")
    _style(ax, "Импакт за сторону против mid (медиана по снимкам)", "размер позиции, $ (лог)", "б.п.")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(figs / "5_impact_vs_notional.png", dpi=140); plt.close(fig)
    names.append("5_impact_vs_notional.png")
    return names


def render_screening_report(analysis: Path) -> Path:
    """Rebuild plots and screening_report.md from saved tables only."""
    analysis = Path(analysis)
    manifest = json.loads((analysis / "screening_manifest.json").read_text(encoding="utf-8"))
    sanity = json.loads((analysis / "sanity_checks.json").read_text(encoding="utf-8"))
    finalists = json.loads((analysis / "finalists.json").read_text(encoding="utf-8"))
    section = manifest["stage4_screening"]
    data = {name: _read(analysis, name) for name in TABLES}
    data["required_accuracy_by_symbol.csv"] = _num(data["required_accuracy_by_symbol.csv"],
                                                   ["p_star_median", "p_star_phase_min", "p_star_phase_max"])
    data["halves_stability.csv"] = _num(data["halves_stability.csv"],
                                        [c for c in data["halves_stability.csv"] if c.startswith(("metric", "best_p_star"))])
    plots = _plots(analysis, data, section, finalists)
    acc, table, sd, quality = (data["required_accuracy_by_symbol.csv"], data["halves_stability.csv"],
                               data["spread_depth.csv"], data["kline_quality.csv"])
    base = float(section["base_notional_usd"])
    limit = float(section["finalists"]["p_star_threshold"])
    smoke = manifest["mode"] != "full"
    l1 = manifest.get("l1", {})
    duration = float(l1.get("ticker_duration_h") or 0.0)
    lines = ["# Stage 4 — скрининг экономического потолка по активам Bybit", ""]
    if smoke:
        lines += ["> **SMOKE ONLY.** Подмножество символов и/или дней; не описание периода.", ""]
    if duration < 0.98 * float(section["l1_depth_sampling"]["duration_hours"]):
        lines += [f"> **Промежуточный результат по L1:** спред и глубина измерены за {duration:.1f} ч из "
                  f"{section['l1_depth_sampling']['duration_hours']} ч плана.", ""]
    passed = int((~quality["excluded_quality"].astype(bool)).sum()) if len(quality) else 0
    lines += [
        f"Период свечей: {manifest['analysis_start_utc']} — {manifest['analysis_end_utc']} (конец исключительно), "
        f"половины разделены в {manifest['halves_split_utc']}. Символов: {len(manifest['symbols'])}, прошли качество свечей: {passed}. "
        f"L1: {duration:.1f} ч фактического покрытия в {l1.get('segments', 1)} сегм. "
        f"({l1.get('ticker_first_utc', 'n/a')} — {l1.get('ticker_last_utc', 'n/a')}"
        + "".join(f"; разрыв {g['from_utc'][:16]} — {g['to_utc'][:16]} ({g['duration_h']:.1f} ч)" for g in l1.get('ticker_gaps') or [])
        + "), "
        f"снимков стакана: {l1.get('orderbook_snapshots', 0)}. Код `{(manifest.get('git_commit') or 'n/a')[:10]}`, "
        f"хэш параметров `{manifest['section_sha256'][:16]}…`.", "",
        "## Что измерялось", "",
        "Описание прошедшего периода без моделей и без прогноза направления. Для каждого символа и горизонта h "
        "берём неперекрывающиеся точки входа на минутной сетке `t mod h = фаза` (UTC; все фазы при h ≤ 60, иначе ≤ 60 "
        "равномерных) и считаем `m = 1e4·log(close[t+h]/close[t])`. Точка допустима, только если в [t, t+h] нет пропущенных "
        "минут. Метрики считаются по каждой фазе, в таблицах — медиана по фазам (фазы не независимы).", "",
        "**Полные издержки за круг** = комиссия сценария + на каждую taker-сторону (½ медианного спреда + импакт сверх лучшей "
        "цены при размере позиции). Половина спреда на сторону — та же величина `s`, что в Stage 3: при движении, измеренном "
        "от середины до середины, вход и выход по рынку платят по полспреда. Комиссии: taker 5,5 б.п., maker 2,0 б.п. "
        "за сторону (VIP0, подтверждены). Сценарии: taker_taker 11, maker_taker 7,5, maker_maker 4 б.п. комиссии.", "",
        "**Требуемая точность** `p* = 0,5 + издержки / (2·E|m|)` — та же функция, что в Stage 3. При p* > 100% окупить "
        "издержки нельзя даже идеальным угадыванием в среднем.", "",
        "**Режим волатильности:** RV по 1-мин доходностям за предыдущие 60 мин (только прошлое); терцили — по каждому "
        "символу на всём периоде (описательно, границы в `regime_edges.csv`).", "",
        "**Метрика отбора:** минимальный p* среди h ∈ {30, 60, 120} мин в верхней терцили RV, taker_taker, "
        f"позиция ${base:,.0f}; учитываются только ячейки с медианой ≥ {section['quality']['min_nonoverlap_points']} точек на фазу.",
        "", "## Рейтинг (топ-20 по метрике отбора, весь период)", "",
        "| # | символ | p* метрика | лучший h | p* H1 | p* H2 | сдвиг ранга | лучший p* без режима | медиана спреда, б.п. | импакт $10k, б.п. | p* maker_taker | p* maker_maker | допущен | причины |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    ranked = table.sort_values(["metric_full", "symbol"]).reset_index(drop=True)
    for i, r in ranked.head(20).iterrows():
        lines.append(f"| {i + 1} | {r['symbol']}{' ★' if r.get('finalist') else ''} | {_pct(r['metric_full'])} | {_f(r['best_horizon_full'], 0)} | "
                     f"{_pct(r['metric_H1'])} | {_pct(r['metric_H2'])} | {_f(r['rank_shift'], 0)} | {_pct(r.get('best_p_star_all_regimes'))} | "
                     f"{_f(r['median_spread_bps'])} | {_f(r['impact_vs_mid_bps_base'])} | {_pct(r.get('metric_maker_taker_full'))} | "
                     f"{_pct(r.get('metric_maker_maker_full'))} | {'да' if r['eligible'] else 'нет'} | "
                     f"{r['rejection_reasons'] if isinstance(r['rejection_reasons'], str) else ''} |")
    btc = ranked.index[ranked["symbol"] == "BTCUSDT"]
    if len(btc):
        r = ranked.loc[btc[0]]
        lines += ["", f"**BTCUSDT:** место {btc[0] + 1} из {ranked['metric_full'].notna().sum()} символов с метрикой "
                  f"(среди допущенных — {_f(r['rank_full'], 0)} из {int(ranked['rank_full'].notna().sum())}); "
                  f"p* метрика {_pct(r['metric_full'])} (h = {_f(r['best_horizon_full'], 0)} мин), спред {_f(r['median_spread_bps'], 3)} б.п."]
    lines += ["", "## Есть ли символы с p* ≤ 60%", ""]
    for scenario in section["cost_scenarios"]:
        col = "metric_full" if scenario == "taker_taker" else f"metric_{scenario}_full"
        if col not in table:
            continue
        elig = table.loc[table["eligible"].astype(bool)]
        hits = elig.loc[elig[col] <= limit, "symbol"].tolist()
        stable = table.loc[table["eligible"].astype(bool) & (table[col] <= limit)]
        if scenario == "taker_taker":
            stable_hits = stable.loc[(stable["metric_H1"] <= limit) & (stable["metric_H2"] <= limit), "symbol"].tolist()
        else:
            stable_hits = stable.loc[(stable[f"metric_{scenario}_H1"] <= limit) & (stable[f"metric_{scenario}_H2"] <= limit), "symbol"].tolist()
        best = elig[col].min() if len(elig) else np.nan
        lines.append(f"- {scenario} (высокая RV, h 30–120 мин): допущенных символов с p* ≤ {limit:.0%}: {len(hits)}"
                     f"{' (' + ', '.join(hits) + ')' if hits else ''}; из них ≤ {limit:.0%} в обеих половинах: "
                     f"{len(stable_hits)}; лучший p*: {_pct(best)}.")
    longest = max(int(h) for h in section["finalists"]["rank_horizons_min"])
    with_metric = table.loc[table["metric_full"].notna()]
    if len(with_metric):
        share = float((with_metric["best_horizon_full"] == longest).mean())
        lines.append(f"- У {100 * share:.0f}% символов лучший горизонт метрики — самый длинный из разрешённых ({longest} мин): "
                     "E|m| растёт с h быстрее, чем фиксированные издержки, поэтому p* почти монотонно падает с горизонтом "
                     "(на 240 мин он ещё ниже — см. тепловую карту, но этот горизонт не входит в правило отбора).")
    all_reg = table.loc[table["eligible"].astype(bool), "best_p_star_all_regimes"]
    lines.append(f"- taker_taker без разреза по режиму (любой h): допущенных с p* ≤ {limit:.0%}: "
                 f"{int((all_reg <= limit).sum())}; лучший {_pct(all_reg.min())}.")
    taker_hits = table.loc[table["eligible"].astype(bool) & (table["metric_full"] <= limit)]
    if taker_hits.empty:
        lines += ["", f"**Экономически перспективных по taker_taker нет:** ни один допущенный символ не достигает p* ≤ {limit:.0%} "
                  "даже в лучшей ячейке. Финалисты ниже выбраны строго по правилу (лучшие из имеющихся), а не потому, что прошли порог."]
    lines += ["", "> Maker-сценарии — **оптимистичная граница**: вероятность исполнения лимитной заявки и неблагоприятный отбор "
              "(заявку чаще исполняют, когда цена идёт против) здесь не учтены.", "",
              "## Финалисты (правило из конфига, без ручного вмешательства)", "",
              f"Правило: исключить символы с флагами качества, без L1, с недостаточной глубиной, со спредом > "
              f"{section['finalists']['max_median_spread_bps']} б.п. или импактом > {section['finalists']['max_impact_bps_at_base_notional']} б.п. "
              f"при ${base:,.0f}; ранжировать по метрике отбора; требовать метрику в обеих половинах и сдвиг ранга ≤ "
              f"{section['finalists']['max_rank_shift_between_halves']}; взять {section['finalists']['count']} лучших и добавить "
              f"эталоны {', '.join(section['finalists']['benchmarks'])}. Spearman метрики между половинами по допущенным: "
              f"{_f(finalists.get('halves_spearman_eligible'))} (n = {finalists.get('halves_spearman_n')}).", "",
              "| символ | роль | p* метрика | лучший h | p* H1 / H2 | ранг (весь/H1/H2) | спред, б.п. | импакт, б.п. | ≤ порога | замечания |",
              "|---|---|---:|---:|---|---|---:|---:|---|---|"]
    for item in finalists["finalists"] + finalists["benchmarks"]:
        lines.append(f"| {item['symbol']} | {item['role']} | {_pct(item['metric_full'])} | {_f(item['best_horizon_full_min'], 0)} | "
                     f"{_pct(item['metric_H1'])} / {_pct(item['metric_H2'])} | {_f(item['rank_full'], 0)}/{_f(item['rank_H1'], 0)}/{_f(item['rank_H2'], 0)} | "
                     f"{_f(item['median_spread_bps'], 3)} | {_f(item['impact_vs_mid_bps_base'], 3)} | "
                     f"{'да' if item['reachable_p_star_threshold'] else 'нет'} | {', '.join(item['rule_failures']) or '—'} |")
    lines += ["", "> **Финалисты — кандидаты для записи полного стакана и проверки на новом периоде, а не найденная стратегия.** "
              "Они выбраны как лучшие из ~80 символов на одном и том же периоде; такой отбор «лучшего из многих» завышает "
              "результат (перебор), поэтому ожидаемо, что на новом периоде их p* будет хуже.", "",
              "## Санити-проверки", ""]
    cal = sanity.get("btc_calibration", {})
    if "rows" in cal:
        lines += ["Калибровка BTCUSDT по свечам за 2026-10-06…12 против Stage 3 (mid, секундная сетка):", "",
                  "| h, мин | E\\|m\\| по close | E\\|m\\| Stage 3 | расхождение | p* скрининга (90 дн.) | p* Stage 3 (неделя) |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for r in cal["rows"]:
            lines.append(f"| {r['horizon_min']} | {_f(r['kline_close_abs_move_bps'])} | {_f(r['stage3_mid_abs_move_bps'])} | "
                         f"{_pct(r['relative_difference'])} | {_pct(r['screen_p_star_full_period'])} | {_pct(r['stage3_p_star_week'])} |")
        lines.append(f"\nДопуск ±{_pct(cal['tolerance'])}: {'пройдено' if cal['passed'] else 'есть нарушения'}; p* того же порядка: "
                     f"{'да' if cal['p_star_same_order_of_magnitude'] else 'нет'} (периоды разные: 90 дней против одной недели).")
    for key, label in (("impact_monotone", "Импакт растёт с размером позиции"), ("spread_at_least_one_tick", "Спред ≥ 1 тик"),
                       ("stage1_3_hashes", "Файлы Stage 1–3 не изменились")):
        if key in sanity:
            lines.append(f"- {label}: {'да' if sanity[key].get('passed') else 'нет'}.")
    lines += ["", "**Предупреждения:**" if sanity["warnings"] else "Предупреждений нет.", ""]
    lines += [f"- {w}" for w in sanity["warnings"]]
    lines += ["", "## Оговорки", "",
              "- **Survivorship bias.** Вселенная — текущие 80 самых оборотных USDT-перпетуалов на момент снимка; "
              "делистинги и потерявшие оборот за период не видны. В неё попали и нескриптовые перпетуалы (металлы, нефть, акции).",
              "- **close, а не mid.** `close` — цена последней сделки; «прыжок» между bid и ask добавляет к |m| шум порядка "
              "полуспреда, сильнее у монет с широким спредом. Поэтому горизонты начинаются с 5 минут; на горизонтах ≥ 30 мин "
              "эффект мал по сравнению с E|m|. Калибровка BTC выше показывает величину расхождения.",
              f"- **Спред и глубина за {duration:.1f} ч** — приближение к 90-дневному периоду: в другие дни ликвидность могла быть другой.",
              "- **Maker-сценарии** не учитывают вероятность исполнения и неблагоприятный отбор — это оптимистичная граница.",
              "- **Перебор.** Выбор лучших из многих символов, горизонтов и режимов на одном периоде завышает результат; "
              "кандидаты требуют подтверждения на новом независимом периоде.",
              "- Терцили волатильности подогнаны на том же периоде (описательно).", "", "## Графики", ""]
    lines += [f"![{name}](plots/{name})" for name in plots]
    target = analysis / "screening_report.md"
    if target.exists():
        target.unlink()
    atomic_write_text("\n".join(lines) + "\n", target)
    return target


__all__ = ["causal_rv", "cost_table", "move_points", "phase_table", "rank_metric", "render_screening_report",
           "required_accuracy_table", "run_screening", "select_finalists", "summarize_moves", "protected_hashes"]
