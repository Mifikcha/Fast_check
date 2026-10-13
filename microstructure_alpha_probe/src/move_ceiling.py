"""Stage 3 descriptive economic ceiling: how large are mid moves versus costs.

Model-free and read-only on Stage 1/2 artifacts. Every parameter comes from
``configs/stage3_ceiling.yaml`` and is hashed before the computation starts.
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
import yaml

from .config import PROJECT_ROOT, project_path
from .io_utils import (
    atomic_write_dataframe, atomic_write_json, atomic_write_text, environment_manifest,
    git_commit, sha256_file,
)
from .long_analysis import _intervals_from_mask, buffered_eligibility
from .long_collection import recording_sessions
from .long_pipeline import _day_frame, _experiment_days
from .targets import add_targets


DEFAULT_CEILING_CONFIG = PROJECT_ROOT / "configs" / "stage3_ceiling.yaml"
TABLE_NAMES = [
    "move_distribution.csv", "oracle_ceiling.csv", "required_accuracy.csv",
    "regime_volatility.csv", "regime_hour.csv", "regime_obi_tails.csv",
    "excluded_intervals.csv", "exclusion_by_day.csv", "prereg_candidates.csv",
]
_FLAG_DEFAULTS = (("book_valid", False), ("usable", False), ("gap_or_resync_interval", True),
                  ("source_missing", True), ("source_overlap", False))
TERCILE_LABELS = ("low", "mid", "high")
# Reference categorical order (dataviz palette, light mode).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# --------------------------------------------------------------------------- config

def load_ceiling_config(path: str | Path | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """Return the validated section and its hashes (file and canonical section)."""
    config_path = Path(path or DEFAULT_CEILING_CONFIG).resolve()
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or "stage3_ceiling" not in document:
        raise ValueError(f"{config_path} has no stage3_ceiling section")
    section = document["stage3_ceiling"]
    horizons = [int(h) for h in section["horizons_s"]]
    if not horizons or any(h <= 0 for h in horizons) or horizons != sorted(set(horizons)):
        raise ValueError("horizons_s must be positive, unique and increasing")
    costs = [float(c) for c in section["round_trip_cost_scenarios_bps"]]
    if any(c < 0 for c in costs) or float(section["base_cost_scenario_bps"]) not in costs:
        raise ValueError("cost scenarios must be non-negative and contain the base scenario")
    bands = [float(b) for b in section["required_accuracy_bands"]]
    if len(bands) != 2 or not 0.5 <= bands[0] < bands[1] <= 1:
        raise ValueError("required_accuracy_bands must be two increasing values in [0.5, 1]")
    if int(section["exclusion_before_s"]) < 0 or int(section["exclusion_after_s"]) < 0:
        raise ValueError("exclusion buffers must be non-negative")
    hashes = {"config_path": str(config_path), "config_file_sha256": sha256_file(config_path),
              "section_sha256": section_sha256(section)}
    return section, hashes


def section_sha256(section: dict[str, Any]) -> str:
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- formulas

def phase_offsets(horizon_s: int, max_phases: int) -> np.ndarray:
    """All UTC phases for short horizons, otherwise <= max_phases evenly spaced ones."""
    if horizon_s <= 0 or max_phases <= 0:
        raise ValueError("horizon and max_phases must be positive")
    if horizon_s <= max_phases:
        return np.arange(horizon_s, dtype=np.int64)
    return np.unique(np.floor(np.arange(max_phases) * horizon_s / max_phases).astype(np.int64))


def oracle_taker_bps(bid0: Any, ask0: Any, bid1: Any, ask1: Any) -> tuple[np.ndarray, np.ndarray]:
    """(right, wrong): taker round trip in the better / worse direction, bps of log price."""
    long = 1e4 * np.log(np.asarray(bid1, float) / np.asarray(ask0, float))
    short = 1e4 * np.log(np.asarray(bid0, float) / np.asarray(ask1, float))
    return np.maximum(long, short), np.minimum(long, short)


def required_accuracy(mean_abs_move: Any, mean_spread_cost: Any, cost_bps: float) -> np.ndarray:
    """p* = 0.5 + (E[s] + C) / (2 E|m|); +inf when there is no move to win."""
    m = np.asarray(mean_abs_move, float)
    s = np.asarray(mean_spread_cost, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 0.5 + (s + cost_bps) / (2 * m)
    return np.where(np.isfinite(m) & (m <= 0), np.inf, p)


def empirical_required_accuracy(mean_right: Any, mean_wrong: Any, cost_bps: float) -> np.ndarray:
    """Solve p E[gain|right] + (1-p) E[gain|wrong] = C on executable quotes."""
    right = np.asarray(mean_right, float)
    wrong = np.asarray(mean_wrong, float)
    denominator = right - wrong
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (cost_bps - wrong) / denominator
    return np.where(np.isfinite(denominator) & (denominator <= 0), np.inf, p)


def accuracy_class(p: float, bands: Iterable[float]) -> str:
    low, high = [float(b) for b in bands]
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "n/a"
    if np.isnan(p):
        return "n/a"
    if p > 1:
        return "unreachable"
    if p <= low:
        return "realistic"
    if p <= high:
        return "hard"
    return "practically_unreachable"


# --------------------------------------------------------------------------- grid

def _defect_masks(grid: pd.DataFrame) -> dict[str, np.ndarray]:
    """Exact Stage 2 (_prepare_day) defect semantics."""
    missing = grid["source_missing"].to_numpy(bool)
    overlap = grid["source_overlap"].to_numpy(bool)
    invalid_book = ~grid["book_valid"].to_numpy(bool)
    resync = grid["gap_or_resync_interval"].to_numpy(bool) & ~missing
    stale = ~grid["usable"].to_numpy(bool) & ~missing & ~resync
    return {"collector_downtime": missing, "overlapping_sessions": overlap,
            "book_invalid": invalid_book & ~missing, "resynchronization": resync,
            "stale_or_unusable": stale,
            "_source": missing | overlap | invalid_book | resync | stale}


def continuous_grid(frames: Iterable[pd.DataFrame], start: pd.Timestamp | None = None,
                    end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Concatenate day frames into one gapless 1 s grid; absent seconds are source_missing."""
    parts = [f for f in frames if f is not None and len(f)]
    if not parts:
        raise ValueError("no data to build a continuous grid")
    observed = pd.concat(parts, ignore_index=True)
    observed["timestamp"] = pd.to_datetime(observed["timestamp"], utc=True)
    observed = observed.sort_values("timestamp", kind="stable")
    duplicated = observed["timestamp"].duplicated(keep=False)
    overlap_times = pd.DatetimeIndex(observed.loc[duplicated, "timestamp"].unique())
    observed = observed.drop_duplicates("timestamp", keep="first")
    first = start if start is not None else observed["timestamp"].min()
    last = end if end is not None else observed["timestamp"].max()
    index = pd.date_range(first, last, freq="1s", tz="UTC", name="timestamp")
    absent = ~index.isin(pd.DatetimeIndex(observed["timestamp"]))
    full = observed.set_index("timestamp").reindex(index)
    if "source_missing" not in full:
        full["source_missing"] = False
    full.loc[absent, "source_missing"] = True
    for col, default in _FLAG_DEFAULTS:
        if col not in full:
            full[col] = default
        full[col] = full[col].astype("boolean").fillna(default).astype(bool)
    full.loc[index.isin(overlap_times), "source_overlap"] = True
    full.loc[full["source_overlap"], ["book_valid", "usable"]] = False
    full.loc[full["source_overlap"], "gap_or_resync_interval"] = True
    return full.reset_index()


def regime_variables(grid: pd.DataFrame, section: dict[str, Any]) -> pd.DataFrame:
    """Causal regime variables at t: only rows <= t are used (trailing windows)."""
    regimes = section["regimes"]
    masks = _defect_masks(grid)
    mid = pd.to_numeric(grid["mid"], errors="coerce").where(~masks["_source"])
    mid = mid.where(mid > 0)
    log_return = np.log(mid / mid.shift(1))
    squared = log_return.pow(2)
    out = pd.DataFrame({"timestamp": grid["timestamp"]})
    feature = str(regimes["volatility_feature"])
    for lookback in [int(x) for x in regimes["volatility_lookback_s"]]:
        recomputed = np.sqrt(squared.rolling(lookback, min_periods=lookback).sum())
        out[f"rv_recomputed_{lookback}s"] = recomputed.to_numpy()
        if feature == f"realized_vol_{lookback}s" and feature in grid:
            out[f"rv_{lookback}s"] = pd.to_numeric(grid[feature], errors="coerce").to_numpy()
        else:
            out[f"rv_{lookback}s"] = recomputed.to_numpy()
    obi = str(regimes["obi_feature"])
    out["abs_obi"] = np.abs(pd.to_numeric(grid[obi], errors="coerce")).to_numpy() if obi in grid else np.nan
    out["hour_utc"] = pd.DatetimeIndex(grid["timestamp"]).hour
    return out


def prepare_grid(grid: pd.DataFrame, section: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Defects, ±buffers over [t, t+h], exact future quotes and causal regime variables."""
    horizons = [int(h) for h in section["horizons_s"]]
    before, after = int(section["exclusion_before_s"]), int(section["exclusion_after_s"])
    masks = _defect_masks(grid)
    eligibility, _ = buffered_eligibility(grid["timestamp"], masks["_source"], before_s=before,
                                          after_s=after, horizons_s=horizons)
    intervals = []
    index = pd.DatetimeIndex(grid["timestamp"])
    for reason, mask in masks.items():
        if reason.startswith("_"):
            continue
        part = _intervals_from_mask(index, mask, reason)
        if not part.empty:
            part["buffered_start"] = part["start"] - pd.Timedelta(seconds=before)
            part["buffered_end"] = part["end"] + pd.Timedelta(seconds=after)
            intervals.append(part)
    interval_table = (pd.concat(intervals, ignore_index=True).sort_values("start", kind="stable")
                      if intervals else pd.DataFrame(columns=["start", "end", "reason", "duration_s",
                                                              "buffered_start", "buffered_end"]))
    base = grid[["timestamp", "mid", "best_bid", "best_ask", "book_valid", "gap_or_resync_interval"]].copy()
    targets = add_targets(base, horizons_s=horizons)
    prepared = pd.concat([grid.reset_index(drop=True),
                          regime_variables(grid, section).drop(columns="timestamp")], axis=1)
    prepared["source_invalid"] = masks["_source"]
    prepared["buffered_invalid"] = eligibility["buffered_invalid"].to_numpy()
    for h in horizons:
        for col in (f"future_mid_{h}s", f"future_bid_{h}s", f"future_ask_{h}s"):
            prepared[col] = targets[col].to_numpy()
        prepared[f"eligible_{h}s"] = (eligibility[f"eligible_{h}s"].to_numpy()
                                      & targets[f"target_path_valid_{h}s"].to_numpy(bool)
                                      & np.isfinite(targets[f"target_return_{h}s"].to_numpy(float)))
    return prepared, interval_table


# --------------------------------------------------------------------------- points

def fit_regime_edges(prepared: pd.DataFrame, report_mask: np.ndarray, section: dict[str, Any]) -> dict[str, Any]:
    """Descriptive edges fitted on the analysed week (NOT a frozen out-of-sample choice)."""
    regimes = section["regimes"]
    use = report_mask & ~prepared["buffered_invalid"].to_numpy(bool)
    edges: dict[str, Any] = {"fitted_on": "all eligible (non-buffered) entry seconds of the analysed days",
                             "descriptive_only": True, "volatility": {}, "abs_obi": {}}
    for lookback in [int(x) for x in regimes["volatility_lookback_s"]]:
        values = prepared.loc[use, f"rv_{lookback}s"].to_numpy(float)
        values = values[np.isfinite(values)]
        q = [float(x) for x in regimes["quantiles"]]
        edges["volatility"][str(lookback)] = {
            "quantiles": q, "edges_log_return": np.quantile(values, q).tolist() if len(values) else [],
            "edges_bps": (1e4 * np.quantile(values, q)).tolist() if len(values) else [], "n": int(len(values))}
    values = prepared.loc[use, "abs_obi"].to_numpy(float)
    values = values[np.isfinite(values)]
    q = [float(x) for x in regimes["obi_abs_quantiles"]]
    edges["abs_obi"] = {"feature": regimes["obi_feature"], "quantiles": q,
                        "edges": np.quantile(values, q).tolist() if len(values) else [], "n": int(len(values))}
    return edges


def horizon_points(prepared: pd.DataFrame, horizon: int, offsets: np.ndarray, report_mask: np.ndarray,
                   edges: dict[str, Any], section: dict[str, Any]) -> pd.DataFrame:
    """Non-overlapping entry points on the absolute UTC phase grid (epoch_s mod h)."""
    epoch = pd.DatetimeIndex(prepared["timestamp"]).asi8 // 1_000_000_000
    phase = epoch % horizon
    use = report_mask & prepared[f"eligible_{horizon}s"].to_numpy(bool) & np.isin(phase, offsets)
    rows = prepared.loc[use]
    bid0, ask0, mid0 = (rows[c].to_numpy(float) for c in ("best_bid", "best_ask", "mid"))
    bid1, ask1, mid1 = (rows[f"future_{c}_{horizon}s"].to_numpy(float) for c in ("bid", "ask", "mid"))
    right, wrong = oracle_taker_bps(bid0, ask0, bid1, ask1)
    move = 1e4 * np.log(mid1 / mid0)
    points = pd.DataFrame({
        "timestamp": rows["timestamp"].to_numpy(), "phase": phase[use],
        "day": pd.DatetimeIndex(rows["timestamp"]).strftime("%Y-%m-%d"),
        "hour_utc": rows["hour_utc"].to_numpy(), "move": move, "abs_move": np.abs(move),
        "spread_entry_bps": 1e4 * (ask0 - bid0) / mid0, "spread_exit_bps": 1e4 * (ask1 - bid1) / mid1,
        # s: half spread crossed at entry + half at exit, in log-bps relative to mid.
        "spread_cost": 1e4 * 0.5 * (np.log(ask0 / bid0) + np.log(ask1 / bid1)),
        "oracle": right, "wrong": wrong,
    })
    for lookback, item in edges["volatility"].items():
        values = rows[f"rv_{lookback}s"].to_numpy(float)
        bucket = np.searchsorted(np.asarray(item["edges_log_return"], float), values, side="right")
        labels = np.asarray(TERCILE_LABELS, dtype=object)[np.clip(bucket, 0, 2)]
        points[f"vol_{lookback}"] = np.where(np.isfinite(values), labels, None)
    points["abs_obi"] = rows["abs_obi"].to_numpy(float)
    return points


# --------------------------------------------------------------------------- aggregation

def _phase_level(points: pd.DataFrame, keys: list[str], section: dict[str, Any]) -> pd.DataFrame:
    costs = [float(c) for c in section["round_trip_cost_scenarios_bps"]]
    quantiles = [float(q) for q in section["move_quantiles"]]
    if points.empty:
        return pd.DataFrame()
    frame = points.copy()
    for cost in costs:
        frame[f"_pos_{cost:g}"] = (frame["oracle"] - cost) > 0
    g = frame.groupby(keys + ["phase"], observed=True, sort=True, dropna=True)
    out = g.agg(n=("abs_move", "size"), n_days=("day", "nunique"), abs_move_mean=("abs_move", "mean"),
                abs_move_std=("abs_move", "std"), move_mean=("move", "mean"),
                spread_entry_mean=("spread_entry_bps", "mean"), spread_exit_mean=("spread_exit_bps", "mean"),
                spread_cost_mean=("spread_cost", "mean"), oracle_mean=("oracle", "mean"),
                wrong_mean=("wrong", "mean"))
    q_move = g["abs_move"].quantile(quantiles).unstack()
    q_move.columns = [f"abs_move_q{int(round(q * 100))}" for q in q_move.columns]
    q_oracle = g["oracle"].quantile([0.5, 0.9]).unstack()
    q_oracle.columns = ["oracle_q50", "oracle_q90"]
    out = out.join(q_move).join(q_oracle)
    for cost in costs:
        out[f"frac_pos_{cost:g}"] = g[f"_pos_{cost:g}"].mean()
        out[f"p_star_{cost:g}"] = required_accuracy(out["abs_move_mean"], out["spread_cost_mean"], cost)
        out[f"p_emp_{cost:g}"] = empirical_required_accuracy(out["oracle_mean"], out["wrong_mean"], cost)
    return out.reset_index()


def summarize_phases(phase_table: pd.DataFrame, keys: list[str], section: dict[str, Any]) -> pd.DataFrame:
    """Median and min/max across phases; phases share data and are not independent."""
    if phase_table.empty:
        return pd.DataFrame()
    metrics = [c for c in phase_table if c not in keys + ["phase", "n", "n_days"]]
    g = phase_table.groupby(keys, observed=True, sort=True)
    out = g.agg(n_phases=("phase", "nunique"), n_median=("n", "median"), n_min=("n", "min"),
                n_total_points=("n", "sum"), n_days=("n_days", "max"))
    median = g[metrics].median().add_suffix("_median")
    low = g[metrics].min().add_suffix("_phase_min")
    high = g[metrics].max().add_suffix("_phase_max")
    out = out.join(median).join(low).join(high).reset_index()
    out["insufficient"] = out["n_median"] < int(section["minimum_cell_n"])
    return out


def _by_cost(summary: pd.DataFrame, keys: list[str], section: dict[str, Any], columns: list[str]) -> pd.DataFrame:
    bands = section["required_accuracy_bands"]
    rows = []
    for cost in [float(c) for c in section["round_trip_cost_scenarios_bps"]]:
        part = summary[keys + ["n_phases", "n_median", "n_min", "n_days", "insufficient"]
                       + [c for c in columns if c in summary]].copy()
        part.insert(len(keys), "cost_bps", cost)
        for stat in ("median", "phase_min", "phase_max"):
            part[f"frac_oracle_net_positive_{stat}"] = summary[f"frac_pos_{cost:g}_{stat}"]
            part[f"p_star_analytic_{stat}"] = summary[f"p_star_{cost:g}_{stat}"]
            part[f"p_star_empirical_{stat}"] = summary[f"p_emp_{cost:g}_{stat}"]
        part["oracle_net_mean_median"] = summary["oracle_mean_median"] - cost
        part["accuracy_class"] = [accuracy_class(p, bands) for p in part["p_star_analytic_median"]]
        rows.append(part)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def aggregate_horizon(points: pd.DataFrame, horizon: int, section: dict[str, Any],
                      edges: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """All tables for one horizon (week + each day, every configured regime cut)."""
    week = points.assign(scope="week", day_key="week")
    day = points.assign(scope="day", day_key=points["day"])
    both = pd.concat([week, day], ignore_index=True)
    keys = ["scope", "day_key"]
    base = summarize_phases(_phase_level(both, keys, section), keys, section)
    tables: dict[str, pd.DataFrame] = {}
    move_cols = [c for c in base if c.startswith(("abs_move", "move_mean", "spread_"))]
    tables["move"] = base[keys + ["n_phases", "n_median", "n_min", "n_total_points", "n_days", "insufficient"] + move_cols]
    oracle_cols = ["abs_move_mean_median", "spread_cost_mean_median", "oracle_mean_median",
                   "oracle_mean_phase_min", "oracle_mean_phase_max", "oracle_q50_median", "oracle_q90_median",
                   "wrong_mean_median"]
    tables["oracle"] = _by_cost(base, keys, section, oracle_cols)
    vol_parts = []
    for lookback in edges["volatility"]:
        col = f"vol_{lookback}"
        frame = both.dropna(subset=[col]).rename(columns={col: "vol_tercile"})
        summary = summarize_phases(_phase_level(frame, keys + ["vol_tercile"], section), keys + ["vol_tercile"], section)
        if not summary.empty:
            part = _by_cost(summary, keys + ["vol_tercile"], section, oracle_cols)
            part.insert(2, "vol_lookback_s", int(lookback))
            vol_parts.append(part)
    tables["volatility"] = pd.concat(vol_parts, ignore_index=True) if vol_parts else pd.DataFrame()
    hour = summarize_phases(_phase_level(week, ["scope", "hour_utc"], section), ["scope", "hour_utc"], section)
    tables["hour"] = _by_cost(hour, ["scope", "hour_utc"], section, oracle_cols) if not hour.empty else hour
    obi_parts = []
    thresholds = [("all", None, float("-inf"))] + [
        (f"abs_obi_ge_q{q:g}", q, value) for q, value in zip(edges["abs_obi"]["quantiles"], edges["abs_obi"]["edges"])]
    for label, q, value in thresholds:
        frame = week if q is None else week.loc[week["abs_obi"] >= value]
        summary = summarize_phases(_phase_level(frame, ["scope"], section), ["scope"], section)
        if summary.empty:
            continue
        part = _by_cost(summary, ["scope"], section, oracle_cols + [c for c in summary if c.startswith("abs_move_q") and c.endswith("_median")])
        part.insert(1, "obi_tail", label)
        part.insert(2, "abs_obi_quantile", np.nan if q is None else float(q))
        part.insert(3, "abs_obi_threshold", np.nan if q is None else float(value))
        obi_parts.append(part)
    tables["obi"] = pd.concat(obi_parts, ignore_index=True) if obi_parts else pd.DataFrame()
    for name, table in tables.items():
        if not table.empty and "horizon_s" not in table:
            table.insert(0, "horizon_s", horizon)
    return tables


def prereg_candidates(accuracy: pd.DataFrame, volatility: pd.DataFrame, section: dict[str, Any],
                      complete_days: int) -> pd.DataFrame:
    """(h, regime) with week p* <= max at base C and p* <= max on >= N separate days."""
    base = float(section["base_cost_scenario_bps"])
    limit = float(section["candidate_max_p_star"])
    need = int(section["candidate_minimum_days"])
    cells = []
    frames = [accuracy.assign(regime="all", vol_lookback_s=np.nan, vol_tercile="all")]
    if not volatility.empty:
        frames.append(volatility.assign(regime="volatility"))
    rows = []
    for frame in frames:
        frame = frame.loc[frame["cost_bps"] == base]
        for (h, lookback, tercile), cell in frame.groupby(["horizon_s", "vol_lookback_s", "vol_tercile"], dropna=False):
            week = cell.loc[cell["scope"] == "week"]
            days = cell.loc[cell["scope"] == "day"]
            if week.empty:
                continue
            p_week = float(week["p_star_analytic_median"].iloc[0])
            days_ok = int((days["p_star_analytic_median"] <= limit).sum())
            rows.append({
                "horizon_s": int(h), "regime": cell["regime"].iloc[0],
                "vol_lookback_s": None if pd.isna(lookback) else int(lookback), "vol_tercile": tercile,
                "cost_bps": base, "week_p_star": p_week, "week_p_star_empirical": float(week["p_star_empirical_median"].iloc[0]),
                "week_n_median": float(week["n_median"].iloc[0]), "week_insufficient": bool(week["insufficient"].iloc[0]),
                "days_evaluated": int(len(days)), "complete_days": complete_days,
                "days_p_star_le_limit": days_ok, "daily_cells_insufficient": int(days["insufficient"].sum()),
                "day_p_star_min": float(days["p_star_analytic_median"].min()) if len(days) else np.nan,
                "day_p_star_max": float(days["p_star_analytic_median"].max()) if len(days) else np.nan,
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["candidate"] = ((table["week_p_star"] <= limit) & ~table["week_insufficient"]
                          & (table["days_p_star_le_limit"] >= need))
    table["note"] = np.where(table["candidate"] & (table["daily_cells_insufficient"] > 0),
                             "daily cells below minimum n: day-level stability is weak evidence", "")
    return table.sort_values(["candidate", "horizon_s"], ascending=[False, True], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- sanity

def _latest_stage2(runs_root: Path) -> Path | None:
    root = runs_root / "analyses"
    candidates = [p for p in root.iterdir() if (p / "horizon_comparison.csv").exists()] if root.exists() else []
    return max(candidates, key=lambda p: p.name) if candidates else None


def sanity_checks(prepared: pd.DataFrame, report_mask: np.ndarray, moves: pd.DataFrame, oracle_violations: int,
                  oracle_checked: int, day_list: list[str], section: dict[str, Any], stage2: Path | None,
                  midnight: dict[str, dict[str, Any]] | None = None) -> tuple[dict[str, Any], pd.DataFrame]:
    warnings: list[str] = []
    result: dict[str, Any] = {"warnings": warnings, "stage2_reference": str(stage2) if stage2 else None}
    tolerance = float(section["sanity_move_tolerance"])
    result["oracle_lower_bound"] = {
        "rule": "oracle_gross >= -(spread_entry + spread_exit) for every eligible point",
        "points_checked": int(oracle_checked), "violations": int(oracle_violations),
        "passed": oracle_violations == 0}
    if oracle_violations:
        warnings.append(f"{oracle_violations} points violate the oracle lower bound")
    if midnight is not None:
        result["midnight_crossing"] = midnight
        blocked = [h for h, item in midnight.items() if item["eligible_entries"] and not item["eligible_entries_crossing_midnight"]]
        if blocked and len(day_list) > 1:
            warnings.append(
                "no eligible path crosses UTC midnight for h = " + ", ".join(f"{h}s" for h in blocked)
                + ": the collector rotates sessions at 00:00 UTC and the new book is invalid for ~2 s, so the "
                "Stage 2 rule (clean [t, t+h] with ±buffers) excludes every crossing path; late-evening entries "
                "are missing for long horizons (data property, not a merge error)")
    days = pd.DatetimeIndex(prepared["timestamp"]).strftime("%Y-%m-%d")
    rows = []
    for day in day_list:
        mask = report_mask & (days == day)
        row = {"day": day, "raw_duration_s": int(mask.sum()),
               "source_invalid_s": int(prepared.loc[mask, "source_invalid"].sum()),
               "buffered_invalid_s": int(prepared.loc[mask, "buffered_invalid"].sum())}
        for h in [int(x) for x in section["horizons_s"]]:
            eligible = prepared.loc[mask, f"eligible_{h}s"].to_numpy(bool)
            row[f"not_eligible_pct_{h}s"] = 100 * float(1 - eligible.mean()) if len(eligible) else np.nan
        rows.append(row)
    exclusion = pd.DataFrame(rows)
    result["move_vs_stage2"] = {"status": "skipped (no Stage 2 analysis found)", "rows": []}
    result["exclusion_vs_stage2"] = {"status": "skipped (no Stage 2 analysis found)"}
    result["stage2_ridge_sign_accuracy"] = {"configured_reference": section.get("stage2_reference_sign_accuracy")}
    if stage2 is not None:
        comparison = pd.read_csv(stage2 / "horizon_comparison.csv")
        ridge = comparison.loc[comparison["model"] == "frozen_ridge30_signal"]
        rows = []
        day_moves = moves.loc[moves["scope"] == "day"]
        for item in day_moves.itertuples():
            match = ridge.loc[(ridge["day"] == item.day_key) & (ridge["horizon_s"] == item.horizon_s)]
            if match.empty:
                continue
            reference = float(match["absolute_expected_move_bps"].iloc[0])
            ours = float(item.abs_move_mean_median)
            relative = (ours - reference) / reference if reference else np.nan
            rows.append({"day": item.day_key, "horizon_s": int(item.horizon_s), "stage3_abs_move_mean_bps": ours,
                         "stage2_absolute_expected_move_bps": reference, "relative_difference": relative,
                         "warning": bool(abs(relative) > tolerance)})
        flagged = [r for r in rows if r["warning"]]
        for r in flagged:
            warnings.append(f"|move| {r['day']} h={r['horizon_s']}s differs from Stage 2 by {100 * r['relative_difference']:.1f}% "
                            "(Stage 2 pools overlapping rows on its own per-day grid; Stage 3 uses non-overlapping phase medians "
                            "on the continuous grid)")
        result["move_vs_stage2"] = {"status": "warning" if flagged else ("passed" if rows else "no common rows"),
                                    "tolerance": tolerance, "rows": rows,
                                    "max_abs_relative_difference": max((abs(r["relative_difference"]) for r in rows), default=None)}
        common = ridge.loc[ridge["horizon_s"].isin([int(h) for h in section["horizons_s"]])]
        sign = common["sign_accuracy"].dropna()
        result["stage2_ridge_sign_accuracy"].update({
            "horizons_s": sorted(int(h) for h in common["horizon_s"].unique()),
            "observed_min": float(sign.min()) if len(sign) else None,
            "observed_max": float(sign.max()) if len(sign) else None,
            "by_horizon": {str(int(h)): [float(g.min()), float(g.max())]
                           for h, g in common.groupby("horizon_s")["sign_accuracy"]}})
        quality_path = stage2 / "data_quality_by_day.csv"
        if quality_path.exists():
            quality = pd.read_csv(quality_path)
            merged = exclusion.merge(quality[["day", "invalid_duration_s", "excluded_buffered_duration_s"]], on="day", how="left")
            exclusion = merged.rename(columns={"invalid_duration_s": "stage2_invalid_s",
                                               "excluded_buffered_duration_s": "stage2_buffered_excluded_s"})
            exclusion["source_invalid_matches_stage2"] = exclusion["source_invalid_s"] == exclusion["stage2_invalid_s"]
            exclusion["buffered_difference_s"] = exclusion["buffered_invalid_s"] - exclusion["stage2_buffered_excluded_s"]
            mismatched = exclusion.loc[~exclusion["source_invalid_matches_stage2"].fillna(False), "day"].tolist()
            if mismatched:
                warnings.append(f"source-invalid seconds differ from Stage 2 on {mismatched}")
            shifted = exclusion.loc[exclusion["buffered_difference_s"].fillna(0) != 0, ["day", "buffered_difference_s"]]
            if len(shifted):
                warnings.append("buffered exclusion differs from Stage 2 on " + ", ".join(
                    f"{r.day} ({int(r.buffered_difference_s):+d} s)" for r in shifted.itertuples())
                    + ": Stage 3 buffers cross UTC midnight on one continuous grid")
            result["exclusion_vs_stage2"] = {"status": "warning" if mismatched else "passed",
                                             "days_with_buffer_difference": shifted["day"].tolist()}
    feature = section["regimes"]["volatility_feature"]
    for lookback in [int(x) for x in section["regimes"]["volatility_lookback_s"]]:
        if feature == f"realized_vol_{lookback}s":
            a = prepared.loc[report_mask, f"rv_{lookback}s"].to_numpy(float)
            b = prepared.loc[report_mask, f"rv_recomputed_{lookback}s"].to_numpy(float)
            both = np.isfinite(a) & np.isfinite(b) & (a > 0)
            rel = np.abs(b[both] - a[both]) / a[both]
            result["volatility_feature_recomputation"] = {
                "feature": feature, "points": int(both.sum()),
                "median_relative_difference": float(np.median(rel)) if len(rel) else None,
                "share_within_1pct": float(np.mean(rel < 0.01)) if len(rel) else None}
    return result, exclusion


# --------------------------------------------------------------------------- run

def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else (str(value) if np.isinf(value) else None)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _load_slim_day(config: dict[str, Any], manifest: Path, day: str, *, partial: bool, columns: list[str]) -> pd.DataFrame | None:
    try:
        frame, _ = _day_frame(config, manifest, day, partial=partial)
    except ValueError:
        return None
    keep = [c for c in columns if c in frame]
    return frame[keep].copy()


def run_ceiling(
    config: dict[str, Any], manifest: Path, *, ceiling_config: Path | None = None,
    include_partial: bool = False, days: list[str] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None, now: datetime | None = None,
) -> Path:
    section, hashes = load_ceiling_config(ceiling_config)
    started = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    raw_root = project_path(config, "raw_dir")
    available = _experiment_days(manifest, include_partial=include_partial, raw_root=raw_root)
    if days:
        unknown = sorted(set(days) - {d for d, _ in available})
        if unknown:
            raise ValueError(f"days not available in the experiment: {unknown}")
        available = [(d, c) for d, c in available if d in set(days)]
    if not available:
        raise ValueError("no UTC days to analyse; use --include-partial only for smoke")
    smoke = include_partial or bool(days) or any(not c for _, c in available)
    runs_root = project_path(config, "runs_dir") / f"long_{manifest.parent.name}"
    output = runs_root / "ceiling" / started.strftime("%Y%m%dT%H%M%SZ")
    suffix = 1
    while output.exists():
        output = runs_root / "ceiling" / f"{started:%Y%m%dT%H%M%SZ}_{suffix}"
        suffix += 1
    output.mkdir(parents=True, exist_ok=False)
    total_steps = 5 + len(section["horizons_s"])
    step = 0

    def report(message: str) -> None:
        nonlocal step
        step += 1
        if progress:
            progress({"phase": "ceiling", "step": step, "total": total_steps, "message": message,
                      "elapsed_s": (datetime.now(timezone.utc) - started).total_seconds()})

    day_names = [d for d, _ in available]
    # Parameters and their hashes are locked to disk before any data is touched.
    atomic_write_json(_json_safe({"stage3_ceiling": section, **hashes, "experiment_id": manifest.parent.name,
                                  "days": available, "mode": "SMOKE" if smoke else "full",
                                  "locked_utc": started.isoformat()}), output / "ceiling_params.json")
    report(f"loading {len(day_names)} day(s) plus context on one continuous grid")
    regimes = section["regimes"]
    columns = ["timestamp", "session_id", "mid", "best_bid", "best_ask", "spread_bps",
               str(regimes["volatility_feature"]), str(regimes["obi_feature"])] + [c for c, _ in _FLAG_DEFAULTS]
    context = int(section.get("context_days", 1))
    first, last = pd.Timestamp(day_names[0], tz="UTC"), pd.Timestamp(day_names[-1], tz="UTC")
    complete = dict(available)
    frames = []
    for offset in range(context, 0, -1):
        frames.append(_load_slim_day(config, manifest, (first - pd.Timedelta(days=offset)).strftime("%Y-%m-%d"),
                                     partial=False, columns=columns))
    for day in pd.date_range(first, last, freq="D"):
        name = day.strftime("%Y-%m-%d")
        frames.append(_load_slim_day(config, manifest, name, partial=not complete.get(name, False), columns=columns))
    for offset in range(1, context + 1):
        frames.append(_load_slim_day(config, manifest, (last + pd.Timedelta(days=offset)).strftime("%Y-%m-%d"),
                                     partial=False, columns=columns))
    grid = continuous_grid(frames, start=first - pd.Timedelta(days=context),
                           end=last + pd.Timedelta(days=1 + context) - pd.Timedelta(seconds=1))
    report("defects, ±buffers over [t, t+h], exact future quotes, causal regime variables")
    prepared, intervals = prepare_grid(grid, section)
    day_of = pd.DatetimeIndex(prepared["timestamp"]).strftime("%Y-%m-%d")
    report_mask = np.isin(day_of, day_names)
    edges = fit_regime_edges(prepared, report_mask, section)
    edges.update({"days": day_names, "experiment_id": manifest.parent.name})
    collected: dict[str, list[pd.DataFrame]] = {k: [] for k in ("move", "oracle", "volatility", "hour", "obi")}
    violations = checked = 0
    midnight: dict[str, dict[str, Any]] = {}
    for horizon in [int(h) for h in section["horizons_s"]]:
        report(f"horizon {horizon}s: non-overlapping phases and aggregates")
        all_points = horizon_points(prepared, horizon, np.arange(horizon), report_mask, edges, section)
        bound = -(all_points["spread_entry_bps"] + all_points["spread_exit_bps"]) - 1e-6
        violations += int((all_points["oracle"] < bound).sum())
        checked += len(all_points)
        entry = pd.DatetimeIndex(all_points["timestamp"])
        crossing = entry.normalize() != (entry + pd.Timedelta(seconds=horizon)).normalize()
        midnight[str(horizon)] = {"eligible_entries": int(len(all_points)),
                                  "eligible_entries_crossing_midnight": int(crossing.sum()),
                                  "nights_with_crossing_paths": int(entry[crossing].normalize().nunique())}
        offsets = phase_offsets(horizon, int(section["max_phases"]))
        points = all_points.loc[np.isin(all_points["phase"], offsets)]
        tables = aggregate_horizon(points, horizon, section, edges)
        for key in collected:
            collected[key].append(tables[key])
    report("writing tables, regime edges and sanity checks")
    joined = {k: pd.concat([t for t in v if not t.empty], ignore_index=True) for k, v in collected.items()}
    for name in ("move", "oracle", "volatility"):
        joined[name] = joined[name].rename(columns={"day_key": "day"})
    move = joined["move"]
    stage2 = _latest_stage2(runs_root)
    sanity, exclusion = sanity_checks(prepared, report_mask, move.rename(columns={"day": "day_key"}),
                                      violations, checked, day_names, section, stage2, midnight)
    candidates = prereg_candidates(joined["oracle"], joined["volatility"], section,
                                   complete_days=sum(1 for _, c in available if c))
    accuracy_cols = ["horizon_s", "scope", "day", "cost_bps", "n_phases", "n_median", "n_min", "n_days", "insufficient",
                     "abs_move_mean_median", "spread_cost_mean_median", "oracle_mean_median", "wrong_mean_median",
                     "p_star_analytic_median", "p_star_analytic_phase_min", "p_star_analytic_phase_max",
                     "p_star_empirical_median", "p_star_empirical_phase_min", "p_star_empirical_phase_max",
                     "accuracy_class"]
    oracle_cols = [c for c in joined["oracle"] if not c.startswith("p_star") and c != "accuracy_class"]
    intervals_out = intervals.copy()
    in_scope = pd.Series(False, index=intervals_out.index)
    if not intervals_out.empty:
        for day in day_names:
            lo = pd.Timestamp(day, tz="UTC")
            hi = lo + pd.Timedelta(days=1)
            in_scope |= (intervals_out["buffered_end"] >= lo) & (intervals_out["buffered_start"] < hi)
    intervals_out["touches_reported_days"] = in_scope.to_numpy()
    tables = {
        "move_distribution.csv": move, "oracle_ceiling.csv": joined["oracle"][oracle_cols],
        "required_accuracy.csv": joined["oracle"][accuracy_cols], "regime_volatility.csv": joined["volatility"],
        "regime_hour.csv": joined["hour"], "regime_obi_tails.csv": joined["obi"],
        "excluded_intervals.csv": intervals_out, "exclusion_by_day.csv": exclusion,
        "prereg_candidates.csv": candidates,
    }
    for name, table in tables.items():
        atomic_write_dataframe(table, output / name)
    atomic_write_json(_json_safe(edges), output / "regime_edges.json")
    atomic_write_json(_json_safe(sanity), output / "sanity_checks.json")
    report("manifest with input hashes")
    sessions = recording_sessions(manifest, raw_root)
    inputs = []
    for session_id in sessions.get("session_id", []):
        path = project_path(config, "processed_dir") / session_id / "research_table.parquet"
        if path.exists() and set(grid["session_id"].dropna().unique()) & {session_id}:
            inputs.append({"session_id": session_id, "path": str(path), "bytes": path.stat().st_size,
                           "sha256": sha256_file(path)})
    code = Path(__file__)
    atomic_write_json(_json_safe({
        "experiment_id": manifest.parent.name, "mode": "SMOKE ONLY" if smoke else "full",
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "days": [{"day": d, "complete_utc_day": c} for d, c in available],
        "context_days": context, "grid_start": grid["timestamp"].min(), "grid_end": grid["timestamp"].max(),
        **hashes, "stage3_ceiling": section,
        "params_lock_sha256": sha256_file(output / "ceiling_params.json"),
        "inputs": inputs, "stage2_reference": str(stage2) if stage2 else None,
        "stage2_reference_horizon_comparison_sha256": sha256_file(stage2 / "horizon_comparison.csv") if stage2 else None,
        "git_commit": git_commit(PROJECT_ROOT), "code_sha256": sha256_file(code),
        "environment": environment_manifest(["numpy", "pandas", "pyarrow", "matplotlib"]),
        "tables": TABLE_NAMES, "regime_edges_scope": "fitted on the analysed week (descriptive, not out-of-sample)",
    }), output / "ceiling_manifest.json")
    report("plots and Markdown report")
    render_ceiling_report(output)
    return output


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


def _bands(ax: Any, bands: list[float]) -> None:
    ax.axhspan(0, bands[0], color="#1baf7a", alpha=0.08, lw=0)
    ax.axhspan(bands[0], bands[1], color="#eda100", alpha=0.10, lw=0)
    for band in bands:
        ax.axhline(band, color=MUTED, lw=1, ls="--")
        ax.text(1.0, band, f" {band:.0%}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=MUTED)


def _capped(values: Any, cap: float = 1.5) -> np.ndarray:
    array = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf], cap).to_numpy(float)
    return np.minimum(array, cap)


def _plots(analysis: Path, data: dict[str, pd.DataFrame], params: dict[str, Any]) -> list[str]:
    figs = analysis / "plots"
    figs.mkdir(exist_ok=True)
    section = params["stage3_ceiling"]
    base = float(section["base_cost_scenario_bps"])
    costs = [float(c) for c in section["round_trip_cost_scenarios_bps"]]
    bands = [float(b) for b in section["required_accuracy_bands"]]
    move = data["move_distribution.csv"]
    week = move.loc[move["scope"] == "week"].sort_values("horizon_s")
    names = []

    fig, ax = plt.subplots(figsize=(9, 5))
    qcols = [c for c in week if c.startswith("abs_move_q") and c.endswith("_median")]
    for i, col in enumerate(qcols):
        label = "q" + col.split("_q")[1].split("_")[0]
        ax.plot(week["horizon_s"], week[col], marker="o", ms=4, lw=2, color=PALETTE[i % 8], label=f"|Δmid| {label}")
    spread = float(week["spread_entry_mean_median"].mean() / 2 + week["spread_exit_mean_median"].mean() / 2)
    for cost in costs:
        ax.axhline(cost, color=MUTED, lw=0.8, ls=":")
        ax.text(1.0, cost, f" C={cost:g}", transform=ax.get_yaxis_transform(), va="center", fontsize=7, color=MUTED)
    ax.axhline(base + spread, color=INK, lw=1.2, ls="--", label=f"базовый C={base:g} + средний спред ({spread:.2f})")
    ax.set_xscale("log")
    _style(ax, "Квантили |Δmid| по горизонтам (неделя, медиана по фазам)", "горизонт, с (лог)", "б.п.")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(figs / "1_move_quantiles.png", dpi=140); plt.close(fig)
    names.append("1_move_quantiles.png")

    oracle = data["oracle_ceiling.csv"]
    ow = oracle.loc[oracle["scope"] == "week"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, cost in enumerate(costs):
        part = ow.loc[ow["cost_bps"] == cost].sort_values("horizon_s")
        ax.plot(part["horizon_s"], part["frac_oracle_net_positive_median"], marker="o", ms=4,
                lw=2.4 if cost == base else 1.6, color=PALETTE[i % 8], label=f"C={cost:g}" + (" (база)" if cost == base else ""))
    ax.set_xscale("log"); ax.set_ylim(0, 1)
    _style(ax, "Доля моментов, где идеальный taker-прогноз окупил бы C", "горизонт, с (лог)", "доля oracle_net > 0")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(figs / "2_oracle_positive_share.png", dpi=140); plt.close(fig)
    names.append("2_oracle_positive_share.png")

    acc = data["required_accuracy.csv"]
    vol = data["regime_volatility.csv"]
    lookbacks = sorted(vol["vol_lookback_s"].dropna().unique()) if not vol.empty else []
    fig, axes = plt.subplots(1, max(1, len(lookbacks)), figsize=(6 * max(1, len(lookbacks)), 5), sharey=True, squeeze=False)
    for ax, lookback in zip(axes[0], lookbacks or [None]):
        allw = acc.loc[(acc["scope"] == "week") & (acc["cost_bps"] == base)].sort_values("horizon_s")
        _bands(ax, bands)
        ax.plot(allw["horizon_s"], _capped(allw["p_star_analytic_median"]), color=INK, lw=2, marker="o", ms=4, label="все")
        if lookback is not None:
            for i, tercile in enumerate(TERCILE_LABELS):
                part = vol.loc[(vol["scope"] == "week") & (vol["cost_bps"] == base) & (vol["vol_lookback_s"] == lookback)
                               & (vol["vol_tercile"] == tercile)].sort_values("horizon_s")
                ax.plot(part["horizon_s"], _capped(part["p_star_analytic_median"]), marker="o", ms=4, lw=2,
                        color=PALETTE[i], label=f"RV {int(lookback)} с: {tercile}")
                ax.fill_between(part["horizon_s"], _capped(part["p_star_analytic_phase_min"]),
                                _capped(part["p_star_analytic_phase_max"]), color=PALETTE[i], alpha=0.12, lw=0)
        ax.set_xscale("log"); ax.set_ylim(0.45, 1.5)
        _style(ax, f"p* при C={base:g} б.п. по терцилям прошлой волатильности" + (f" ({int(lookback)} с)" if lookback else ""),
               "горизонт, с (лог)", "p* (>1 — недостижимо; срезано на 1,5)")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(figs / "3_p_star_by_volatility.png", dpi=140); plt.close(fig)
    names.append("3_p_star_by_volatility.png")

    hour = data["regime_hour.csv"]
    hb = hour.loc[hour["cost_bps"] == base]
    if not hb.empty:
        matrix = hb.pivot(index="hour_utc", columns="horizon_s", values="p_star_analytic_median").sort_index()
        insufficient = hb.pivot(index="hour_utc", columns="horizon_s", values="insufficient").reindex_like(matrix)
        fig, ax = plt.subplots(figsize=(9, 9))
        shown = np.minimum(matrix.replace(np.inf, 1.5).to_numpy(float), 1.5)
        image = ax.imshow(shown, aspect="auto", cmap="Blues_r", vmin=0.5, vmax=1.5)
        for (r, c), value in np.ndenumerate(matrix.to_numpy(float)):
            text = "∞" if np.isinf(value) else ("нет данных" if not np.isfinite(value) else f"{value:.2f}")
            if bool(insufficient.to_numpy()[r, c]):
                text += "*"
            ax.text(c, r, text, ha="center", va="center", fontsize=7, color=INK if not shown[r, c] < 0.9 else "white")
        ax.set_xticks(range(matrix.shape[1]), [str(int(x)) for x in matrix.columns])
        ax.set_yticks(range(matrix.shape[0]), [f"{int(h):02d}" for h in matrix.index])
        ax.set_title(f"p* по часам UTC × горизонт, C={base:g} б.п. (* — n < {int(section['minimum_cell_n'])})",
                     loc="left", fontsize=11, color=INK)
        ax.set_xlabel("горизонт, с", color=MUTED); ax.set_ylabel("час UTC входа", color=MUTED)
        fig.colorbar(image, ax=ax, label="p* (срезано на 1,5)")
        fig.tight_layout(); fig.savefig(figs / "4_p_star_hour_heatmap.png", dpi=140); plt.close(fig)
        names.append("4_p_star_hour_heatmap.png")

    obi = data["regime_obi_tails.csv"]
    ob = obi.loc[obi["cost_bps"] == base] if not obi.empty else obi
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, tail in enumerate(ob["obi_tail"].unique() if not ob.empty else []):
        part = ob.loc[ob["obi_tail"] == tail].sort_values("horizon_s")
        ax.plot(part["horizon_s"], part["abs_move_mean_median"], marker="o", ms=4, lw=2, color=PALETTE[i % 8], label=tail)
        thin = part.loc[part["insufficient"].astype(bool)]
        ax.plot(thin["horizon_s"], thin["abs_move_mean_median"], ls="none", marker="o", ms=8,
                mfc="white", mec=PALETTE[i % 8], mew=1.5)
    ax.set_xscale("log")
    _style(ax, f"E|Δmid| в хвостах |{section['regimes']['obi_feature']}| (неделя, разведочно; полый маркер — n < "
               f"{int(section['minimum_cell_n'])})", "горизонт, с (лог)", "E|Δmid|, б.п.")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(figs / "5_obi_tail_moves.png", dpi=140); plt.close(fig)
    names.append("5_obi_tail_moves.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    _bands(ax, bands)
    daily = acc.loc[(acc["scope"] == "day") & (acc["cost_bps"] == base)]
    for i, day in enumerate(sorted(daily["day"].unique())):
        part = daily.loc[daily["day"] == day].sort_values("horizon_s")
        ax.plot(part["horizon_s"], _capped(part["p_star_analytic_median"]), marker="o", ms=4, lw=1.6, color=PALETTE[i % 8], label=day)
    allw = acc.loc[(acc["scope"] == "week") & (acc["cost_bps"] == base)].sort_values("horizon_s")
    ax.plot(allw["horizon_s"], _capped(allw["p_star_analytic_median"]), color=INK, lw=2.4, ls="--", label="неделя")
    ax.set_xscale("log"); ax.set_ylim(0.45, 1.5)
    _style(ax, f"p* по дням, C={base:g} б.п. (устойчивость)", "горизонт, с (лог)", "p* (срезано на 1,5)")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(figs / "6_p_star_by_day.png", dpi=140); plt.close(fig)
    names.append("6_p_star_by_day.png")
    return names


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


def _h(horizon: int | None) -> str:
    return "не найден" if horizon is None else f"{horizon} с"


def _insights(acc: pd.DataFrame, vol: pd.DataFrame, section: dict[str, Any], main_lb: int) -> list[str]:
    """Plain-language facts read off the saved week tables (no new thresholds)."""
    base = float(section["base_cost_scenario_bps"])
    limit = float(section["candidate_max_p_star"])
    week = acc.loc[(acc["scope"] == "week") & ~acc["insufficient"].astype(bool)]
    lines = []
    at_base = week.loc[week["cost_bps"] == base]
    if not at_base.empty:
        best = at_base.loc[at_base["p_star_analytic_median"].idxmin()]
        lines.append(f"- Наименьший p\\* при C = {base:g} б.п. по всем данным: {_pct(best.p_star_analytic_median)} "
                     f"на h = {int(best.horizon_s)} с (E|m| = {_f(best.abs_move_mean_median)} б.п.).")
    reach = []
    for cost in sorted(week["cost_bps"].unique()):
        part = week.loc[(week["cost_bps"] == cost) & (week["p_star_analytic_median"] <= limit)]
        if len(part):
            reach.append(f"C = {cost:g} б.п. → от {int(part['horizon_s'].min())} с")
    lines.append(f"- Сценарии издержек, при которых p\\* ≤ {limit:.0%} достигается хоть на одном горизонте (все данные, "
                 "достаточный n): " + ("; ".join(reach) if reach else "нет") + ".")
    if not vol.empty:
        vw = vol.loc[(vol["scope"] == "week") & (vol["cost_bps"] == base) & (vol["vol_lookback_s"] == main_lb)]
        sufficient = vw.loc[~vw["insufficient"].astype(bool)]
        if not sufficient.empty:
            best = sufficient.loc[sufficient["p_star_analytic_median"].idxmin()]
            lines.append(f"- Лучшая достаточная ячейка по волатильности (RV {main_lb} с): терциль {best.vol_tercile}, "
                         f"h = {int(best.horizon_s)} с, p\\* = {_pct(best.p_star_analytic_median)}.")
        ratios = []
        for _, part in vw.groupby("horizon_s"):
            lo = part.loc[part["vol_tercile"] == "low", "abs_move_mean_median"]
            hi = part.loc[part["vol_tercile"] == "high", "abs_move_mean_median"]
            if len(lo) and len(hi) and float(lo.iloc[0]) > 0:
                ratios.append(float(hi.iloc[0]) / float(lo.iloc[0]))
        if ratios:
            lines.append(f"- В верхней терцили прошлой RV {main_lb} с E|m| в {min(ratios):.1f}–{max(ratios):.1f} раза больше, "
                         "чем в нижней; издержки фиксированы, поэтому p\\* заметно ниже, но см. таблицы выше.")
    return lines


def _read(analysis: Path, name: str) -> pd.DataFrame:
    path = analysis / name
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def render_ceiling_report(analysis: Path) -> Path:
    """Rebuild plots and ceiling_report.md from saved tables only (no recomputation)."""
    analysis = Path(analysis)
    params = json.loads((analysis / "ceiling_params.json").read_text(encoding="utf-8"))
    manifest = json.loads((analysis / "ceiling_manifest.json").read_text(encoding="utf-8"))
    sanity = json.loads((analysis / "sanity_checks.json").read_text(encoding="utf-8"))
    edges = json.loads((analysis / "regime_edges.json").read_text(encoding="utf-8"))
    data = {name: _read(analysis, name) for name in TABLE_NAMES}
    for frame in data.values():
        for col in frame.columns:
            if col.startswith("p_star") and frame[col].dtype == object:
                frame[col] = pd.to_numeric(frame[col].replace({"inf": np.inf}), errors="coerce")
    section = params["stage3_ceiling"]
    base = float(section["base_cost_scenario_bps"])
    limit = float(section["candidate_max_p_star"])
    bands = [float(b) for b in section["required_accuracy_bands"]]
    plots = _plots(analysis, data, params)
    acc, vol, move = data["required_accuracy.csv"], data["regime_volatility.csv"], data["move_distribution.csv"]
    oracle = data["oracle_ceiling.csv"]
    smoke = manifest["mode"] != "full"
    main_lb = None
    feature = str(section["regimes"]["volatility_feature"])
    for lb in section["regimes"]["volatility_lookback_s"]:
        if feature == f"realized_vol_{int(lb)}s":
            main_lb = int(lb)
    main_lb = main_lb or int(section["regimes"]["volatility_lookback_s"][0])

    def cell(frame: pd.DataFrame, **filters: Any) -> pd.Series | None:
        mask = pd.Series(True, index=frame.index)
        for key, value in filters.items():
            mask &= frame[key] == value
        part = frame.loc[mask]
        return part.iloc[0] if len(part) else None

    horizons = [int(h) for h in section["horizons_s"]]

    def first_below(frame: pd.DataFrame, **filters: Any) -> int | None:
        for h in horizons:
            row = cell(frame, horizon_s=h, cost_bps=base, scope="week", **filters)
            if row is not None and np.isfinite(row["p_star_analytic_median"]) and row["p_star_analytic_median"] <= limit \
                    and not bool(row["insufficient"]):
                return h
        return None

    lines = [f"# Stage 3 — экономический потолок движений (эксперимент {manifest['experiment_id']})", ""]
    if smoke:
        lines += ["> **SMOKE ONLY.** Неполные дни или подмножество дней; результаты не являются описанием недели.", ""]
    days = manifest["days"]
    lines += [
        f"Дни (UTC, по времени входа): {', '.join(d['day'] + ('' if d['complete_utc_day'] else ' (неполный)') for d in days)}. "
        f"Запуск {manifest['started_utc']}, код `{(manifest.get('git_commit') or 'n/a')[:10]}`, "
        f"хэш параметров `{manifest['section_sha256'][:16]}…`.", "",
        "## Что измерялось", "",
        "Это **описание одной недели без моделей**. Для каждого горизонта h берём моменты входа t на неперекрывающейся "
        "сетке `t mod h = фаза` (UTC). Для каждой фазы считаем метрики отдельно, а в таблицы выводим **медиану по фазам** "
        "и разброс (min–max). Фазы используют одни и те же данные со сдвигом, поэтому они **не независимы**: разброс "
        "показывает чувствительность к выбору сетки, а не доверительный интервал.", "",
        "- `|Δmid|` — модуль изменения mid за h, б.п. логарифма.",
        "- `oracle gross` — результат при идеальном знании направления, вход и выход по рынку (taker): "
        "`max(log(bid[t+h]/ask[t]), log(bid[t]/ask[t+h]))`. Это верхняя граница для любой taker-стратегии без учёта глубины.",
        f"- `C` — издержки сверх уже пересечённого bid/ask (комиссия и проскальзывание), сценарии "
        f"{', '.join(f'{c:g}' for c in section['round_trip_cost_scenarios_bps'])} б.п.; базовый C = {base:g} б.п. "
        f"(taker {section['fees']['taker_bps_per_side']} б.п. × 2 — **предположение о тарифе, сверить с аккаунтом**).",
        "- **Требуемая точность p\\*.** Если направление угадано, taker получает примерно `+|m| − s`, если нет — `−|m| − s`, "
        "где m — движение mid, s — половина спреда на входе плюс половина на выходе. Средний результат при точности p "
        "равен `p(E|m| − E s) + (1 − p)(−E|m| − E s)`. Приравнивая его к C, получаем "
        "`p* = 0,5 + (E[s] + C) / (2·E|m|)`. Простыми словами: чем больше типичное движение по сравнению с издержками, "
        "тем ближе нужная точность к 50%. Если p\\* > 100%, окупить издержки нельзя даже идеальным прогнозом в среднем "
        "(`unreachable`). Эмпирическая версия решает `p·E[выигрыш|верно] + (1 − p)·E[выигрыш|неверно] = C` на реальных котировках.",
        f"- Классы: p\\* ≤ {bands[0]:.0%} — «реалистично», {bands[0]:.0%}–{bands[1]:.0%} — «трудно», "
        f"> {bands[1]:.0%} — «практически недостижимо», > 100% — «недостижимо».",
        f"- Ориентир: фактическая доля верных знаков замороженной Ridge в Stage 2 — "
        f"{_f(sanity.get('stage2_ridge_sign_accuracy', {}).get('observed_min'))}–"
        f"{_f(sanity.get('stage2_ridge_sign_accuracy', {}).get('observed_max'))} "
        "по дням на общих горизонтах (" + ", ".join(f"{h} с: {_f(v[0])}–{_f(v[1])}" for h, v in
                                                sanity.get("stage2_ridge_sign_accuracy", {}).get("by_horizon", {}).items())
        + "; описательный ориентир, не цель).",
        f"- Ячейки с медианой < {int(section['minimum_cell_n'])} неперекрывающихся точек на фазу помечены `insufficient`.",
        "- Качество данных: семантика Stage 2 (пропуски записи, невалидный/ресинхронизированный/устаревший стакан, "
        f"перекрытие сессий) с буферами −{section['exclusion_before_s']}/+{section['exclusion_after_s']} с; весь интервал "
        "[t, t+h] должен быть чистым. Неделя собрана в единую секундную сетку, поэтому горизонты до 3600 с переходят через полночь UTC.",
        "", "## Горизонт → движение, потолок и требуемая точность (неделя)", "",
        f"C = {base:g} б.п. «Высокая вол.» — верхняя терциль прошлой RV {main_lb} с.", "",
        "| h, с | n (медиана/фаза) | E\\|m\\|, б.п. | медиана \\|m\\| | E[s], б.п. | медиана oracle gross | доля oracle_net>0 | p\\* все | p\\* эмп. | p\\* высокая вол. | класс (все) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for h in horizons:
        a = cell(acc, horizon_s=h, cost_bps=base, scope="week")
        m = cell(move, horizon_s=h, scope="week")
        o = cell(oracle, horizon_s=h, cost_bps=base, scope="week")
        v = cell(vol, horizon_s=h, cost_bps=base, scope="week", vol_lookback_s=main_lb, vol_tercile="high") if not vol.empty else None
        if a is None or m is None:
            continue
        flag = " ⚠" if bool(a["insufficient"]) else ""
        lines.append(f"| {h} | {_f(a['n_median'], 0)}{flag} | {_f(m['abs_move_mean_median'])} | {_f(m['abs_move_q50_median'])} | "
                     f"{_f(a['spread_cost_mean_median'])} | {_f(o['oracle_q50_median'] if o is not None else np.nan)} | "
                     f"{_pct(o['frac_oracle_net_positive_median'] if o is not None else np.nan)} | {_pct(a['p_star_analytic_median'])} | "
                     f"{_pct(a['p_star_empirical_median'])} | {_pct(v['p_star_analytic_median'] if v is not None else np.nan)} | {a['accuracy_class']} |")
    lines += ["", "Полные таблицы: `move_distribution.csv`, `oracle_ceiling.csv`, `required_accuracy.csv`.", "",
              "## Режимы", "", f"### Волатильность (терцили прошлой RV, C = {base:g} б.п., неделя)", "",
              "Границы терцилей посчитаны **по всей анализируемой неделе** — это описание, а не тест; сами границы сохранены "
              "в `regime_edges.json`, чтобы следующий эксперимент взял их замороженными.", ""]
    for lb, item in edges.get("volatility", {}).items():
        lines.append(f"- RV {lb} с: границы {', '.join(_f(x, 3) for x in item.get('edges_bps', []))} б.п. (n = {item.get('n')}).")
    lines += ["", "| h, с | RV окно | терциль | n/фаза | дней | E\\|m\\| | p\\* | разброс по фазам | класс |", "|---:|---:|---|---:|---:|---:|---:|---|---|"]
    if not vol.empty:
        vw = vol.loc[(vol["scope"] == "week") & (vol["cost_bps"] == base)].sort_values(["vol_lookback_s", "horizon_s", "vol_tercile"])
        order = {t: i for i, t in enumerate(TERCILE_LABELS)}
        vw = vw.assign(_o=vw["vol_tercile"].map(order)).sort_values(["vol_lookback_s", "horizon_s", "_o"])
        for r in vw.itertuples():
            lines.append(f"| {r.horizon_s} | {int(r.vol_lookback_s)} | {r.vol_tercile} | {_f(r.n_median, 0)}{' ⚠' if r.insufficient else ''} | "
                         f"{int(r.n_days)} | {_f(r.abs_move_mean_median)} | {_pct(r.p_star_analytic_median)} | "
                         f"{_pct(r.p_star_analytic_phase_min)}–{_pct(r.p_star_analytic_phase_max)} | {r.accuracy_class} |")
    hour = data["regime_hour.csv"]
    lines += ["", f"### Час суток UTC (C = {base:g} б.п.)", "",
              "Тепловая карта — `plots/4_p_star_hour_heatmap.png`, таблица — `regime_hour.csv`. "
              "Для длинных горизонтов в одном часе мало неперекрывающихся точек (≈ 7 на фазу за неделю при h = 3600 с), "
              "такие ячейки помечены `*`/`insufficient`.", ""]
    if not hour.empty:
        hb = hour.loc[(hour["cost_bps"] == base) & ~hour["insufficient"].astype(bool)]
        for h in horizons:
            part = hb.loc[hb["horizon_s"] == h]
            if part.empty:
                lines.append(f"- h = {h} с: все часовые ячейки `insufficient`.")
                continue
            best = part.loc[part["p_star_analytic_median"].idxmin()]
            worst = part.loc[part["p_star_analytic_median"].idxmax()]
            lines.append(f"- h = {h} с: лучший час {int(best.hour_utc):02d} UTC (p\\* {_pct(best.p_star_analytic_median)}, "
                         f"E|m| {_f(best.abs_move_mean_median)}), худший {int(worst.hour_utc):02d} UTC "
                         f"(p\\* {_pct(worst.p_star_analytic_median)}, E|m| {_f(worst.abs_move_mean_median)}); "
                         f"достаточных часов {len(part)}/24.")
    obi = data["regime_obi_tails.csv"]
    lines += ["", f"### Хвосты |{section['regimes']['obi_feature']}| (разведочно, направление не оценивается)", "",
              "| h, с | хвост | порог | n/фаза | E\\|m\\| | медиана oracle | p\\* |", "|---:|---|---:|---:|---:|---:|---:|"]
    if not obi.empty:
        for r in obi.loc[obi["cost_bps"] == base].sort_values(["horizon_s"]).itertuples():
            lines.append(f"| {r.horizon_s} | {r.obi_tail} | {_f(r.abs_obi_threshold, 3)} | {_f(r.n_median, 0)}{' ⚠' if r.insufficient else ''} | "
                         f"{_f(r.abs_move_mean_median)} | {_f(r.oracle_q50_median)} | {_pct(r.p_star_analytic_median)} |")
    lines += ["", "## Санити-проверки", ""]
    ob = sanity.get("oracle_lower_bound", {})
    lines.append(f"- oracle gross ≥ −(spread_entry + spread_exit): проверено {ob.get('points_checked')} точек, нарушений {ob.get('violations')}.")
    mv = sanity.get("move_vs_stage2", {})
    lines.append(f"- E|m| против Stage 2 `absolute_expected_move_bps`: статус {mv.get('status')}, "
                 f"макс. относительное расхождение {_pct(mv.get('max_abs_relative_difference'))} (допуск {_pct(mv.get('tolerance'))}).")
    ex = sanity.get("exclusion_vs_stage2", {})
    lines.append(f"- Исключённое время по дням против Stage 2: {ex.get('status')}; подробности и доля неподходящих точек "
                 "по каждому горизонту — `exclusion_by_day.csv` (чем длиннее h, тем больше исключений, потому что весь "
                 "интервал [t, t+h] должен быть чистым).")
    rv = sanity.get("volatility_feature_recomputation")
    if rv:
        lines.append(f"- Пересчёт {rv['feature']} на непрерывной сетке: медиана относительного расхождения {_f(rv['median_relative_difference'], 4)}, "
                     f"в пределах 1% — {_pct(rv['share_within_1pct'])}.")
    crossing = sanity.get("midnight_crossing")
    if crossing:
        lines.append("- Переход через полночь UTC (годные точки входа, путь которых пересекает 00:00): "
                     + ", ".join(f"{h} с — {item['eligible_entries_crossing_midnight']} из {item['eligible_entries']}"
                                 for h, item in crossing.items()) + ".")
    exclusion = data["exclusion_by_day.csv"]
    if not exclusion.empty:
        cols = [c for c in exclusion if c.startswith("not_eligible_pct_")]
        lines += ["", "| день | невалидно, с | с буфером, с | Stage 2 буфер, с | " + " | ".join(f"не годно {c.split('_')[-1]}" for c in cols) + " |",
                  "|---|---:|---:|---:|" + "---:|" * len(cols)]
        for r in exclusion.to_dict("records"):
            lines.append(f"| {r['day']} | {r['source_invalid_s']} | {r['buffered_invalid_s']} | {_f(r.get('stage2_buffered_excluded_s'), 0)} | "
                         + " | ".join(f"{_f(r[c], 2)}%" for c in cols) + " |")
    warnings = sanity.get("warnings", [])
    lines += ["", "**Предупреждения:**" if warnings else "Предупреждений нет.", ""]
    lines += [f"- {w}" for w in warnings]
    overall = first_below(acc)
    high = first_below(vol, vol_lookback_s=main_lb, vol_tercile="high") if not vol.empty else None
    low = first_below(vol, vol_lookback_s=main_lb, vol_tercile="low") if not vol.empty else None
    lines += ["", "## Выводы (описание этой недели, с оговорками)", "",
              f"- Минимальный горизонт, где p\\* при C = {base:g} б.п. ≤ {limit:.0%} (неделя, медиана по фазам, достаточный n): "
              f"в целом — {_h(overall)}; в высокой волатильности (RV {main_lb} с) — {_h(high)}; в низкой — {_h(low)}.",
              *_insights(acc, vol, section, main_lb),
              "- Это свойство распределения движений одной недели. p\\* — точность, которую **нужно было бы** иметь; "
              "существование прогноза с такой точностью здесь не проверяется.",
              "- Границы режимов подогнаны на той же неделе; на новом периоде терцили могут сместиться.",
              "- Модель издержек не учитывает глубину стакана, задержку, частичное исполнение и funding; комиссия — предположение.",
              "", "## Кандидаты для пререгистрации", "",
              f"Правило (зафиксировано до запуска): неделя p\\* ≤ {limit:.0%} при C = {base:g} б.п., ячейка недели не `insufficient`, "
              f"и p\\* ≤ {limit:.0%} не меньше чем в {section['candidate_minimum_days']} днях.", "",
              "> **Это кандидаты для проверки на новом независимом периоде, а не найденная стратегия.** Они отобраны по данным "
              "этой же недели; при пререгистрации горизонт, режим и границы (`regime_edges.json`) нужно заморозить заранее.", ""]
    cands = data["prereg_candidates.csv"]
    chosen = cands.loc[cands["candidate"].astype(bool)] if not cands.empty else cands
    if chosen.empty:
        lines.append("Кандидатов по этому правилу нет.")
    else:
        lines += ["| h, с | режим | RV окно | терциль | p\\* неделя | p\\* эмп. | дней ≤ порога | диапазон p\\* по дням | дневных ячеек insufficient | примечание |",
                  "|---:|---|---:|---|---:|---:|---:|---|---:|---|"]
        for r in chosen.itertuples():
            lb = "" if pd.isna(r.vol_lookback_s) else str(int(r.vol_lookback_s))
            lines.append(f"| {r.horizon_s} | {r.regime} | {lb} | {r.vol_tercile} | {_pct(r.week_p_star)} | {_pct(r.week_p_star_empirical)} | "
                         f"{r.days_p_star_le_limit}/{r.days_evaluated} | {_pct(r.day_p_star_min)}–{_pct(r.day_p_star_max)} | "
                         f"{r.daily_cells_insufficient} | {r.note if isinstance(r.note, str) else ''} |")
    lines += ["", "## Что проверить человеку", "",
              f"- Реальную комиссию аккаунта (taker/maker, VIP-уровень, скидки): базовый C = {base:g} б.п. — предположение.",
              "- Проскальзывание при реальном размере позиции (здесь только лучший bid/ask, без глубины).",
              "- Что неделя репрезентативна по волатильности; режимные границы перенести замороженными.", "",
              "## Графики", ""]
    lines += [f"![{name}](plots/{name})" for name in plots]
    target = analysis / "ceiling_report.md"
    if target.exists():
        target.unlink()
    atomic_write_text("\n".join(lines) + "\n", target)
    return target


__all__ = [
    "accuracy_class", "aggregate_horizon", "continuous_grid", "empirical_required_accuracy", "fit_regime_edges",
    "horizon_points", "load_ceiling_config", "oracle_taker_bps", "phase_offsets", "prepare_grid",
    "prereg_candidates", "regime_variables", "render_ceiling_report", "required_accuracy", "run_ceiling",
]
