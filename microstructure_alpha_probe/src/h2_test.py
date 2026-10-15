"""Stage 5 / H2: preregistered test of fixed 1–2 h kline signals on a new period.

Signals, horizons, regime edges, p* and costs are frozen (configs/stage5_h2.yaml and the
Stage 4 run). Nothing is fitted here; the evaluation period must be complete before it runs.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from .config import PROJECT_ROOT
from .io_utils import atomic_write_dataframe, atomic_write_json, atomic_write_text, git_commit, sha256_file
from .move_ceiling import phase_offsets
from .screening_analysis import causal_rv
from .screening_data import (
    MINUTE_MS, SCREENING_ROOT, BybitRest, EventLog, assemble_klines, fetch_symbol_klines, load_screening_config,
    to_ms, utc_stamp, write_immutable_parquet,
)
from .statistics import benjamini_hochberg


DEFAULT_H2_CONFIG = PROJECT_ROOT / "configs" / "stage5_h2.yaml"
SIGNALS = ("mom_60", "mom_240", "rev_60", "rev_240", "btc_lead_60", "funding_contrarian", "oi_confirmed_mom_60")


def load_h2_config(path: Path | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    path = Path(path or DEFAULT_H2_CONFIG).resolve()
    section = yaml.safe_load(path.read_text(encoding="utf-8"))["stage5_h2"]
    if tuple(section["signals"]) != SIGNALS:
        raise ValueError("signal list differs from the implemented preregistered rules")
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return section, {"config_path": str(path), "config_file_sha256": sha256_file(path),
                     "section_sha256": hashlib.sha256(canonical.encode()).hexdigest()}


# --------------------------------------------------------------------------- data

def _paged(client: BybitRest, path: str, params: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    rows, bodies, cursor = [], [], ""
    while True:
        reply = client.get(path, {**params, **({"cursor": cursor} if cursor else {})})
        bodies.append(reply["body"])
        rows += reply["response"]["result"].get("list") or []
        cursor = reply["response"]["result"].get("nextPageCursor") or ""
        if not cursor:
            return rows, bodies


def fetch_aux(client: BybitRest, symbol: str, start_ms: int, end_ms: int, root: Path) -> None:
    """Open interest (5 min) and funding history; one immutable file per (kind, symbol, range)."""
    for kind, path, params, cols in (
        ("oi", "/v5/market/open-interest", {"intervalTime": "5min", "limit": 200}, ("timestamp", "openInterest")),
        ("funding", "/v5/market/funding/history", {"limit": 200}, ("fundingRateTimestamp", "fundingRate")),
    ):
        target = root / "raw" / kind / symbol / f"{start_ms}-{end_ms}.parquet"
        if target.exists():
            continue
        request = {"category": "linear", "symbol": symbol, "startTime": start_ms, "endTime": end_ms, **params}
        rows, bodies = _paged(client, path, request)
        frame = pd.DataFrame({"ts_ms": [int(r[cols[0]]) for r in rows], "value": [float(r[cols[1]]) for r in rows]})
        write_immutable_parquet(frame, target, {"request": request, "received_utc": datetime.now(timezone.utc).isoformat(),
                                                "raw_responses": bodies})


def _aux(root: Path, kind: str, symbol: str) -> pd.DataFrame:
    parts = sorted((root / "raw" / kind / symbol).glob("*.parquet"))
    frame = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame(columns=["ts_ms", "value"])
    return frame.drop_duplicates("ts_ms").sort_values("ts_ms").reset_index(drop=True)


def _asof(times_ms: np.ndarray, series: pd.DataFrame) -> np.ndarray:
    """Last value stamped at or before each time (NaN before the first stamp)."""
    if series.empty:
        return np.full(len(times_ms), np.nan)
    stamps = series["ts_ms"].to_numpy(np.int64)
    index = np.searchsorted(stamps, times_ms, side="right") - 1
    values = series["value"].to_numpy(float)
    return np.where(index >= 0, values[np.clip(index, 0, None)], np.nan)


# --------------------------------------------------------------------------- signals

def _past_return(close: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(close), np.nan)
    out[k:] = np.log(close[k:] / close[:-k])
    return out


def signals(close: np.ndarray, start_ms: np.ndarray, *, btc_close: np.ndarray | None,
            funding: pd.DataFrame, oi: pd.DataFrame, oi_lag_min: int) -> dict[str, np.ndarray]:
    """Fixed rules at entry = close of minute t (known at start_ms + 1 min); only data <= entry."""
    entry_ms = start_ms + MINUTE_MS
    r60, r240 = np.sign(_past_return(close, 60)), np.sign(_past_return(close, 240))
    oi_now = _asof(entry_ms - oi_lag_min * MINUTE_MS, oi)
    oi_before = _asof(entry_ms - (oi_lag_min + 60) * MINUTE_MS, oi)
    oi_up = np.where(np.isfinite(oi_now) & np.isfinite(oi_before), oi_now > oi_before, np.nan)
    return {
        "mom_60": r60, "mom_240": r240, "rev_60": -r60, "rev_240": -r240,
        "btc_lead_60": np.sign(_past_return(btc_close, 60)) if btc_close is not None else np.full(len(close), np.nan),
        "funding_contrarian": -np.sign(_asof(entry_ms, funding)),
        "oi_confirmed_mom_60": np.where(oi_up == 1, r60, np.where(oi_up == 0, 0.0, np.nan)),
    }


def evaluate_pair(close: np.ndarray, start_ms: np.ndarray, signal: np.ndarray, high: np.ndarray, *, horizon: int,
                  cost_bps: float, period: tuple[int, int, int], max_phases: int) -> pd.DataFrame:
    """Non-overlapping trades on the UTC phase grid; every minute of [t, t+h] must exist."""
    start, end, split = period
    n = len(close)
    entry = np.arange(max(0, n - horizon))
    missing = ~np.isfinite(close)
    prefix = np.r_[0, np.cumsum(missing)]
    clean = (prefix[entry + horizon + 1] - prefix[entry]) == 0
    phase = (start_ms[entry] // MINUTE_MS) % horizon
    s = signal[entry]
    use = (clean & np.isin(phase, phase_offsets(horizon, max_phases)) & high[entry]
           & np.isfinite(s) & (s != 0) & (start_ms[entry] >= start) & (start_ms[entry] < end))
    idx = entry[use]
    move = 1e4 * np.log(close[idx + horizon] / close[idx])
    side = s[use]
    return pd.DataFrame({"start_ms": start_ms[idx], "phase": phase[use], "half": np.where(start_ms[idx] < split, "H1", "H2"),
                         "day": pd.to_datetime(start_ms[idx], unit="ms", utc=True).strftime("%Y-%m-%d"),
                         "correct": np.sign(move) == side,   # a zero move counts as wrong (conservative)
                         "net_bps": side * move - cost_bps})


def summarize_pair(trades: pd.DataFrame) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for scope, part in (("full", trades), ("H1", trades[trades["half"] == "H1"]), ("H2", trades[trades["half"] == "H2"])):
        g = part.groupby("phase")
        row[f"n_median_{scope}"] = float(g.size().median()) if len(part) else 0.0
        row[f"accuracy_{scope}"] = float(g["correct"].mean().median()) if len(part) else np.nan
        row[f"mean_net_bps_{scope}"] = float(g["net_bps"].mean().median()) if len(part) else np.nan
    daily = trades.groupby("day")["net_bps"].mean()
    row["days"] = int(len(daily))
    if len(daily) >= 3 and daily.std(ddof=1) > 0:
        test = stats.ttest_1samp(daily, 0.0, alternative="greater")
        row["daily_t"], row["p_value"] = float(test.statistic), float(test.pvalue)
    else:
        row["daily_t"], row["p_value"] = np.nan, np.nan
    return row


# --------------------------------------------------------------------------- run

def run_h2(*, config_path: Path | None = None, root: Path = SCREENING_ROOT, runs_root: Path | None = None,
           project_root: Path = PROJECT_ROOT, smoke_period: tuple[str, str, str] | None = None, fetch: bool = True,
           client: BybitRest | None = None, now: datetime | None = None,
           progress: Callable[[str], None] | None = None) -> Path:
    section, hashes = load_h2_config(config_path)
    period = section["period"] if smoke_period is None else dict(zip(("start_utc", "end_utc", "halves_split_utc"), smoke_period))
    start, end, split = (to_ms(period[k]) for k in ("start_utc", "end_utc", "halves_split_utc"))
    max_h = max(int(h) for h in section["horizons_min"])
    now_ms = to_ms(pd.Timestamp(now or datetime.now(timezone.utc)))
    # Partial windows would be stored immutably and never refetched, so the period must be over.
    if end + (max_h + 10) * MINUTE_MS > now_ms:
        raise ValueError(f"evaluation period not complete yet: need data until "
                         f"{pd.Timestamp(end + (max_h + 10) * MINUTE_MS, unit='ms', tz='UTC')}")
    stage4 = project_root / section["stage4_run"]
    finalists = json.loads((stage4 / section["symbols_from"]).read_text(encoding="utf-8"))
    symbols = [f["symbol"] for f in finalists["finalists"] + finalists["benchmarks"]]
    edges = pd.read_csv(stage4 / "regime_edges.csv").set_index("symbol")
    accuracy = pd.read_csv(stage4 / "required_accuracy_by_symbol.csv")
    frozen = accuracy[(accuracy["scope"] == "full") & (accuracy["regime"] == section["regime"])
                      & (accuracy["scenario"] == section["scenario"]) & (accuracy["notional_usd"] == float(section["notional_usd"]))]
    frozen = frozen.set_index(["symbol", "horizon_min"])
    stamp = utc_stamp(now)
    output = (runs_root or project_root / "runs" / "stage5_h2") / stamp
    output.mkdir(parents=True, exist_ok=False)
    fetch_start, fetch_end = start - int(section["history_min"]) * MINUTE_MS, end + (max_h + 1) * MINUTE_MS
    atomic_write_json({"stage5_h2": section, **hashes, "mode": "SMOKE" if smoke_period else "preregistered",
                       "period": period, "symbols": symbols, "locked_utc": datetime.now(timezone.utc).isoformat(),
                       "stage4_finalists_sha256": sha256_file(stage4 / section["symbols_from"]),
                       "stage4_required_accuracy_sha256": sha256_file(stage4 / "required_accuracy_by_symbol.csv"),
                       "stage4_regime_edges_sha256": sha256_file(stage4 / "regime_edges.csv")}, output / "h2_params.json")
    if fetch:
        stage4_section, _ = load_screening_config()
        kline_section = copy.deepcopy(stage4_section)
        kline_section["period"] = {"start_utc": pd.Timestamp(fetch_start, unit="ms", tz="UTC").isoformat(),
                                   "end_utc": pd.Timestamp(fetch_end, unit="ms", tz="UTC").isoformat()}
        kline_section["calibration"] = {}
        client = client or BybitRest(kline_section["api"], EventLog(root / "logs" / f"h2-{stamp}" / "events.jsonl"))
        for symbol in symbols:
            if progress:
                progress(f"fetch {symbol}")
            fetch_symbol_klines(client, kline_section, symbol, root=root)
            fetch_aux(client, symbol, fetch_start, fetch_end, root)
    frames = {s: assemble_klines(s, fetch_start, fetch_end, root=root) for s in symbols}
    btc = frames["BTCUSDT"]["close"].to_numpy(float)
    rows = []
    for symbol in symbols:
        frame = frames[symbol]
        close, start_ms = frame["close"].to_numpy(float), frame["start_ms"].to_numpy(np.int64)
        rv_bps = 1e4 * causal_rv(close, 60)
        high = rv_bps >= float(edges.at[symbol, "edge_q0.667_bps"]) if section["regime"] == "high" else np.isfinite(rv_bps)
        sig = signals(close, start_ms, btc_close=None if symbol == "BTCUSDT" else btc,
                      funding=_aux(root, "funding", symbol), oi=_aux(root, "oi", symbol), oi_lag_min=int(section["oi_lag_min"]))
        for horizon in [int(h) for h in section["horizons_min"]]:
            cell = frozen.loc[(symbol, horizon)]
            for name in SIGNALS:
                if symbol == "BTCUSDT" and name == "btc_lead_60":
                    continue
                trades = evaluate_pair(close, start_ms, sig[name], high, horizon=horizon, cost_bps=float(cell["total_cost_bps"]),
                                       period=(start, end, split), max_phases=int(section["max_phases"]))
                rows.append({"symbol": symbol, "signal": name, "horizon_min": horizon,
                             "frozen_p_star": float(cell["p_star_median"]), "cost_bps": float(cell["total_cost_bps"]),
                             **summarize_pair(trades)})
    table = pd.DataFrame(rows)
    rule = section["success"]
    table["q_value"], _ = benjamini_hochberg(table["p_value"], float(rule["fdr_alpha"]))
    need = table["frozen_p_star"] + float(rule["accuracy_margin_over_p_star"])
    table["passes"] = ((table["accuracy_H1"] >= need) & (table["accuracy_H2"] >= need)
                       & (table["n_median_H1"] >= rule["min_trades_per_half"]) & (table["n_median_H2"] >= rule["min_trades_per_half"])
                       & (table["mean_net_bps_full"] > 0) & (table["q_value"] <= float(rule["fdr_alpha"])))
    atomic_write_dataframe(table, output / "h2_results.csv")
    verdict = "H2 SUPPORTED" if table["passes"].any() else "H2 REJECTED"
    atomic_write_json({"verdict": verdict, "mode": "SMOKE" if smoke_period else "preregistered",
                       "passing_pairs": table.loc[table["passes"], ["symbol", "signal", "horizon_min"]].to_dict("records"),
                       "pairs_tested": int(len(table)), **hashes, "git_commit": git_commit(project_root),
                       "code_sha256": sha256_file(Path(__file__))}, output / "h2_manifest.json")
    render_h2_report(output)
    return output


def render_h2_report(output: Path) -> Path:
    manifest = json.loads((output / "h2_manifest.json").read_text(encoding="utf-8"))
    params = json.loads((output / "h2_params.json").read_text(encoding="utf-8"))
    table = pd.read_csv(output / "h2_results.csv")
    pct = lambda v: "n/a" if pd.isna(v) else f"{100 * v:.1f}%"
    lines = [f"# Stage 5 / H2 — сигналы на 1–2 ч по свечам: **{manifest['verdict']}**", ""]
    if manifest["mode"] == "SMOKE":
        lines += ["> **SMOKE ONLY.** Прогон на уже просмотренном периоде для проверки конвейера; не доказательство.", ""]
    p = params["period"]
    lines += [f"Период: {p['start_utc']} — {p['end_utc']} (половины с {p['halves_split_utc']}). "
              f"Пар «символ × сигнал × горизонт»: {manifest['pairs_tested']}. Хэш пререгистрации `{params['section_sha256'][:16]}…`.", "",
              "Сделка — неперекрывающееся окно h в верхней трети прошлой волатильности (границы Stage 4), вход и выход по рынку, "
              "издержки и p* заморожены из Stage 4. Пара проходит, если доля верных знаков ≥ p* + 1 п.п. в обеих половинах, "
              "средний чистый результат > 0 и q (Бенджамини–Хохберг по дневным t-тестам) ≤ 0,05.", "",
              "| символ | сигнал | h | p* | точность H1 | точность H2 | сделок/фаза H1/H2 | чистый, б.п. | q | проходит |",
              "|---|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for r in table.sort_values(["passes", "mean_net_bps_full"], ascending=[False, False]).itertuples():
        lines.append(f"| {r.symbol} | {r.signal} | {r.horizon_min} | {pct(r.frozen_p_star)} | {pct(r.accuracy_H1)} | {pct(r.accuracy_H2)} | "
                     f"{r.n_median_H1:.0f}/{r.n_median_H2:.0f} | {r.mean_net_bps_full:.1f} | "
                     f"{'n/a' if pd.isna(r.q_value) else f'{r.q_value:.3f}'} | {'да' if r.passes else 'нет'} |")
    lines += ["", "Правило остановки: если ни одна пара не прошла, H2 отклонена для этого периода; сигналы не подбираются "
              "и не перепроверяются на тех же данных."]
    target = output / "h2_report.md"
    if target.exists():
        target.unlink()
    atomic_write_text("\n".join(lines) + "\n", target)
    return target
