"""Stage 5 / H1 pilot: do order-book signals predict 15–30 min alt moves? (kill-test, 48 h L1)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import PROJECT_ROOT
from .io_utils import atomic_write_dataframe, atomic_write_json, atomic_write_text, git_commit, sha256_file
from .statistics import safe_correlation


DEFAULT_H1_CONFIG = PROJECT_ROOT / "configs" / "stage5_h1_pilot.yaml"
SIGNALS = ("l1_imbalance", "l1_imbalance_60s", "obi5")


def _obi5(raw: str) -> float:
    book = json.loads(raw)["result"]
    bid = sum(float(size) for _, size in (book.get("b") or [])[:5])
    ask = sum(float(size) for _, size in (book.get("a") or [])[:5])
    return (bid - ask) / (bid + ask) if bid + ask > 0 else np.nan


def symbol_frame(ticks: pd.DataFrame, books: pd.DataFrame, first_s: int, last_s: int) -> pd.DataFrame:
    """Gapless 1 s grid of mid and causal signals; absent seconds stay NaN."""
    grid = pd.DataFrame(index=pd.RangeIndex(first_s, last_s + 1, name="second"))
    t = ticks.assign(second=ticks["second_utc_ms"] // 1000).drop_duplicates("second").set_index("second")
    grid["mid"] = (t["bid"] + t["ask"]) / 2
    size = t["bid_size"] + t["ask_size"]
    grid["l1_imbalance"] = ((t["bid_size"] - t["ask_size"]) / size.where(size > 0))
    grid["l1_imbalance_60s"] = grid["l1_imbalance"].rolling(60, min_periods=30).mean()   # (t-60 s, t]
    grid["obi5"] = np.nan
    if len(books):
        b = books.sort_values("received_utc_ms")
        received = b["received_utc_ms"].to_numpy(np.int64)
        seconds = grid.index.to_numpy(np.int64) * 1000
        index = np.searchsorted(received, seconds, side="right") - 1      # snapshot received <= t
        ok = (index >= 0) & (seconds - received[np.clip(index, 0, None)] <= 90_000)
        values = b["raw"].map(_obi5).to_numpy(float)
        grid.loc[ok, "obi5"] = values[index[ok]]
    return grid


def evaluate(grid: pd.DataFrame, horizon_s: int, *, entry_grid_s: int, coverage: float, high: pd.Series,
             cost_bps: float) -> list[dict]:
    seconds = grid.index.to_numpy(np.int64)
    mid = grid["mid"].to_numpy(float)
    present = np.r_[0, np.cumsum(np.isfinite(mid))]
    entries = np.flatnonzero((seconds % entry_grid_s == 0) & (np.arange(len(seconds)) + horizon_s < len(seconds)))
    exits = entries + horizon_s
    covered = (present[exits + 1] - present[entries]) >= coverage * (horizon_s + 1)
    entries = entries[covered & np.isfinite(mid[entries]) & np.isfinite(mid[exits])]
    target = 1e4 * np.log(mid[entries + horizon_s] / mid[entries])
    phase = (seconds[entries] // entry_grid_s) % max(1, horizon_s // entry_grid_s)
    is_high = high.reindex(seconds[entries]).fillna(False).to_numpy(bool)
    rows = []
    for regime, mask in (("all", np.ones(len(entries), bool)), ("high", is_high)):
        for name in SIGNALS:
            signal = grid[name].to_numpy(float)[entries]
            ics, counts, nets, hits = [], [], [], []
            for p in np.unique(phase[mask]):
                use = mask & (phase == p) & np.isfinite(signal) & (signal != 0)
                if use.sum() < 10:
                    continue
                ics.append(safe_correlation(signal[use], target[use], "spearman"))
                counts.append(int(use.sum()))
                nets.append(float(np.mean(np.sign(signal[use]) * target[use] - cost_bps)))
                hits.append(float(np.mean(np.sign(signal[use]) == np.sign(target[use]))))
            ics = np.asarray(ics, float)
            rows.append({"signal": name, "horizon_s": horizon_s, "regime": regime, "phases": len(counts),
                         "n_median": float(np.median(counts)) if counts else 0.0,
                         "rank_ic_median": float(np.nanmedian(ics)) if np.isfinite(ics).any() else np.nan,
                         "rank_ic_phase_min": float(np.nanmin(ics)) if np.isfinite(ics).any() else np.nan,
                         "rank_ic_phase_max": float(np.nanmax(ics)) if np.isfinite(ics).any() else np.nan,
                         "sign_accuracy": float(np.median(hits)) if hits else np.nan,
                         "mean_net_bps": float(np.median(nets)) if nets else np.nan})
    return rows


def verdict(table: pd.DataFrame, finalists: list[str]) -> str:
    tested = table[(table["regime"] == "all") & table["tested"] & table["symbol"].isin(finalists)]
    if (tested["rank_ic_median"].fillna(0) < 0.10).all():
        return "KILL: order book + taker closed"
    best = tested[tested["rank_ic_median"] >= 0.20].groupby(["signal", "horizon_s"])["symbol"].nunique()
    return "PROMISING: justify full order-book recording" if (best >= 3).any() else "INCONCLUSIVE: record more L1"


def run_h1_pilot(*, config_path: Path | None = None, project_root: Path = PROJECT_ROOT,
                 runs_root: Path | None = None) -> Path:
    config_path = Path(config_path or DEFAULT_H1_CONFIG).resolve()
    section = yaml.safe_load(config_path.read_text(encoding="utf-8"))["stage5_h1_pilot"]
    if tuple(section["signals"]) != SIGNALS:
        raise ValueError("signal list differs from the implemented preregistered rules")
    recording, stage4 = project_root / section["recording"], project_root / section["stage4_run"]
    payload = json.loads((stage4 / section["symbols_from"]).read_text(encoding="utf-8"))
    finalists = [f["symbol"] for f in payload["finalists"]]
    symbols = finalists + [b["symbol"] for b in payload["benchmarks"]]
    edges = pd.read_csv(stage4 / "regime_edges.csv").set_index("symbol")
    acc = pd.read_csv(stage4 / "required_accuracy_by_symbol.csv")
    cells = acc[(acc["scope"] == "full") & (acc["regime"] == "high") & (acc["scenario"] == "taker_taker")
                & (acc["notional_usd"] == 10000.0)].set_index(["symbol", "horizon_min"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (runs_root or project_root / "runs" / "stage5_h1_pilot") / stamp
    output.mkdir(parents=True, exist_ok=False)
    canonical = json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    atomic_write_json({"stage5_h1_pilot": section, "config_file_sha256": sha256_file(config_path),
                       "section_sha256": hashlib.sha256(canonical.encode()).hexdigest(), "symbols": symbols,
                       "locked_utc": datetime.now(timezone.utc).isoformat()}, output / "h1_params.json")
    filters = [("symbol", "in", symbols)]
    ticks = pd.concat([pd.read_parquet(p, filters=filters) for p in sorted((recording / "ticker_samples").glob("part-*.parquet"))])
    books = pd.concat([pd.read_parquet(p, filters=filters, columns=["symbol", "received_utc_ms", "raw"])
                       for p in sorted((recording / "orderbook").glob("part-*.parquet"))])
    first_s, last_s = int(ticks["second_utc_ms"].min() // 1000), int(ticks["second_utc_ms"].max() // 1000)
    rows = []
    for symbol in symbols:
        grid = symbol_frame(ticks[ticks["symbol"] == symbol], books[books["symbol"] == symbol], first_s, last_s)
        minute_mid = grid["mid"][grid.index % 60 == 0]
        rv_bps = 1e4 * np.sqrt((np.log(minute_mid / minute_mid.shift(1)) ** 2).rolling(60, min_periods=60).sum())
        high = rv_bps >= float(edges.at[symbol, "edge_q0.667_bps"])
        for horizon in [int(section["control_horizon_s"])] + [int(h) for h in section["horizons_s"]]:
            minutes = horizon // 60
            cost = float(cells.at[(symbol, minutes), "total_cost_bps"]) if (symbol, minutes) in cells.index else 0.0
            for row in evaluate(grid, horizon, entry_grid_s=int(section["entry_grid_s"]),
                                coverage=float(section["min_path_coverage"]), high=high, cost_bps=cost):
                rows.append({"symbol": symbol, **row, "tested": horizon in section["horizons_s"], "cost_bps": cost,
                             "frozen_p_star_high": float(cells.at[(symbol, minutes), "p_star_median"])
                             if (symbol, minutes) in cells.index else np.nan})
    table = pd.DataFrame(rows)
    atomic_write_dataframe(table, output / "h1_results.csv")
    result = verdict(table, finalists)
    hours = (last_s - first_s) / 3600
    atomic_write_json({"verdict": result, "recording_span_h": hours, "git_commit": git_commit(project_root),
                       "code_sha256": sha256_file(Path(__file__))}, output / "h1_manifest.json")
    pivot = table[table["regime"] == "all"].pivot_table(index="symbol", columns=["signal", "horizon_s"], values="rank_ic_median")
    header = "| символ | " + " | ".join(f"{s} {h} с" for s, h in pivot.columns) + " |"
    body = [f"| {sym} | " + " | ".join("n/a" if pd.isna(v) else f"{v:.3f}" for v in row) + " |" for sym, row in pivot.iterrows()]
    lines = [f"# Stage 5 / H1 pilot — стакан на альтах: **{result}**", "",
             f"48-часовая L1-запись Stage 4 (охват {hours:.1f} ч с разрывом), сигналы и правило заморожены заранее. "
             "Метрика — rank IC сигнала с изменением mid, медиана по неперекрывающимся фазам. 10 с — позитивный контроль "
             "(у BTC в Stage 2 ≈ 0,23), в правило не входит. OFI не проверялся: полный поток обновлений не записывался.", "",
             "Rank IC, все режимы:", "", header, "|---|" + "---:|" * len(pivot.columns), *body, "",
             "Полная таблица (режим high, точность знака, чистый результат после издержек Stage 4) — `h1_results.csv`."]
    atomic_write_text("\n".join(lines) + "\n", output / "h1_report.md")
    return output
