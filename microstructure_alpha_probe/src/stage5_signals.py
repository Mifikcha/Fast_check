"""Stage 5: causal 1 s grid of order-book features and buffered targets from the compact archive.

Grid point t is a whole UTC second; the book at t is the last archive message with ts <= t.
Every normalisation uses data at or before t only. Targets start at t + latency buffer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .io_utils import atomic_write_dataframe, atomic_write_json
from .stage5_archive import ARCHIVE, LEVELS, covered_seconds, day_seconds


GRID_VERSION = "grid_v1"


# --------------------------------------------------------------------------- primitives

def level_ofi(bp: np.ndarray, bs: np.ndarray, ap: np.ndarray, asz: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cont-Kukanov-Stoikov flow per message and level: (bid component, ask component), shape (n, L).

    bid: size if price rose, size change if equal, -previous size if fell; ask mirrored.
    OFI = bid - ask. Row 0 and transitions where either message is not ``ok`` contribute 0.
    """
    pb, ps, pa, pz = bp[:-1], bs[:-1], ap[:-1], asz[:-1]
    cb, cs, ca, cz = bp[1:], bs[1:], ap[1:], asz[1:]
    with np.errstate(invalid="ignore"):
        eb = np.where(cb > pb, cs, np.where(cb == pb, cs - ps, -ps))
        ea = np.where(ca < pa, cz, np.where(ca == pa, cz - pz, -pz))
    pair_ok = (ok[1:] & ok[:-1])[:, None]
    eb = np.where(pair_ok & np.isfinite(eb), eb, 0.0)
    ea = np.where(pair_ok & np.isfinite(ea), ea, 0.0)
    zero = np.zeros((1, bp.shape[1]))
    return np.vstack([zero, eb]), np.vstack([zero, ea])


def last_index(ts: np.ndarray, at_ms: np.ndarray) -> np.ndarray:
    """Index of the last message with ts <= at (-1 if none)."""
    return np.searchsorted(ts, at_ms, side="right") - 1


def window_sum(cum: np.ndarray, ts: np.ndarray, t_ms: np.ndarray, window_ms: int) -> np.ndarray:
    """Sum of per-message values with ts in (t - window, t]; cum[i] = sum of values[0..i]."""
    hi, lo = last_index(ts, t_ms), last_index(ts, t_ms - window_ms)
    out = cum[np.clip(hi, 0, None)] - cum[np.clip(lo, 0, None)]
    return np.where(lo >= 0, out, np.nan)      # window must start after the first message


def expanding_residual(x: np.ndarray, r: np.ndarray, carry: dict[str, float] | None) -> tuple[np.ndarray, dict[str, float]]:
    """x_t - (a + b r_t) with OLS a, b from strictly earlier pairs (and earlier days via ``carry``)."""
    carry = dict(carry or {"n": 0.0, "x": 0.0, "r": 0.0, "xr": 0.0, "rr": 0.0})
    ok = np.isfinite(x) & np.isfinite(r)
    xs, rs = np.where(ok, x, 0.0), np.where(ok, r, 0.0)
    sums = {k: np.concatenate([[0.0], np.cumsum(v)[:-1]]) + carry[k]
            for k, v in (("n", ok.astype(float)), ("x", xs), ("r", rs), ("xr", xs * rs), ("rr", rs * rs))}
    n = sums["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        var_r = sums["rr"] - sums["r"] ** 2 / n
        cov = sums["xr"] - sums["x"] * sums["r"] / n
        b = np.where(var_r > 0, cov / var_r, 0.0)
        a = sums["x"] / n - b * sums["r"] / n
    resid = np.where(ok & (n >= 100), x - (a + b * r), np.nan)
    out = {"n": carry["n"] + ok.sum(), "x": carry["x"] + xs.sum(), "r": carry["r"] + rs.sum(),
           "xr": carry["xr"] + (xs * rs).sum(), "rr": carry["rr"] + (rs * rs).sum()}
    return resid, {k: float(v) for k, v in out.items()}


def rolling_past_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Mean over the last ``window`` grid points ending at t (inclusive), NaN-aware, causal."""
    return pd.Series(values).rolling(window, min_periods=max(1, window // 2)).mean().to_numpy()


def event_targets(change_ts: np.ndarray, change_mid: np.ndarray, start_ms: np.ndarray, start_mid: np.ndarray,
                  k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-return (bps) to the k-th mid change strictly after start, elapsed seconds, and end time (ms)."""
    j = np.searchsorted(change_ts, start_ms, side="right") + k - 1
    ok = j < len(change_ts)
    jj = np.clip(j, 0, max(len(change_ts) - 1, 0))
    end = np.where(ok, change_ts[jj] if len(change_ts) else 0, -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(ok, 1e4 * np.log(change_mid[jj] / start_mid) if len(change_ts) else np.nan, np.nan)
    elapsed = np.where(ok, (end - start_ms) / 1000.0, np.nan)
    return y, elapsed, end


# --------------------------------------------------------------------------- grid

def feature_names(section: dict[str, Any]) -> dict[str, list[str]]:
    f = section["features"]
    obi = [f"obi_l{L}" for L in f["obi_levels"]]
    ofi = {v: [f"ofi_l{L}_w{w}_{v}" for L in f["ofi_levels"] for w in f["ofi_windows_s"]] for v in ("raw", "dn", "orth")}
    sides = [f"{s}_l{L}_w{w}_dn" for s in ("bidf", "askf") for L in f["ofi_levels"] for w in f["ofi_windows_s"]]
    tfi = [f"tfi_w{w}_dn" for w in f["ofi_windows_s"]]
    past = [f"ret_w{w}_z" for w in f["ofi_windows_s"]]
    return {"obi": obi, "ofi_raw": ofi["raw"], "ofi_dn": ofi["dn"], "ofi_orth": ofi["orth"], "sides": sides,
            "tfi": tfi, "past": past, "ofi_scalar": ofi["raw"] + ofi["dn"] + ofi["orth"]}


def target_name(buffer_ms: int, horizon: str) -> str:
    return f"y_b{buffer_ms}_{horizon}"


def build_grid(book: pd.DataFrame, trades: pd.DataFrame | None, day: str, section: dict[str, Any],
               carry: dict[str, Any] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    f = section["features"]
    carry = dict(carry or {})
    ts = book["ts"].to_numpy(np.int64)
    valid = book["valid"].to_numpy(bool)
    bp = book[[f"bp{i}" for i in range(1, LEVELS + 1)]].to_numpy(float)
    bs = book[[f"bs{i}" for i in range(1, LEVELS + 1)]].to_numpy(float)
    ap = book[[f"ap{i}" for i in range(1, LEVELS + 1)]].to_numpy(float)
    az = book[[f"as{i}" for i in range(1, LEVELS + 1)]].to_numpy(float)
    mid = (bp[:, 0] + ap[:, 0]) / 2

    seconds = day_seconds(day)
    t_ms = seconds * 1000
    cov = covered_seconds(ts, valid, seconds, section["max_book_age_s"])
    i = last_index(ts, t_ms)
    j = np.clip(i, 0, None)
    out: dict[str, np.ndarray] = {"t": seconds, "covered": cov}
    m = np.where(cov, mid[j], np.nan)
    out["mid"] = m
    out["spread"] = np.where(cov, ap[j, 0] - bp[j, 0], np.nan)
    out["l1_size"] = np.where(cov, (bs[j, 0] + az[j, 0]) / 2, np.nan)
    for L in f["obi_levels"]:
        b, a = np.nansum(bs[j, :L], axis=1), np.nansum(az[j, :L], axis=1)
        out[f"obi_l{L}"] = np.where(cov & (a + b > 0), (b - a) / np.where(a + b > 0, a + b, 1), np.nan)

    # 1 s log returns and causal volatility (bps per sqrt(s))
    logm = np.log(m)
    r1 = 1e4 * np.diff(logm, prepend=np.nan)
    sigma = pd.Series(r1).rolling(section["features"]["vol_window_s"], min_periods=60).std().to_numpy()
    out["sigma"] = sigma

    eb, ea = level_ofi(bp, bs, ap, az, valid)
    win = section["features"]["depth_norm_window_s"]
    for L in f["ofi_levels"]:
        cb, ca = np.cumsum(eb[:, :L].sum(1)), np.cumsum(ea[:, :L].sum(1))
        depth = np.where(cov, (np.nansum(bs[j, :L], 1) + np.nansum(az[j, :L], 1)) / (2 * L), np.nan)
        dmean = rolling_past_mean(depth, win)
        for w in f["ofi_windows_s"]:
            bsum, asum = window_sum(cb, ts, t_ms, w * 1000), window_sum(ca, ts, t_ms, w * 1000)
            raw = np.where(cov, bsum - asum, np.nan)
            out[f"ofi_l{L}_w{w}_raw"] = raw
            out[f"ofi_l{L}_w{w}_dn"] = raw / dmean
            out[f"bidf_l{L}_w{w}_dn"] = np.where(cov, bsum, np.nan) / dmean
            out[f"askf_l{L}_w{w}_dn"] = np.where(cov, asum, np.nan) / dmean
    for w in f["ofi_windows_s"]:
        past = np.full(len(seconds), np.nan)
        past[w:] = 1e4 * (logm[w:] - logm[:-w])
        out[f"ret_w{w}"] = past
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"ret_w{w}_z"] = past / (sigma * np.sqrt(w))
        for L in f["ofi_levels"]:
            key = f"ofi_l{L}_w{w}"
            if f["orthogonalize_vs_past_return"]:
                out[f"{key}_orth"], carry[key] = expanding_residual(out[f"{key}_dn"], past, carry.get(key))
    # trade-only flow (CKS: weaker than OFI), signed size / mean L1 depth
    l1mean = rolling_past_mean(np.where(cov, (bs[j, 0] + az[j, 0]) / 2, np.nan), win)
    if trades is not None and len(trades):
        tt = trades["ts_us"].to_numpy(np.int64) // 1000
        cs = np.cumsum(trades["side"].to_numpy(float) * trades["size"].to_numpy(float))
    else:
        tt, cs = np.array([0], np.int64), np.array([np.nan])
    for w in f["ofi_windows_s"]:
        out[f"tfi_w{w}_dn"] = np.where(cov, window_sum(cs, tt, t_ms, w * 1000), np.nan) / l1mean

    # targets: mid at t+b and t+b+h; any uncovered second in [t, end] invalidates the point
    bad = np.concatenate([[0], np.cumsum(~cov)])
    n = len(seconds)

    def span_ok(end_ms: np.ndarray) -> np.ndarray:
        last = np.ceil((end_ms - t_ms[0]) / 1000).astype(np.int64)      # grid index covering end
        inside = (last < n) & (end_ms >= t_ms)
        lastc = np.clip(last, 0, n - 1)
        return inside & (bad[lastc + 1] - bad[np.arange(n)] == 0)

    def mid_at(at_ms: np.ndarray) -> np.ndarray:
        k = last_index(ts, at_ms)
        return np.where(k >= 0, mid[np.clip(k, 0, None)], np.nan)

    base = section["base_latency_buffer_ms"]
    for b in section["latency_buffers_ms"]:
        start = t_ms + b
        m0 = mid_at(start)
        for h in section["horizons"]["clock_s"]:
            end = start + h * 1000
            y = 1e4 * np.log(mid_at(end) / m0)
            out[target_name(b, f"{h}s")] = np.where(span_ok(end), y, np.nan)
    change = np.flatnonzero(valid & np.r_[True, mid[1:] != mid[:-1]] & np.isfinite(mid))
    change = change[1:] if len(change) else change            # the first valid message is not a change
    cts, cmid = ts[change], mid[change]
    out["mid_changes"] = np.full(n, float(len(change)))
    start = t_ms + base
    m0 = mid_at(start)
    for k in section["horizons"]["event_mid_changes"]:
        y, elapsed, end = event_targets(cts, cmid, start, m0, k)
        ok = span_ok(np.where(end >= 0, end, t_ms + 10**12))
        out[target_name(base, f"{k}ev")] = np.where(ok, y, np.nan)
        out[f"elapsed_{k}ev"] = np.where(ok, elapsed, np.nan)
    grid = pd.DataFrame(out)
    floats = [c for c in grid if grid[c].dtype == float and c not in ("mid", "spread")]
    grid[floats] = grid[floats].astype("float32")
    return grid, carry


# --------------------------------------------------------------------------- cache (sequential per symbol)

def grid_path(symbol: str, day: str) -> Path:
    return ARCHIVE / "derived" / GRID_VERSION / symbol / f"{day}.parquet"


def build_symbol_grids(section: dict[str, Any], symbol: str, days: list[str], *, prior_days: list[str] = ()) -> list[str]:
    """Build (or reuse) grids for ``days`` in order; the orth carry continues from ``prior_days``."""
    from .stage5_archive import load_book, load_trades
    carry: dict[str, Any] = {}
    for day in list(prior_days) + list(days):
        path = grid_path(symbol, day)
        side = path.with_suffix(".carry.json")
        if path.exists() and side.exists():
            carry = json.loads(side.read_text(encoding="utf-8"))
            continue
        if day in prior_days:
            raise RuntimeError(f"prior grid missing: {symbol} {day}")
        grid, carry = build_grid(load_book(symbol, day), load_trades(symbol, day), day, section, carry)
        atomic_write_dataframe(grid, path)
        atomic_write_json(carry, side)
    return list(days)


def load_grid(symbol: str, day: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(grid_path(symbol, day), columns=columns)


# --------------------------------------------------------------------------- daily rank IC

def spearman(x: np.ndarray, y: np.ndarray, min_n: int = 1000) -> tuple[float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < min_n:
        return float("nan"), n
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float("nan"), n
    return float(np.corrcoef(rx, ry)[0, 1]), n


def daily_ic(grid: pd.DataFrame, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    rows = []
    for feature, target in pairs:
        ic, n = spearman(grid[feature].to_numpy(float), grid[target].to_numpy(float))
        _, b, h = target.split("_", 2)
        rows.append({"feature": feature, "buffer_ms": int(b[1:]), "horizon": h, "ic": ic, "n": n})
    return rows


def ic_pairs(section: dict[str, Any]) -> list[tuple[str, str]]:
    names = feature_names(section)
    base = section["base_latency_buffer_ms"]
    clock = [f"{h}s" for h in section["horizons"]["clock_s"]]
    events = [f"{k}ev" for k in section["horizons"]["event_mid_changes"]]
    pairs = [(f, target_name(b, h)) for f in names["obi"] for b in section["latency_buffers_ms"] for h in clock]
    for f in names["ofi_scalar"] + names["tfi"]:
        pairs += [(f, target_name(base, h)) for h in clock]
    for f in names["obi"] + names["ofi_scalar"]:
        pairs += [(f, target_name(base, h)) for h in events]
    return pairs
