"""Weekly portfolio simulation: T, diagnostics D1-D4, benchmarks B1-B2, on Binance or Bybit panels.

Week k: signal at Monday t_k 00:00 UTC, trade at e_k = t_k + delay (open of that hour), hold to e_{k+1}.
Returns are on the whole capital: r = sum_i (g_i + f_i - c_i).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import signals
from .costs import CostModel

H, D = pd.Timedelta(hours=1), pd.Timedelta(days=1)


@dataclass(frozen=True)
class Spec:
    name: str
    windows: tuple[int, ...] = (7, 28, 84)
    symbols: tuple[str, ...] | None = None
    long_only: bool = False
    no_trade_frac: float | None = None
    benchmark: str | None = None


def specs(cfg: dict[str, Any]) -> dict[str, Spec]:
    out = {"T": Spec("T", tuple(cfg["strategy"]["windows_days"]))}
    for name, v in cfg["strategy"]["variants"].items():
        out[name] = Spec(name, tuple(v.get("windows_days", cfg["strategy"]["windows_days"])),
                         tuple(v["symbols"]) if "symbols" in v else None, v.get("long_only", False),
                         v.get("no_trade_frac"), v.get("benchmark"))
    return out


class Market:
    """Fast price / funding lookup on the clean panels of one exchange."""

    def __init__(self, data: dict[str, pd.DataFrame], mark: pd.DataFrame | None = None) -> None:
        self.idx = data["open_h"].index
        self.idx_naive = self.idx.tz_convert(None).values
        self.cols = {s: j for j, s in enumerate(data["open_h"].columns)}
        self.open = data["open_h"].to_numpy()
        self.close = data["close_h"].reindex(columns=data["open_h"].columns).to_numpy()
        self.mark = None if mark is None else mark.reindex(index=self.idx, columns=data["open_h"].columns).to_numpy()
        f = data["funding"]
        self.fund = {s: (g["ts_h"].to_numpy("datetime64[ns]"), g["rate"].to_numpy(float)) for s, g in f.groupby("symbol")}
        qv = data["qv_d"]
        self.turn30 = qv.fillna(0.0).rolling(30, min_periods=1).mean()

    def row(self, ts: pd.Timestamp) -> int | None:
        i = self.idx.searchsorted(ts)
        return int(i) if i < len(self.idx) and self.idx[i] == ts else None

    def px(self, sym: str, ts: pd.Timestamp, use_mark: bool = False) -> float:
        """Traded price at ts: open of the hour, else close of the previous hour; NaN if neither traded."""
        j, i = self.cols.get(sym), self.row(ts)
        if j is None or i is None:
            return np.nan
        if use_mark and self.mark is not None and np.isfinite(self.mark[i, j]):
            return float(self.mark[i, j])
        v = self.open[i, j]
        return float(v) if np.isfinite(v) or i == 0 else float(self.close[i - 1, j])

    def px_many(self, sym: str, ts: np.ndarray, use_mark: bool = False) -> np.ndarray:
        """Open of each settlement hour (mark if asked), NaN where the hour is missing or did not trade."""
        j = self.cols.get(sym)
        i = self.idx_naive.searchsorted(ts)
        ok = (i < len(self.idx)) & (j is not None)
        i = np.minimum(i, len(self.idx) - 1)
        src = self.mark if use_mark and self.mark is not None else self.open
        out = np.where(ok & (self.idx_naive[i] == ts), src[i, j] if j is not None else np.nan, np.nan)
        return out.astype(float)

    def last_trade(self, sym: str, a: pd.Timestamp, b: pd.Timestamp) -> tuple[float, pd.Timestamp | None]:
        """Last traded close in hours [a, b) and the time it is known (end of that hour)."""
        j = self.cols.get(sym)
        i0, i1 = self.idx.searchsorted(a), self.idx.searchsorted(b)
        if j is None or i1 <= i0:
            return np.nan, None
        col = self.close[i0:i1, j]
        ok = np.nonzero(np.isfinite(col))[0]
        return (float(col[ok[-1]]), self.idx[i0 + ok[-1]] + H) if len(ok) else (np.nan, None)

    def funding(self, sym: str, a: pd.Timestamp, b: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
        """Settlements with hour in (a, b]."""
        if sym not in self.fund:
            return np.array([], dtype="datetime64[ns]"), np.array([])
        ts, r = self.fund[sym]
        lo = ts.searchsorted(np.datetime64(a.tz_convert(None)), side="right")
        hi = ts.searchsorted(np.datetime64(b.tz_convert(None)), side="right")
        return ts[lo:hi], r[lo:hi]


def precompute(cfg: dict[str, Any], data: dict[str, pd.DataFrame], uni: dict[pd.Timestamp, list[str]]) -> dict[pd.Timestamp, dict]:
    """Per Monday: members, per-window signs and the EWMA covariance (shared by all variants and ladder steps)."""
    st = cfg["strategy"]
    close = data["close_d"]
    logret = np.log(close).diff()
    wins = sorted({w for s in specs(cfg).values() for w in s.windows})
    out = {}
    for t, members in uni.items():
        m = [s for s in members if s in close.columns]
        out[t] = {"members": m,
                  "sign": {L: signals.tsmom_signal(close, t, m, [L]) for L in wins},
                  "cov": signals.ewma_cov(logret, t, m, st["vol_com_days"], st["vol_lookback_days"]),
                  "btc_26w": float(np.log(close["BTCUSDT"].get(t - D, np.nan) / close["BTCUSDT"].get(t - D - 26 * 7 * D, np.nan)))
                  if "BTCUSDT" in close else np.nan}
    return out


def targets(pre_t: dict, spec: Spec, cfg: dict[str, Any], target_vol: float, exclude: tuple[str, ...] = ()) -> tuple[pd.Series, dict]:
    if spec.benchmark == "btc":
        return pd.Series({"BTCUSDT": 1.0}), {}
    m = [s for s in pre_t["members"] if (spec.symbols is None or s in spec.symbols) and s not in exclude]
    cov = pre_t["cov"].loc[m, m]
    if spec.benchmark == "equal_long":
        s = pd.Series(1.0, index=m)
        return signals.target_weights(s, cov, cfg["strategy"], target_vol, equal=True)
    s = pd.concat([pre_t["sign"][L].reindex(m) for L in spec.windows], axis=1).mean(axis=1, skipna=False)
    if spec.long_only:
        s = s.clip(lower=0)
    return signals.target_weights(s, cov, cfg["strategy"], target_vol)


def run(cfg: dict[str, Any], mk: Market, pre: dict, spec: Spec, costs: CostModel, *, target_vol: float | None = None,
        capital: float | None = None, cost_mult: float = 1.0, delay_h: int | None = None, maker: bool = False,
        use_mark: bool = False, lots: dict[str, tuple[float, float]] | None = None, margin: dict[str, tuple[float, float]] | None = None,
        exclude: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(weekly totals, per-asset rows). `lots`: sym -> (qty_step, min_notional) for the capital ladder;
    `margin`: sym -> (initial margin rate cross, portfolio-margin shock)."""
    st = cfg["strategy"]
    target_vol = st["target_vol"] if target_vol is None else target_vol
    capital = cfg["capital"]["reference"] if capital is None else capital
    delay = H * (st["exec_delay_h"] if delay_h is None else delay_h)
    frac = st["no_trade_frac"] if spec.no_trade_frac is None else spec.no_trade_frac
    weeks = sorted(pre)
    w_cur: dict[str, float] = {}
    tot, rows = [], []
    for k, t in enumerate(weeks):
        e = t + delay
        e_next = (weeks[k + 1] if k + 1 < len(weeks) else t + 7 * D) + delay
        tgt, info = targets(pre[t], spec, cfg, target_vol, exclude)
        day = t - D
        week = {"t": t, "price": 0.0, "funding": 0.0, "fee": 0.0, "spread": 0.0, "impact": 0.0, "turnover": 0.0, "gross": 0.0,
                "n_pos": 0, "lot_dropped": 0, "lot_targets": 0, "delisted": 0, "impact_notional": 0.0, "impact_bp_x_notional": 0.0,
                "extrap": 0, "im_cross": 0.0, "im_pm": 0.0, "pred_vol_u": info.get("pred_vol_u", np.nan), "k": info.get("k", np.nan),
                "btc_26w": pre[t]["btc_26w"], "n_members": len(pre[t]["members"])}
        new: dict[str, float] = {}
        for s in sorted(set(w_cur) | set(tgt.index)):
            wc, wt = w_cur.get(s, 0.0), float(tgt.get(s, 0.0))
            p0 = mk.px(s, e)
            if not np.isfinite(p0):                              # cannot trade now; a held position was closed at delisting
                continue
            turn = float(mk.turn30[s].get(day, 0.0)) if s in mk.turn30 else 0.0
            if lots is not None and wt != 0:
                step, mn = lots.get(s, (0.0, cfg["capital"]["default_min_notional"]))
                q = wt * capital / p0
                q = np.round(q / step) * step if step > 0 else q
                week["lot_targets"] += 1
                if abs(q * p0) < mn:
                    q = 0.0
                    week["lot_dropped"] += 1
                wt = q * p0 / capital
            w = wc if signals.no_trade(wt, wc, frac, st["no_trade_floor"]) else wt
            dw = w - wc
            c = costs.trade(s, dw, capital, turn, cost_mult, maker)
            rec = {"t": t, "symbol": s, "w_target": wt, "w_prev": wc, "w": w, "dw": dw, **{x: c[x] for x in ("fee", "spread", "impact")},
                   "g": 0.0, "f": 0.0, "n_fund": 0, "delisted": 0, "fallback_cost": c["fallback"]}
            week["impact_notional"] += abs(dw) * capital
            week["impact_bp_x_notional"] += abs(dw) * capital * c["impact_bp"]
            week["extrap"] += c["extrap"]
            if w != 0:
                p0g = mk.px(s, e, use_mark) if use_mark else p0
                p1, end = mk.px(s, e_next, use_mark), e_next
                if not np.isfinite(mk.px(s, e_next)):              # delisted / stopped trading inside the week
                    p1, end = mk.last_trade(s, e, e_next)
                    rec["delisted"] = 1
                    if end is None:
                        p1, end = p0, e
                ft, fr = mk.funding(s, e, end)
                ptau = mk.px_many(s, ft, use_mark)
                ptau = np.where(np.isfinite(ptau), ptau, p0g)
                rec.update(p0=p0g, p1=p1, g=w * (p1 / p0g - 1), f=-float(np.sum(w * fr * ptau / p0g)), n_fund=len(fr),
                           hold_h=(end - e) / H)
                if rec["delisted"]:
                    cc = costs.trade(s, w * p1 / p0g, capital, turn, cost_mult * cfg["costs"]["delist_cost_mult"], maker)
                    for x in ("fee", "spread", "impact"):
                        rec[x] += cc[x]
                    week["delisted"] += 1
                else:
                    new[s] = w * p1 / p0g
                if margin is not None:
                    imr, shock = margin.get(s, margin["__default__"])
                    week["im_cross"] += abs(w) * imr
                    week["im_pm"] += abs(w) * shock
                week["gross"] += abs(w)
                week["n_pos"] += 1
            for a, b in (("price", "g"), ("funding", "f"), ("fee", "fee"), ("spread", "spread"), ("impact", "impact")):
                week[a] += rec[b]
            week["turnover"] += abs(dw)
            rows.append(rec)
        week["cost"] = week["fee"] + week["spread"] + week["impact"]
        week["r"] = week["price"] + week["funding"] - week["cost"]
        w_cur = {s: v / (1 + week["r"]) for s, v in new.items()}       # drift: w (1+R_i) / (1+r)
        tot.append(week)
    return pd.DataFrame(tot), pd.DataFrame(rows)
