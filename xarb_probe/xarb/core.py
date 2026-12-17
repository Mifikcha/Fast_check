"""Pure functions of Stage X1 (no I/O): as-of grid, runs of a condition, Hayashi-Yoshida, inventory simulation."""

from __future__ import annotations

import numpy as np


def asof(ts: np.ndarray, grid: np.ndarray, stale: float) -> tuple[np.ndarray, np.ndarray]:
    """Index of the last event at or before each grid time (ts sorted) and whether it is fresh (age <= stale).

    Causal by construction: a grid point never looks at an event with a later time."""
    i = np.searchsorted(ts, grid, side="right") - 1
    ok = i >= 0
    i = np.maximum(i, 0)
    ok &= (grid - ts[i]) <= stale
    return i, ok


def runs(rows: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of True in mask (R, B) whose rows are grid steps `rows` (sorted, possibly with holes).

    A run continues only across consecutive grid steps. Returns (column, first row j, last row j + 1), sorted by
    column then time."""
    step = np.r_[False, np.diff(rows) == 1][:, None]
    prev = np.vstack([np.zeros((1, mask.shape[1]), bool), mask[:-1]]) & step
    nxt = np.vstack([mask[1:], np.zeros((1, mask.shape[1]), bool)]) & np.r_[step[1:, 0], False][:, None]
    cs, js = np.nonzero((mask & ~prev).T)
    _, je = np.nonzero((mask & ~nxt).T)
    return cs, js, je + 1


def seg_reduce(values: np.ndarray, cs: np.ndarray, js: np.ndarray, je: np.ndarray, op=np.maximum) -> np.ndarray:
    """op over values[js:je, col] for each run (values shaped (R, B) like the mask)."""
    if len(cs) == 0:
        return np.zeros(0, values.dtype)
    R = values.shape[0]
    flat = np.r_[np.ascontiguousarray(values.T).ravel(), values.flat[0]]
    idx = np.empty(2 * len(cs), np.int64)
    idx[0::2], idx[1::2] = cs * R + js, cs * R + je
    return op.reduceat(flat, idx)[0::2]


def hy_corr(tx: np.ndarray, x: np.ndarray, ty: np.ndarray, y: np.ndarray, lag: float) -> float:
    """Hayashi-Yoshida correlation of increments of x (event times tx) and y shifted back by `lag`.

    Positive lag: corr(dx over (a, b], dy over (a + lag, b + lag]) -> x leads y when it is large."""
    if len(tx) < 3 or len(ty) < 3:
        return np.nan
    rx, ry = np.diff(x), np.diff(y)
    s = ty - lag
    C = np.concatenate([[0.0], np.cumsum(ry)])
    a, b = tx[:-1], tx[1:]
    lo = np.searchsorted(s, a, side="right")        # first y point strictly after a -> first interval ending after a
    hi = np.searchsorted(s, b, side="left")         # y points strictly before b -> last interval starting before b
    lo = np.clip(lo, 1, len(ry))
    hi = np.clip(hi, 0, len(ry))
    seg = np.where(hi >= lo, C[hi] - C[lo - 1], 0.0)
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * seg).sum() / den) if den > 0 else np.nan


def simulate(trades: dict, cap: float, kinds: tuple[str, str], lev: float, transfer: dict | None,
             funding_bp_8h: float = 0.0, day_ms: float = 86_400_000.0) -> dict:
    """Two-venue inventory model for one cell (venues 0 and 1), trades sorted by time.

    trades: arrays t (ms), side (0: buy on venue 0 / sell on 1; 1: the reverse), qmax (USD the book allows),
    bp (net profit in bp of the matched notional), and optionally fill (0..1 matched share) and leg_bp (bp cost of the
    unmatched share). Funding: perp positions pay funding_bp_8h on |position| for the time held (to day end). Spot venue: USDT and coin inventories, capital/4 each. Perp venue: margin capital/2, position within
    +-margin*lev. transfer (spot-spot only): {'usdt_cost', 'usdt_ms', 'coin_cost_frac', 'coin_min', 'coin_ms', 'trigger'}.
    Returns profit (USD), n trades, one-leg count and cost, transfers, min inventory seen (never < 0 by construction)."""
    half = cap / 2
    usdt = [half / 2, half / 2]                    # plain floats: this loop runs millions of times
    coin = usdt.copy()                             # coin inventory in USD at trade prices (total coin is unchanged by trades)
    pos = [0.0, 0.0]
    lim = half * lev
    spot = [k == "spot" for k in kinds]
    frozen = [0.0, 0.0, 0.0, 0.0]                  # time until which usdt0, usdt1, coin0, coin1 are in transit
    pnl = legc = 0.0
    n = legn = ntr = 0
    lo = float("inf")
    last = 0.0
    fund = funding_bp_8h / 1e4 / 28_800_000.0
    t, side, qmax, bp = (np.asarray(trades[k], float).tolist() for k in ("t", "side", "qmax", "bp"))
    fill = np.asarray(trades.get("fill", np.ones(len(t))), float).tolist()
    leg = np.asarray(trades.get("leg_bp", np.zeros(len(t))), float).tolist()
    tf = transfer if transfer and kinds == ("spot", "spot") else None
    for i in range(len(t)):
        ti = t[i]
        pnl -= (abs(pos[0]) + abs(pos[1])) * (ti - last) * fund
        last = ti
        b, s = (0, 1) if side[i] == 0 else (1, 0)          # buy on b, sell on s
        rb = (usdt[b] if ti >= frozen[b] else 0.0) if spot[b] else lim - pos[b]
        rs = (coin[s] if ti >= frozen[2 + s] else 0.0) if spot[s] else lim + pos[s]
        q = min(qmax[i], rb, rs)
        if q <= 0:
            continue
        m = q * fill[i]
        pnl += m * bp[i] / 1e4
        if fill[i] < 1:
            legn += 1
            legc += (q - m) * leg[i] / 1e4
            pnl += (q - m) * leg[i] / 1e4
        n += 1
        if spot[b]:
            usdt[b] -= m
            coin[b] += m
        else:
            pos[b] += m
        if spot[s]:
            coin[s] -= m
            usdt[s] += m
        else:
            pos[s] -= m
        lo = min(lo, usdt[0], usdt[1], coin[0], coin[1])
        if tf:
            init = half / 2
            for v in (0, 1):
                o = 1 - v
                if coin[v] < tf["trigger"] * init and coin[o] > init:
                    amt = coin[o] - init
                    coin[o] -= amt
                    coin[v] += amt
                    pnl -= max(amt * tf["coin_cost_frac"], tf["coin_min"])
                    frozen[2 + v] = ti + tf["coin_ms"]
                    ntr += 1
                if usdt[v] < tf["trigger"] * init and usdt[o] > init:
                    amt = usdt[o] - init
                    usdt[o] -= amt
                    usdt[v] += amt
                    pnl -= tf["usdt_cost"]
                    frozen[v] = ti + tf["usdt_ms"]
                    ntr += 1
    pnl -= (abs(pos[0]) + abs(pos[1])) * (day_ms - last) * fund
    return {"pnl": pnl, "n": n, "legn": legn, "legc": legc, "transfers": ntr, "min_inv": lo if n else 0.0}
