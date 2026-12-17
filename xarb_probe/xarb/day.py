"""One free day: download quotes, build the 10 ms as-of grid per coin, write H-A/H-C1 episodes and decisions, H-B tables.

Outputs in data/derived/<day>/ (all csv.gz): episodes_<coin>, decisions_<coin>, pairs_<coin> (valid steps per pair),
hb_<coin> (rule aggregates), ic_<coin> (hourly rank IC), hy_<coin> (Hayashi-Yoshida), gridcorr_<coin>, venues (QA), DONE.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from .core import asof, hy_corr, runs, seg_reduce

DAY_MS = 86_400_000


def quote_is_usd(venue: str, symbol: str) -> bool:
    s = symbol.upper().replace("-", "").replace("_", "").replace("/", "").replace(":", "")
    return venue in ("hyperliquid", "lighter") or s.endswith("USD") or s.endswith("USDC")


def load(path: Path, mult: float) -> dict:
    try:
        d = pd.read_csv(path, usecols=["timestamp", "ask_amount", "ask_price", "bid_price", "bid_amount"], dtype=np.float64)
    except pd.errors.EmptyDataError:                   # Tardis serves an empty file for a listed symbol without quotes
        d = pd.DataFrame(columns=["timestamp", "ask_amount", "ask_price", "bid_price", "bid_amount"], dtype=np.float64)
    d = d.sort_values("timestamp", kind="stable")
    bad = ~((d.bid_price > 0) & (d.ask_price > d.bid_price))
    d.loc[bad, ["ask_price", "bid_price"]] = np.nan      # crossed or empty book: invalid state, not a stale old quote
    return {"t": d.timestamp.to_numpy() / 1000.0, "bid": d.bid_price.to_numpy(), "ask": d.ask_price.to_numpy(),
            "bsz": d.bid_amount.to_numpy() * mult, "asz": d.ask_amount.to_numpy() * mult}


def venue_table(cfg: dict, sym: pd.DataFrame, coin: str, day: str) -> pd.DataFrame:
    s = sym[(sym.coin == coin) & (sym.venue.isin(list(cfg["venues"])))].copy()
    s = s[(s.since <= day) & ((s.to.isna()) | (s.to.astype(str) == "nan") | (s.to.astype(str) >= day))]
    return s


def fetch_day(cfg: dict, day: str) -> None:
    sym = pd.read_csv(C.ROOT / cfg["symbols_table"])
    jobs = [(r.venue, r.symbol) for c in coins_all(cfg) for r in venue_table(cfg, sym, c, day).itertuples()]
    jobs.append((cfg["usd_rate"]["venue"], cfg["usd_rate"]["symbol"]))
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda j: C.fetch(day, j[0], "quotes", j[1]), jobs))


def coins_all(cfg: dict) -> list[str]:
    return cfg["coins"]["t1"] + cfg["coins"]["t2"] + cfg["coins"]["t3"]


def process_day(cfg: dict, day: str, coins: list[str] | None = None, workers: int = 4) -> None:
    """Coins in parallel processes; a coin whose episodes file exists is done (resumable). DONE marks the day."""
    out = C.DERIVED / day
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in coins or coins_all(cfg) if not (out / f"episodes_{c}.csv.gz").exists()]
    with ProcessPoolExecutor(workers) as ex:
        qa = [r for rows in ex.map(one_coin, [cfg] * len(todo), [day] * len(todo), todo, [out] * len(todo)) for r in rows]
    pd.DataFrame(qa).to_csv(out / "venues_qa.csv", mode="a", header=not (out / "venues_qa.csv").exists(), index=False)
    if coins is None:
        (out / "DONE").write_text(C.now_utc(), encoding="utf-8")


def one_coin(cfg: dict, day: str, coin: str, out: Path) -> list[dict]:
    sym = pd.read_csv(C.ROOT / cfg["symbols_table"])
    mult = json.loads((C.RAW / "multipliers.json").read_text(encoding="utf-8"))
    d0 = pd.Timestamp(day, tz="UTC").value / 1e6
    rp = C.raw_path(day, cfg["usd_rate"]["venue"], "quotes", cfg["usd_rate"]["symbol"])
    rate = load(rp, 1.0) if rp.exists() else None
    qa = []
    data = {}
    for r in venue_table(cfg, sym, coin, day).itertuples():
        p = C.raw_path(day, r.venue, "quotes", r.symbol)
        if not p.exists():
            qa.append({"coin": coin, "venue": r.venue, "status": "no file"})
            continue
        q = load(p, mult.get(r.venue, {}).get(r.symbol, 1.0))
        if len(q["t"]) < 10:
            qa.append({"coin": coin, "venue": r.venue, "status": "empty"})
            continue
        if quote_is_usd(r.venue, r.symbol):
            if rate is None or len(rate["t"]) < 10:
                qa.append({"coin": coin, "venue": r.venue, "status": "usd venue, no USDT/USD rate"})
                continue
            i, ok = asof(rate["t"], q["t"], cfg["grid"]["rate_stale_ms"])
            rr = np.where(ok, (rate["bid"][i] + rate["ask"][i]) / 2, np.nan)   # USD per USDT
            q["raw_mid"] = (q["bid"] + q["ask"]) / 2
            for k in ("bid", "ask"):
                q[k] = q[k] / rr
        data[r.venue] = q
    data = sanity(cfg, data, coin, qa)
    if len(data) < 2:
        pd.DataFrame().to_csv(out / f"episodes_{coin}.csv.gz", index=False)
    else:
        process_coin(cfg, day, coin, data, d0, out)
    return qa


def sanity(cfg: dict, data: dict, coin: str, qa: list) -> dict:
    """Drop a venue whose median mid is off the cross-venue median by more than sanity_frac (other token, x1000 units)."""
    med = {v: np.nanmedian((q["bid"] + q["ask"]) / 2) for v, q in data.items()}
    ref = np.nanmedian(list(med.values())) if med else np.nan
    keep = {}
    for v, q in data.items():
        if abs(med[v] / ref - 1) > cfg["grid"]["sanity_frac"]:
            qa.append({"coin": coin, "venue": v, "status": f"dropped: median {med[v]:.6g} vs {ref:.6g}"})
        else:
            keep[v] = q
            qa.append({"coin": coin, "venue": v, "status": "ok", "n": len(q["t"])})
    return keep


def lat_steps(cfg: dict, venue: str) -> int:
    return int(np.ceil(cfg["venues"][venue]["latency_ms"] / cfg["grid"]["dt_ms"]))


def fees_bp(cfg: dict, venue: str, coin: str) -> float:
    v = cfg["venues"][venue]
    return float(v.get("fee_bp_coin", {}).get(coin, v["fee_bp"]))


def process_coin(cfg: dict, day: str, coin: str, data: dict, d0: float, out: Path) -> None:
    g = cfg["grid"]
    dt, CH, TL = g["dt_ms"], g["chunk_steps"], g["tail_steps"]
    N = DAY_MS // dt
    vs = list(data)
    V = len(vs)
    f = np.array([fees_bp(cfg, v, coin) for v in vs])
    Ls = [int(x // dt) for x in cfg["ha"]["L_ms"]]
    Lmeas = np.array([lat_steps(cfg, v) for v in vs])
    thetas = cfg["ha"]["thetas"]
    hb_on = coin in cfg["hb"]["coins"]
    lead = [vs.index(x) for x in cfg["hb"]["leaders"] if x in vs]
    eps, dec, hb, ic = [], [], [], []
    hbacc = {}
    VV = np.zeros((V, V))
    glags = [int(x // dt) for x in cfg["hb"]["grid_lags_ms"]]
    S = np.zeros((len(glags), V, V))
    Q = np.zeros(V)
    for k0 in range(0, N, CH):
        Tc = min(CH, N - k0)
        T = min(Tc + TL, N - k0)
        grid = d0 + (k0 + np.arange(T)) * dt
        BID, ASK, BSZ, ASZ = (np.full((T, V), np.nan) for _ in range(4))
        for j, v in enumerate(vs):
            q = data[v]
            i, ok = asof(q["t"], grid, g["stale_ms"])
            for A, key in ((BID, "bid"), (ASK, "ask"), (BSZ, "bsz"), (ASZ, "asz")):
                A[:, j] = np.where(ok, q[key][i], np.nan)
        BSZ *= BID
        ASZ *= ASK                                     # sizes in USD(T)
        MID = (BID + ASK) / 2
        ok = np.isfinite(MID)
        okf = ok[:Tc].astype(np.float32)
        VV += okf.T @ okf
        # --- H-A / H-C1: sparse candidate rows (exact superset of gap_net > 0), then exact gap per pair
        mmin = np.nanmin(np.where(ok, MID, np.inf), axis=1)
        X = np.where(ok, BID - f / 1e4 * mmin[:, None], -np.inf)
        bestX = X.max(axis=1)
        for a in range(V):
            rows = np.nonzero(bestX[:Tc] > ASK[:Tc, a] + f[a] / 1e4 * mmin[:Tc])[0]
            if len(rows) == 0:
                continue
            G = (BID[rows] - ASK[rows, a, None]) / ((MID[rows] + MID[rows, a, None]) / 2) * 1e4 - f - f[a]
            G[:, a] = np.nan
            Gz = np.where(np.isfinite(G), G, -np.inf)
            qab = np.minimum(ASZ[rows, a, None], BSZ[rows])
            qab = np.where(np.isfinite(qab), qab, 0.0)
            for th in thetas:
                cs, js, je = runs(rows, Gz > th)
                if len(cs) == 0:
                    continue
                ka = k0 + rows[js]
                if th == 0:
                    eps.append(pd.DataFrame({
                        "a": a, "b": cs, "k0": ka, "k1": k0 + rows[je - 1] + 1, "g0": Gz[js, cs],
                        "gmax": seg_reduce(Gz, cs, js, je), "q0": qab[js, cs], "qmax": seg_reduce(qab, cs, js, je)}))
                loc = rows[js]
                d = {"theta": th, "a": a, "b": cs, "k0": ka, "k1": k0 + rows[je - 1] + 1, "g0": Gz[js, cs], "q0": qab[js, cs],
                     "mid0": (MID[loc, a] + MID[loc, cs]) / 2, "ask0": ASK[loc, a], "bid0": BID[loc, cs]}
                for name, la, lb in [(f"L{x}", np.full(len(cs), s), np.full(len(cs), s)) for x, s in zip(cfg["ha"]["L_ms"], Ls)] + \
                        [("Lm", np.full(len(cs), Lmeas[a]), Lmeas[cs])]:
                    ia, ib = np.minimum(loc + la, T - 1), np.minimum(loc + lb, T - 1)
                    ia2, ib2 = np.minimum(loc + 2 * la, T - 1), np.minimum(loc + 2 * lb, T - 1)
                    d[f"askA_{name}"], d[f"aszA_{name}"] = ASK[ia, a], ASZ[ia, a]
                    d[f"bidB_{name}"], d[f"bszB_{name}"] = BID[ib, cs], BSZ[ib, cs]
                    d[f"bidA2_{name}"], d[f"askB2_{name}"] = BID[ia2, a], ASK[ib2, cs]
                dec.append(pd.DataFrame(d))
        if not hb_on:
            continue
        # --- H-B: grid cross-correlation of 10 ms log-returns, rule on leader moves, hourly rank IC
        LM = np.log(MID)
        R = np.nan_to_num(np.diff(LM[: Tc + 1], axis=0))
        Q += (R ** 2).sum(0)
        for n_, l in enumerate(glags):
            S[n_] += R[: len(R) - l].T @ R[l:] if l else R.T @ R
        mv = cfg["hb"]["move_ms"] // dt
        M = np.full_like(LM, np.nan)
        M[mv:] = (LM[mv:] - LM[:-mv]) * 1e4
        hs = [int(h * 1000 // dt) for h in cfg["hb"]["h_s"]]
        samp = np.arange(mv, Tc, mv)
        caps = cfg["model"]["capital"]
        for l in lead:
            ml = M[:Tc, l]
            s = np.sign(ml)
            for kk in cfg["hb"]["k_bp"]:
                sig = (np.abs(ml) > kk)[:, None] & (s[:, None] * M[:Tc] < cfg["hb"]["lagger_frac"] * kk) & ok[:Tc]
                sig[:, l] = False
                e, j = np.nonzero(sig & ~np.vstack([np.zeros((1, V), bool), sig[:-1]]))     # rising edges, all laggers
                if len(e) == 0:
                    continue
                se, mid0, long = s[e], MID[e, j], s[e] > 0
                for h, hstep in zip(cfg["hb"]["h_s"], hs):
                    for name, lst in [(f"L{x}", s_) for x, s_ in zip(cfg["ha"]["L_ms"], Ls)] + [("Lm", Lmeas[j])]:
                        ie = np.minimum(e + lst, T - 1)
                        ix = np.minimum(ie + hstep, T - 1)
                        ent = np.where(long, ASK[ie, j], BID[ie, j])
                        ext = np.where(long, BID[ix, j], ASK[ix, j])
                        net = se * (ext - ent) / mid0 * 1e4 - 2 * f[j]
                        sz = np.where(long, ASZ[ie, j], BSZ[ie, j])
                        m = np.isfinite(net) & np.isfinite(sz)
                        jj, nn, zz = j[m], net[m], sz[m]
                        w = [np.ones_like(nn), nn, nn ** 2] + [np.minimum(zz, c) * nn / 1e4 for c in caps]
                        key = (l, kk, h, name)
                        hbacc[key] = hbacc.get(key, 0) + np.stack([np.bincount(jj, x, V) for x in w], 1)
            for j in range(V):
                if j == l:
                    continue
                for h, hstep in zip(cfg["hb"]["h_s"], hs):
                    x = M[samp, l]
                    fi = np.minimum(samp + hstep, T - 1)
                    y = (LM[fi, j] - LM[samp, j]) * 1e4
                    m = np.isfinite(x) & np.isfinite(y) & (x != 0)
                    if m.sum() > 30:
                        rx = pd.Series(x[m]).rank().to_numpy()
                        ry = pd.Series(y[m]).rank().to_numpy()
                        ic.append({"leader": vs[l], "lagger": vs[j], "h": h, "hour": k0 // CH, "n": int(m.sum()),
                                   "ic": float(np.corrcoef(rx, ry)[0, 1])})
    def save(rows, name, **kw):
        df = pd.concat(rows, ignore_index=True) if rows and isinstance(rows[0], pd.DataFrame) else pd.DataFrame(rows)
        for c in ("a", "b"):
            if c in df:
                df[c] = df[c].map(dict(enumerate(vs)))
        df.to_csv(out / f"{name}_{coin}.csv.gz", index=False, **kw)
        return df
    if eps:
        e = pd.concat(eps, ignore_index=True).sort_values(["a", "b", "k0"])
        eps = [stitch(e, ["a", "b"])]
    if dec:
        d = pd.concat(dec, ignore_index=True).sort_values(["theta", "a", "b", "k0"])
        dec = [d[~continued(d, ["theta", "a", "b"])]]
    save(dec, "decisions")
    pr = pd.DataFrame([{"a": vs[i], "b": vs[j], "n_valid": VV[i, j]} for i in range(V) for j in range(V) if i != j])
    pr.to_csv(out / f"pairs_{coin}.csv.gz", index=False)
    if hb_on:
        hb = [{"leader": vs[l], "lagger": vs[j], "k": kk, "h": h, "L": name, "n": int(a[j, 0]), "s1": a[j, 1], "s2": a[j, 2],
               **{f"usd_{c}": a[j, 3 + i] for i, c in enumerate(cfg["model"]["capital"])}}
              for (l, kk, h, name), a in hbacc.items() for j in range(V) if j != l]
        save(hb, "hb")
        save(ic, "ic")
        gc = [{"x": vs[i], "y": vs[j], "lag_ms": lm, "corr": S[n_, i, j] / np.sqrt(Q[i] * Q[j]) if Q[i] * Q[j] > 0 else np.nan}
              for n_, lm in enumerate(cfg["hb"]["grid_lags_ms"]) for i in range(V) for j in range(V) if i != j]
        pd.DataFrame(gc).to_csv(out / f"gridcorr_{coin}.csv.gz", index=False)
        hy = []
        ev = {}
        for v in vs:
            q = data[v]
            mid = q.get("raw_mid", (q["bid"] + q["ask"]) / 2)
            m = np.isfinite(mid)
            t, lm_ = q["t"][m], np.log(mid[m])
            keep = np.r_[True, np.diff(lm_) != 0]
            ev[v] = (t[keep], lm_[keep])
        for i, x in enumerate(vs):
            for y in vs[i + 1:]:
                for lag in cfg["hb"]["hy_lags_ms"]:
                    for sgn in ((1, -1) if lag else (1,)):
                        hy.append({"x": x, "y": y, "lag_ms": sgn * lag, "corr": hy_corr(*ev[x], *ev[y], sgn * lag)})
        pd.DataFrame(hy).to_csv(out / f"hy_{coin}.csv.gz", index=False)
    save(eps, "episodes")                              # written last: its presence marks the coin as done


def continued(e: pd.DataFrame, key: list[str]) -> pd.Series:
    """Rows that continue the previous row's run across a chunk boundary (same key, k0 == previous k1); e sorted by key, k0."""
    return (e[key] == e[key].shift()).all(axis=1) & (e.k0 == e.k1.shift())


def stitch(e: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """Merge episodes split at chunk boundaries into one row."""
    gid = (~continued(e, key)).cumsum()
    agg = e.groupby(gid).agg(**{c: (c, "first") for c in key}, k0=("k0", "first"), k1=("k1", "last"), g0=("g0", "first"),
                             gmax=("gmax", "max"), q0=("q0", "first"), qmax=("qmax", "max"))
    return agg.reset_index(drop=True)
