"""Bybit option execution measurements from the official archive (order book samples, mark klines with delta, trades),
plus the two descriptive side checks (dated-futures basis, put-call parity vs the perp)."""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from typing import Any

import numpy as np
import pandas as pd

from . import smile as sm
from .bybit_archive import ARCH
from .clean import MONTHS
from .common import CLEAN

DTE_BINS = [0, 1, 5, 8, 30, 400]


def parse_symbol(s: pd.Series) -> pd.DataFrame:
    """BTC-13MAR26-48000-C-USDT -> expiry (08:00 UTC), strike, cp."""
    p = s.str.split("-", expand=True)
    exp = p[1]
    out = pd.DataFrame({"expiry": pd.to_datetime(exp.str[:-5] + "-" + exp.str[-5:-2].map(MONTHS).astype(str) + "-20" + exp.str[-2:],
                                                 format="%d-%m-%Y", utc=True) + pd.Timedelta(hours=8),
                        "strike": p[2].astype(float), "cp": p[3]}, index=s.index)
    return out


def _csv(kind: str, coin: str, day: str) -> pd.DataFrame | None:
    paths = list((ARCH / kind / coin).glob(f"{day}_*.zip"))
    if not paths:
        return None
    with zipfile.ZipFile(paths[0]) as z, z.open(z.namelist()[0]) as fh:
        return pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8"))


def mark_delta(coin: str, day: str) -> pd.DataFrame | None:
    mk = _csv("mark_kline", coin, day)
    if mk is None:
        return None
    mk["ts"] = pd.to_datetime(mk["open_time"], unit="ms", utc=True)
    return mk.rename(columns={"instrument_name": "symbol", "open": "mark"})[["ts", "symbol", "mark", "delta"]]


def book_days(coin: str) -> list[str]:
    return sorted(p.name.split("_")[0] for p in (CLEAN / "bybit_book").glob(f"*_{coin}_USDT.ob25.top.parquet"))


def samples(coin: str, day: str) -> pd.DataFrame | None:
    """Top-of-book samples joined with mark/delta of the same minute and contract fields."""
    top = pd.read_parquet(CLEAN / "bybit_book" / f"{day}_{coin}_USDT.ob25.top.parquet")
    md = mark_delta(coin, day)
    if md is None or top.empty:
        return None
    df = top.merge(md, on=["ts", "symbol"], how="inner")
    df = pd.concat([df, parse_symbol(df["symbol"])], axis=1)
    df = df[df["expiry"] > df["ts"]]
    df["dte"] = (df["expiry"] - df["ts"]).dt.total_seconds() / 86400
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["hs_frac"] = (df["ask"] - df["bid"]) / 2 / df["mid"]
    df["abs_delta"] = df["delta"].abs()
    df["two_sided"] = df["bid"].notna() & df["ask"].notna() & (df["bid"] > 0)
    return df


def delta_bucket(x: pd.Series, cfg: dict[str, Any]) -> pd.Series:
    edges = [0.0] + [b["max_abs_delta"] for b in cfg["costs"]["half_spread_prior"]]
    return pd.cut(x, edges, right=False, labels=[b["max_abs_delta"] for b in cfg["costs"]["half_spread_prior"]])


def measure(cfg: dict[str, Any]) -> dict[str, Any]:
    spreads, avail, depth_rows, ivcmp, parity = [], [], [], [], []
    for coin in cfg["assets"]:
        for day in book_days(coin):
            df = samples(coin, day)
            if df is None:
                continue
            df["coin"], df["day"] = coin, day
            df["dte_bin"] = pd.cut(df["dte"], DTE_BINS, right=False)
            df["delta_bucket"] = delta_bucket(df["abs_delta"], cfg)
            two = df[df["two_sided"]]
            spreads.append(two[["coin", "day", "ts", "cp", "dte", "dte_bin", "abs_delta", "delta_bucket", "hs_frac"]])
            w = df[(df["cp"] == "P") & df["dte"].between(5, 8) & df["abs_delta"].between(0.08, 0.30)]
            at8 = df[(df["ts"].dt.hour == 8) & (df["ts"].dt.minute == 0) & (df["cp"] == "P") & df["dte"].between(4, 11)]
            avail.append({"coin": coin, "day": day, "share_no_two_sided_08_30": float((~w["two_sided"]).mean()) if len(w) else np.nan,
                          "has_put_delta_le_0.12": bool((at8["abs_delta"] <= 0.12).any()),
                          "has_put_delta_ge_0.25": bool((at8["abs_delta"] >= 0.25).any())})
            dp = pd.read_parquet(CLEAN / "bybit_book" / f"{day}_{coin}_USDT.ob25.depth.parquet")
            dp = dp.merge(df[["ts", "symbol", "cp", "dte", "abs_delta"]], on=["ts", "symbol"])
            depth_rows.append(dp[(dp["cp"] == "P") & dp["dte"].between(5, 8)].assign(coin=coin, day=day))
            ivcmp.append(_iv_vs_deribit(coin, day, cfg))
            parity.append(_parity(two, coin, cfg))
    sp = pd.concat(spreads, ignore_index=True) if spreads else pd.DataFrame()
    dp = pd.concat(depth_rows, ignore_index=True) if depth_rows else pd.DataFrame()
    return {"spreads": sp, "availability": pd.DataFrame(avail), "depth": dp,
            "iv": pd.concat([x for x in ivcmp if x is not None], ignore_index=True) if any(x is not None for x in ivcmp) else pd.DataFrame(),
            "parity": pd.concat([x for x in parity if x is not None], ignore_index=True) if any(x is not None for x in parity) else pd.DataFrame()}


def spread_table(sp: pd.DataFrame) -> pd.DataFrame:
    g = sp.groupby(["coin", "cp", "dte_bin", "delta_bucket"], observed=True)["hs_frac"]
    return g.agg(median="median", p90=lambda x: x.quantile(0.9), n="size").reset_index()


def measured_hs(sp: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, dict[float, float]]:
    """Median quoted half-spread of puts with 5-8 days to expiry, per |delta| bucket and asset (for max(prior, measured))."""
    lo, hi = cfg["costs"]["measured_bucket_days_to_expiry"]
    x = sp[(sp["cp"] == "P") & sp["dte"].between(lo, hi)]
    return {coin: {float(k): float(v) for k, v in g.groupby("delta_bucket", observed=True)["hs_frac"].median().items()}
            for coin, g in x.groupby("coin")}


def depth_medians(dp: pd.DataFrame) -> dict[tuple[str, str, int], float]:
    """(coin, leg, k) -> median contracts inside k x half-spread: short leg sells into bids (|delta| 0.15-0.35),
    long leg buys from asks (|delta| 0.05-0.15)."""
    out = {}
    for coin, g in dp.groupby("coin"):
        s, l = g[g["abs_delta"].between(0.15, 0.35)], g[g["abs_delta"].between(0.05, 0.15)]
        for k in (1, 2, 3):
            out[(coin, "s", k)] = float(s[f"bid_{k}x"].median())
            out[(coin, "l", k)] = float(l[f"ask_{k}x"].median())
    return out


def _iv_vs_deribit(coin: str, day: str, cfg: dict[str, Any]) -> pd.DataFrame | None:
    """Bybit trade IV minus the Deribit smile of the same expiry fitted on the same 07-09 UTC window (descriptive)."""
    tr = _csv("trades", coin, day)
    path = CLEAN / "deribit" / f"trades_{coin}.parquet"
    if tr is None or not path.exists():
        return None
    tr["ts"] = pd.to_datetime(tr["timestamp"], unit="ms", utc=True)
    tr = pd.concat([tr, parse_symbol(tr["instrument_name"])], axis=1)
    lo = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=7)
    tr = tr[(tr["ts"] >= lo) & (tr["ts"] < lo + pd.Timedelta(hours=2))]
    d = pd.read_parquet(path, filters=[("ts", ">=", lo), ("ts", "<", lo + pd.Timedelta(hours=2))])
    out = []
    for E, g in tr.groupby("expiry"):
        dg = d[d["expiry"] == E]
        s = sm.fit(dg, lo + pd.Timedelta(hours=2), E, cfg) if len(dg) else None
        if s is None or s.coef is None:
            continue
        out.append(pd.DataFrame({"coin": coin, "day": day, "expiry": E, "strike": g["strike"], "cp": g["cp"],
                                 "iv_bybit": g["iv"] * 100, "iv_deribit": s.sigma(g["strike"].to_numpy()) * 100,
                                 "dte": (E - g["ts"]).dt.total_seconds() / 86400, "moneyness": np.log(g["strike"] / s.F)}))
    if not out:
        return None
    x = pd.concat(out, ignore_index=True)
    return x[(x["moneyness"].abs() <= 0.25) & (x["dte"] >= 1)]          # no extrapolation of the Deribit smile


def _parity(two: pd.DataFrame, coin: str, cfg: dict[str, Any]) -> pd.DataFrame | None:
    """Conversion/reversal against the perp after taker fees on 3 legs (L8 style), per minute sample."""
    perp = pd.read_parquet(CLEAN / "kline" / "last" / f"{cfg['assets'][coin]['perp']}.parquet", columns=["ts", "open"])
    c = two[two["cp"] == "C"].set_index(["ts", "expiry", "strike"])[["bid", "ask"]]
    p = two[two["cp"] == "P"].set_index(["ts", "expiry", "strike"])[["bid", "ask"]]
    j = c.join(p, lsuffix="_c", rsuffix="_p", how="inner").reset_index().merge(perp, on="ts")
    if j.empty:
        return None
    k = cfg["costs"]
    S, K = j["open"], j["strike"]
    fee = lambda px: np.minimum(k["taker_fee_rate"] * S, k["fee_cap_of_price"] * px)
    perp_cost = (5.5 + 1) / 1e4 * S
    conv = S - (j["ask_c"] - j["bid_p"] + K) - fee(j["ask_c"]) - fee(j["bid_p"]) - perp_cost     # buy C, sell P, short perp
    rev = (j["bid_c"] - j["ask_p"] + K) - S - fee(j["bid_c"]) - fee(j["ask_p"]) - perp_cost      # sell C, buy P, long perp
    return pd.DataFrame({"coin": coin, "ts": j["ts"], "expiry": j["expiry"], "strike": K,
                         "edge_usd": np.maximum(conv, rev), "violation": (conv > 0) | (rev > 0)})


def term_structure(cfg: dict[str, Any]) -> pd.DataFrame:
    """Side check 1: annualised basis of Bybit dated USDT futures vs spot now; return on capital = basis net / (1 + 1/L)."""
    rows = []
    get = lambda q: json.load(urllib.request.urlopen(urllib.request.Request(f"{cfg['data']['bybit_rest']}{q}",
                                                                              headers={"User-Agent": "vrp-probe/V1"}), timeout=30))
    for coin in cfg["assets"]:
        spot = float(get(f"/v5/market/tickers?category=spot&symbol={coin}USDT")["result"]["list"][0]["lastPrice"])
        inst = get(f"/v5/market/instruments-info?category=linear&baseCoin={coin}&limit=1000")["result"]["list"]
        for i in inst:
            if i.get("contractType") != "LinearFutures":
                continue
            t = get(f"/v5/market/tickers?category=linear&symbol={i['symbol']}")["result"]["list"][0]
            days = (int(i["deliveryTime"]) / 1000 - pd.Timestamp.now(tz="UTC").timestamp()) / 86400
            fut = float(t["lastPrice"])
            gross = (fut / spot - 1) * 365 / days
            fees = (2 * 5.5 + 2 * 10) / 1e4 * 365 / days          # futures taker in/out (delivery ~ exit), spot 10 bp in/out
            for L in (2, 3):
                rows.append({"coin": coin, "symbol": i["symbol"], "days": round(days, 1), "spot": spot, "future": fut,
                             "basis_apr": gross, "net_apr_notional": gross - fees, "leverage": L,
                             "return_on_capital": (gross - fees) / (1 + 1 / L), "beats_5pct": (gross - fees) / (1 + 1 / L) > 0.05})
    return pd.DataFrame(rows)
