"""MOEX against saved Bybit results (Stage 4 screening, Stage 5 book IC); read only."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .common import REPO


def bybit_ceiling(cfg: dict[str, Any]) -> pd.DataFrame:
    t = pd.read_csv(REPO / cfg["ceiling"]["bybit_run"] / "required_accuracy_by_symbol.csv")
    t = t[t["symbol"].isin(["BTCUSDT", "ETHUSDT"]) & (t["regime"] == "all") & (t["notional_usd"] == 10000.0)]
    return t[["symbol", "horizon_min", "scope", "scenario", "abs_move_mean_median", "total_cost_bps", "p_star_median"]]


def bybit_book(cfg: dict[str, Any]) -> pd.DataFrame:
    run = REPO / cfg["book"]["bybit_run"]
    lat = pd.read_csv(run / "h1_latency.csv")
    lat = lat[(lat["symbol"] == "BTCUSDT") & (lat["feature"] == "obi_l1") & (lat["period"] == "dev")]
    hor = pd.read_csv(run / "h3_horizon_curve.csv")
    hor = hor[(hor["symbol"] == "BTCUSDT") & (hor["feature"] == "obi_l1") & (hor["period"] == "dev") & (hor["kind"] == "events")]
    return pd.concat([lat[["buffer_ms", "horizon", "mean", "n_days", "share_pos"]],
                      hor.assign(buffer_ms=250)[["buffer_ms", "horizon", "mean", "n_days", "share_pos"]]], ignore_index=True)


def compare(cfg: dict[str, Any], costs: pd.DataFrame, ceiling: pd.DataFrame, book_ic: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    rt = cfg["costs"]["bybit_round_trip_bps"]
    spread = cfg["bybit_reference"]["stage4_spread_bps_btc"]
    for scen, fee in rt.items():
        taker_sides = {"taker_taker": 2, "maker_taker": 1, "maker_maker": 0}[scen]
        b = fee + taker_sides * spread / 2
        for broker in ("b0", cfg["costs"]["base_broker"], "b_pct0.025"):
            part = costs[costs["broker"] == broker][scen]
            rows.append({"section": "costs_round_trip_bps", "key": f"{scen}|{broker}", "moex_median": part.median(),
                         "moex_min": part.min(), "moex_max": part.max(), "bybit_btc": b})
    by = bybit_ceiling(cfg)
    moex = ceiling[(ceiling["regime"] == "all") & (ceiling["broker"] == cfg["costs"]["base_broker"]) & ~ceiling["insufficient"]]
    for (h, scope, scen), part in moex.groupby(["horizon_min", "scope", "scenario"]):
        ref = by[(by["horizon_min"] == h) & (by["scope"] == ("full" if scope == "full" else scope)) & (by["scenario"] == scen)]
        best = part.loc[part["p_star"].idxmin()]
        rows.append({"section": "p_star", "key": f"h{h}|{scope}|{scen}", "moex_median": part["p_star"].median(),
                     "moex_min": best["p_star"], "moex_best_instrument": best["instrument"],
                     "bybit_btc": ref.loc[ref["symbol"] == "BTCUSDT", "p_star_median"].squeeze() if len(ref) else None,
                     "bybit_eth": ref.loc[ref["symbol"] == "ETHUSDT", "p_star_median"].squeeze() if len(ref) else None})
    if book_ic is not None:
        bb = bybit_book(cfg)
        obi = book_ic[book_ic["feature"] == "obi_l1"]
        for (b, h), part in obi.groupby(["buffer_ms", "horizon"]):
            ref = bb[(bb["buffer_ms"] == b) & (bb["horizon"] == h)]
            rows.append({"section": "ic_obi_l1", "key": f"b{b}|{h}", "moex_median": part["ic"].median(),
                         "moex_min": part["ic"].min(), "moex_max": part["ic"].max(),
                         "moex_si": part.loc[part["instrument"] == "Si", "ic"].squeeze(),
                         "bybit_btc": ref["mean"].squeeze() if len(ref) else None,
                         "bybit_btc_days": ref["n_days"].squeeze() if len(ref) else None})
    for k in ("F1", "V1", "T1"):
        rows.append({"section": "crypto_stage", "key": k, "bybit_btc": cfg["bybit_reference"][k]})
    return pd.DataFrame(rows)
