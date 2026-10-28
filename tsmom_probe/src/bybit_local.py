"""Bybit: current linear instruments (lot sizes, min notional, max leverage). Bybit klines/funding come from F2 (clean.py)."""

from __future__ import annotations

import gzip
import json
from typing import Any

import pandas as pd

from .common import RAW, Http, now_utc

PATH = RAW / "bybit" / "instruments_linear.json.gz"


def instruments(http: Http, cfg: dict[str, Any]) -> int:
    if PATH.exists():
        return len(table())
    pages, cursor = [], ""
    while True:
        url = f"{cfg['data']['bybit_rest']}/v5/market/instruments-info?category=linear&limit=1000" + (f"&cursor={cursor}" if cursor else "")
        body, _ = http.get(url)
        pages.append({"url": url, "received_utc": now_utc(), "body": body.decode()})
        res = json.loads(body)["result"]
        cursor = res.get("nextPageCursor") or ""
        if not cursor:
            break
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_bytes(gzip.compress(json.dumps(pages).encode()))
    return len(table())


def table() -> pd.DataFrame:
    rows = [x for p in json.loads(gzip.decompress(PATH.read_bytes())) for x in json.loads(p["body"])["result"]["list"]]
    df = pd.DataFrame([{"symbol": r["symbol"], "contract": r["contractType"], "status": r["status"],
                        "qty_step": float(r["lotSizeFilter"]["qtyStep"]), "min_qty": float(r["lotSizeFilter"]["minOrderQty"]),
                        "min_notional": float(r["lotSizeFilter"].get("minNotionalValue") or 0),
                        "max_leverage": float(r["leverageFilter"]["maxLeverage"])} for r in rows])
    return df[(df["contract"] == "LinearPerpetual") & df["symbol"].str.endswith("USDT")].set_index("symbol")


def lots_and_margin(cfg: dict[str, Any]) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    """lots: sym -> (qty_step, minNotionalValue in USD); minOrderQty equals qty_step on Bybit linear perps, so rounding covers it;
    margin: sym -> (cross initial-margin rate = 1/maxLeverage of the first risk limit, portfolio-margin shock).
    Symbols not on Bybit now: no lot step, default min notional, the highest known IM rate (conservative)."""
    t = table()
    shock = cfg["capital"]["pm_shock"]
    lots = {s: (r.qty_step, max(r.min_notional, 0.0)) for s, r in t.iterrows()}
    margin = {s: (1 / r.max_leverage, shock.get(s, shock["other"])) for s, r in t.iterrows()}
    margin["__default__"] = (float((1 / t["max_leverage"]).max()), shock["other"])
    return lots, margin
