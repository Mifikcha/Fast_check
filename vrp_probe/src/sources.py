"""check-sources: is each endpoint reachable from here, and does it serve the historical period we need?"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import pandas as pd

from .common import Rest, now_utc

MS = lambda s: int(pd.Timestamp(s, tz="UTC").value // 10**6)


def _try(name: str, fn) -> dict[str, Any]:
    try:
        return {"source": name, "ok": True, **fn()}
    except Exception as exc:
        return {"source": name, "ok": False, "error": repr(exc)[:300]}


def check(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    d = cfg["data"]
    rest = Rest(d["max_requests_per_s"])
    hist, www, by = d["deribit_history"], d["deribit_www"], d["bybit_rest"]

    def trades(base: str, day: str):
        def f():
            t0 = MS(day) + 7 * 3600_000
            _, js = rest.get(f"{base}/get_last_trades_by_currency_and_time",
                             {"currency": "BTC", "kind": "option", "start_timestamp": t0, "end_timestamp": t0 + 3600_000,
                              "count": 1000, "sorting": "asc"})
            tr = js["result"]["trades"]
            ts = [x["timestamp"] for x in tr]
            return {"n": len(tr), "has_more": js["result"]["has_more"],
                    "first": str(pd.Timestamp(min(ts), unit="ms")) if ts else None,
                    "fields": sorted(tr[0]) if tr else []}
        return f

    def dvol(cur: str):
        def f():
            _, js = rest.get(f"{www}/get_volatility_index_data", {"currency": cur, "start_timestamp": MS("2021-01-01"),
                                                                  "end_timestamp": MS("2021-06-01"), "resolution": 3600})
            data = js["result"]["data"]
            # continuation pages backwards: the earliest point reached in the first page of an early range
            return {"n": len(data), "first": str(pd.Timestamp(data[0][0], unit="ms")) if data else None,
                    "last": str(pd.Timestamp(data[-1][0], unit="ms")) if data else None}
        return f

    def delivery(idx: str):
        def f():
            _, js = rest.get(f"{www}/get_delivery_prices", {"index_name": idx, "offset": 0, "count": 1})
            total = js["result"]["records_total"]
            _, old = rest.get(f"{www}/get_delivery_prices", {"index_name": idx, "offset": total - 1, "count": 1})
            return {"records_total": total, "last": js["result"]["data"][0]["date"], "first": old["result"]["data"][0]["date"]}
        return f

    def kline(path: str, sym: str):
        def f():
            _, js = rest.get(by + path, {"category": "linear", "symbol": sym, "interval": 1, "start": MS("2021-03-01"), "limit": 5})
            lst = js["result"]["list"]
            return {"retCode": js["retCode"], "n": len(lst), "first": str(pd.Timestamp(int(lst[-1][0]), unit="ms")) if lst else None}
        return f

    def options(endpoint: str, coin: str):
        def f():
            _, js = rest.get(by + endpoint, {"category": "option", "baseCoin": coin, "limit": 1000} if "instruments" in endpoint
                             else {"category": "option", "baseCoin": coin})
            lst = js["result"]["list"]
            return {"retCode": js["retCode"], "n": len(lst), "fields": sorted(lst[0]) if lst else []}
        return f

    def archive(kind: str, coin: str, day: str):
        def f():
            url = d["archive"][kind].format(coin=coin, day=day)
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "vrp-probe/V1"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return {"url": url, "status": r.status, "bytes": int(r.headers.get("Content-Length", 0))}
            except urllib.error.HTTPError as exc:
                return {"url": url, "status": exc.code}
        return f

    out = [
        _try("deribit history trades 2021-03-01", trades(hist, "2021-03-01")),
        _try("deribit history trades 2024-06-07", trades(hist, "2024-06-07")),
        _try("deribit history trades 2026-10-23", trades(hist, "2026-10-23")),
        _try("deribit www trades 2021-03-01", trades(www, "2021-03-01")),
        _try("deribit DVOL BTC from 2021", dvol("BTC")),
        _try("deribit DVOL ETH from 2021", dvol("ETH")),
        _try("deribit delivery btc_usd", delivery("btc_usd")),
        _try("deribit delivery eth_usd", delivery("eth_usd")),
        _try("bybit index kline BTCUSDT 2021-03", kline("/v5/market/index-price-kline", "BTCUSDT")),
        _try("bybit mark kline ETHUSDT 2021-03", kline("/v5/market/mark-price-kline", "ETHUSDT")),
        _try("bybit last kline BTCUSDT 2021-03", kline("/v5/market/kline", "BTCUSDT")),
        _try("bybit option instruments BTC", options("/v5/market/instruments-info", "BTC")),
        _try("bybit option tickers ETH", options("/v5/market/tickers", "ETH")),
    ]
    for kind in ("orderbook", "trades", "mark_kline"):
        for day in (d["archive"]["first_day"], "2026-03-09", d["archive"]["recent_last_day"]):
            out.append(_try(f"bybit archive {kind} BTC {day}", archive(kind, "BTC", day)))
    for r in out:
        r["checked_utc"] = now_utc()
    return out


def as_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["| source | ok | details |", "|---|---|---|"]
    for r in rows:
        det = {k: v for k, v in r.items() if k not in ("source", "ok", "checked_utc", "fields")}
        lines.append(f"| {r['source']} | {'yes' if r['ok'] else 'NO'} | `{json.dumps(det, ensure_ascii=False)}` |")
    return "\n".join(lines)
