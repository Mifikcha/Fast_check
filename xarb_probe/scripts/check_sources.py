"""Step 0: which venues x coins Tardis has (free first day of month), file sizes for the volume estimate. No data download.

Run from xarb_probe/: python scripts/check_sources.py
Writes data/raw/tardis_meta/<venue>.json (API answers as received), logs/source_check.json, logs/source_sizes.csv.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
META = ROOT / "data" / "raw" / "tardis_meta"
API = "https://api.tardis.dev/v1/exchanges/{v}"
DS = "https://datasets.tardis.dev/v1/{v}/{t}/{d}/{s}.csv.gz"

# venue -> (kind, quotes accepted in priority order); BingX is not on Tardis (recorded in data_quality.md)
VENUES = {
    "binance": ("spot", ["usdt", "usdc"]), "bybit-spot": ("spot", ["usdt", "usdc"]), "okex": ("spot", ["usdt", "usdc"]),
    "gate-io": ("spot", ["usdt"]), "kucoin": ("spot", ["usdt"]), "huobi": ("spot", ["usdt"]), "bitget": ("spot", ["usdt"]),
    "mexc": ("spot", ["usdt"]), "coinbase": ("spot", ["usd", "usdc", "usdt"]), "kraken": ("spot", ["usd", "usdt"]),
    "bitfinex": ("spot", ["usd", "ust"]), "bitstamp": ("spot", ["usd", "usdt"]), "crypto-com": ("spot", ["usdt", "usd"]),
    "upbit": ("spot", ["krw"]),
    "binance-futures": ("perp", ["usdt"]), "bybit": ("perp", ["usdt"]), "okex-swap": ("perp", ["usdt"]),
    "gate-io-futures": ("perp", ["usdt"]), "kucoin-futures": ("perp", ["usdtm", "usdt"]), "huobi-dm-linear-swap": ("perp", ["usdt"]),
    "bitget-futures": ("perp", ["usdt"]), "mexc-futures": ("perp", ["usdt"]),
    "hyperliquid": ("perp", [""]), "dydx-v4": ("perp", ["usd"]), "lighter": ("perp", [""]),
}
T1 = ["BTC", "ETH"]
T2 = ["SOL", "XRP", "DOGE", "BNB", "ADA", "LINK", "AVAX", "TRX"]
ALIAS = {"BTC": ["btc", "xbt"]}
PROBE_DAY = "2025/06/01"


def get(url: str, rng: bool = False) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "xarb-probe/X1", **({"Range": "bytes=0-0"} if rng else {})})
    for i in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 404):
                return e.code, dict(e.headers), b""
            time.sleep(2 ** i)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 ** i)
    return -1, {}, b""


def meta(v: str) -> dict:
    p = META / f"{v}.json"
    if not p.exists():
        code, _, body = get(API.format(v=v))
        if code != 200:
            raise RuntimeError(f"{v}: {code}")
        META.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
    return json.loads(p.read_text(encoding="utf-8"))


def norm(s: str) -> str:
    return s.lower().replace("-", "").replace("_", "").replace("/", "").replace(":", "")


def find(syms: list[dict], kind: str, coin: str, quotes: list[str]) -> dict | None:
    want = {"spot": {"spot"}, "perp": {"perpetual"}}[kind]
    by = {norm(x["id"]): x for x in syms if x["type"] in want}
    for b in ALIAS.get(coin, [coin.lower()]):
        for q in quotes:
            for key in (b + q, b + q + "swap", b + q + "perp", b):
                if key in by and (q or key == b):
                    return by[key]
    return None


def size(v: str, t: str, day: str, sym: str) -> int | None:
    code, h, _ = get(DS.format(v=v, t=t, d=day, s=sym.upper().replace("/", "-").replace(":", "-")), rng=True)
    if code in (200, 206):
        cr = h.get("Content-Range") or h.get("content-range")
        return int(cr.split("/")[-1]) if cr else int(h.get("Content-Length", 0))
    return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    s4 = pd.read_csv(REPO / "microstructure_alpha_probe/runs/screening/20261015T140624Z/universe.csv")
    bases = [s.removesuffix("USDT").lstrip("0123456789") or s for s in s4.symbol]
    cands = [b for b in dict.fromkeys(bases) if b not in T1 + T2]
    metas = {v: meta(v) for v in VENUES}
    coins = T1 + T2 + cands
    m = {(v, c): find(metas[v]["availableSymbols"], VENUES[v][0], c, VENUES[v][1]) for v in VENUES for c in coins}
    cex = [v for v in VENUES if v not in ("hyperliquid", "dydx-v4", "lighter", "upbit")]
    n_cex = {c: sum(m[(v, c)] is not None for v in cex) for c in cands}
    t3 = [c for c in cands if n_cex[c] >= 3][:20]
    rows = []
    for v in VENUES:
        for c in T1 + T2 + t3:
            x = m[(v, c)]
            if x is None:
                rows.append({"venue": v, "coin": c, "symbol": None})
                continue
            row = {"venue": v, "coin": c, "symbol": x["id"], "since": x.get("availableSince", "")[:10],
                   "to": (x.get("availableTo") or "")[:10], "quotes_bytes_2025_06_01": size(v, "quotes", PROBE_DAY, x["id"])}
            if c == "BTC":
                for d in ("2020/01/01", "2023/01/01", "2026/11/01"):
                    row[f"quotes_bytes_{d.replace('/', '_')}"] = size(v, "quotes", d, x["id"])
                row["book25_bytes_2025_06_01"] = size(v, "book_snapshot_25", PROBE_DAY, x["id"])
            rows.append(row)
            time.sleep(0.05)
    df = pd.DataFrame(rows)
    (ROOT / "logs").mkdir(exist_ok=True)
    df.to_csv(ROOT / "logs" / "source_sizes.csv", index=False)
    (ROOT / "logs" / "source_check.json").write_text(json.dumps(
        {"t1": T1, "t2": T2, "t3": t3, "t3_candidates_cex_count": n_cex, "probe_day": PROBE_DAY,
         "free_rule_checked": "binance quotes 2025-06-01 -> 200, 2025-06-02 -> 401 (2026-11-02)"}, indent=1), encoding="utf-8")
    print(df.pivot_table(index="coin", columns="venue", values="quotes_bytes_2025_06_01", aggfunc="first").notna().sum().to_string())
    print("T3:", t3)


if __name__ == "__main__":
    main()
