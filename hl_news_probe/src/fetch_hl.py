"""Download public Hyperliquid data for xyz US single stocks + index factors.

Candles: every interval the API still serves (1m/15m/1h/1d; API keeps ~5000 last bars per interval).
Funding: full hourly history (paged by 500). Meta snapshot. All raw JSON -> data/raw/hl/, logged in manifest.
"""
import csv, json, re, time
from common import ROOT, info, save_raw

FACTORS = ["xyz:XYZ100", "xyz:SP500"]
STOCK_RE = re.compile(r"common stock|\bADS\b|ordinary share|ADR", re.I)
NOT_STOCK = re.compile(r"\bETF\b|Daily .* Bull|Perpetual Preferred", re.I)  # \b: "Netflix" contains "etf"
# delisted xyz US single stocks (absent from the spec index, present in meta with isDelisted)
DELISTED_STOCKS = ["ACN", "SNAP", "TTWO", "NU", "MELI", "STX", "PANW", "ICE"]


def universe():
    spec = list(csv.DictReader(open(ROOT / "data/ref/spec_index_20261109.csv", encoding="utf-8")))
    syms = [r["instrument"] for r in spec
            if r["ext_hours"].startswith("24/5, from Sunday 8:05 PM ET")
            and STOCK_RE.search(r["description"]) and not NOT_STOCK.search(r["description"])]
    return sorted(set(syms) | set(DELISTED_STOCKS))


def main():
    now = int(time.time() * 1000)
    meta = info({"type": "metaAndAssetCtxs", "dex": "xyz"})
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    save_raw(f"hl/meta/metaAndAssetCtxs_xyz_{stamp}.json", json.dumps(meta).encode(), "HL info metaAndAssetCtxs dex=xyz")
    listed = {u["name"] for u in meta[0]["universe"]}
    stocks = universe()
    coins = [f"xyz:{s}" for s in stocks] + FACTORS
    (ROOT / "data/ref/universe_stocks.txt").write_text("\n".join(stocks) + "\n")
    for c in coins:
        if c not in listed:
            print("not in meta:", c)
            continue
        tag = c.replace(":", "_")
        for iv in ("1m", "15m", "1h", "1d"):
            k = info({"type": "candleSnapshot", "req": {"coin": c, "interval": iv, "startTime": 0, "endTime": now}})
            save_raw(f"hl/candles/{iv}/{tag}.json", json.dumps(k).encode(), f"HL candleSnapshot {c} {iv}")
        fund, start = [], 0
        while True:
            page = info({"type": "fundingHistory", "coin": c, "startTime": start})
            fund += page
            if len(page) < 500:
                break
            start = page[-1]["time"] + 1
        save_raw(f"hl/funding/{tag}.json", json.dumps(fund).encode(), f"HL fundingHistory {c}")
        print(c, len(fund))


if __name__ == "__main__":
    main()
