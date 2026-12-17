"""H-C2: Uniswap v3 pools vs CEX, block by block, on dev days. Public RPC (drpc free plan, 100 blocks per log request).

Run from xarb_probe/: python scripts/h_c2.py fetch | analyze
- fetch: Swap logs of all pools of a chain per day -> data/raw/amm/<chain>/<day>.json.gz; base fee per block via
  eth_feeHistory -> same file. Ethereum: all dev days; Base: subsample (43 200 blocks/day). Arbitrum, BSC, Solana:
  dropped (Arbitrum 345 600 blocks/day at 100 per request; BSC 429 on the free node; Solana needs other tooling).
- analyze: pool state at the end of every block (as-of last swap; in-range liquidity only) vs CEX best price one block
  later (data/derived/<day>/cex1s_<coin>.csv.gz). Optimal size on the pool curve within the current range, minus pool
  fee, CEX taker fee and gas (base fee of that block x gas_units, no priority tip). Writes reports/h_c2_*.csv.
Competition: a profitable end-of-block state that is gone at the end of the next block (run of length 1) was taken by
someone else or by the CEX move; "remainder" = runs lasting >= 2 blocks (left for a player one block late; in a trend
this also counts fresh gaps that others compete for); "untouched" = the second block of a run in which nobody swapped
in the pool at all (the strict "left over" share). Priority fees / builder bribes are not modelled: both are upper bounds.
shortcut: liquidity outside the current tick is ignored (large arbs that cross ticks are mis-sized); one trade per run.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xarb import common as C  # noqa: E402

SWAP = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
CHAINS = {
    "ethereum": {"url": "https://eth.drpc.org", "bt": 12.0, "days": "dev", "pools": {
        "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640": ("ETH", "s0", 6, 18, 0.0005, "USDC"),    # USDC/WETH 0.05%
        "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d8": ("ETH", "s0", 6, 18, 0.003, "USDC"),     # USDC/WETH 0.3%
        "0x11b815efb8f581194ae79006d24e0d814b7697f6": ("ETH", "r0", 18, 6, 0.0005, "USDT"),    # WETH/USDT 0.05%
        "0x99ac8ca7087fa4a2a1fb6357269965a2014abc35": ("BTC", "r0", 8, 6, 0.003, "USDC")}},    # WBTC/USDC 0.3%: WBTC/BTC basis
    "base": {"url": "https://base.drpc.org", "bt": 2.0, "days": "sub", "pools": {
        "0xd0b53d9277642d899df5c87a3966a349a798f224": ("ETH", "r0", 18, 6, 0.0005, "USDC")}},  # WETH/USDC 0.05%
}
# all dev days since the chain launched: 6 days were below min_cell_days and C1, so the frozen rule could not judge Base
BASE_DAYS = pd.date_range("2023-09-01", "2025-06-01", freq="MS").strftime("%Y-%m-%d").tolist()
GAS_UNITS = 150_000
ACCESS = ["bybit-spot", "okex", "gate-io", "kucoin"]
ALL = ACCESS + ["binance", "coinbase"]
CAPS = [1_000, 10_000, 100_000]


def rpc(url: str, method: str, params: list):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    for i in range(8):
        try:
            req = urllib.request.Request(url, body, {"Content-Type": "application/json", "User-Agent": "xarb-probe/X1"})
            r = json.loads(urllib.request.urlopen(req, timeout=60).read())
            if "result" in r:
                return r["result"]
            time.sleep(2 ** i)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 ** i)
    raise RuntimeError(f"{method} failed on {url}")


def block_at(url: str, ts: int, lo: int, hi: int) -> int:
    """First block with timestamp >= ts (binary search)."""
    while lo < hi:
        mid = (lo + hi) // 2
        if int(rpc(url, "eth_getBlockByNumber", [hex(mid), False])["timestamp"], 16) < ts:
            lo = mid + 1
        else:
            hi = mid
    return lo


def fetch(holdout: bool = False) -> None:
    cfg, _ = C.check_frozen()
    for chain, c in CHAINS.items():
        if holdout and chain != "base":
            continue
        head = int(rpc(c["url"], "eth_blockNumber", []), 16)
        for day in C.days(cfg, "holdout") if holdout else (cfg["days"]["dev"] if c["days"] == "dev" else BASE_DAYS):
            out = C.RAW / "amm" / chain / f"{day}.json.gz"
            if out.exists():
                continue
            t0 = int(pd.Timestamp(day, tz="UTC").timestamp())
            b0 = block_at(c["url"], t0, 1, head)
            b1 = block_at(c["url"], t0 + 86_400, b0, head)
            logs, fees = [], []
            for a in range(b0, b1, 100):
                logs += rpc(c["url"], "eth_getLogs", [{"address": list(c["pools"]), "topics": [SWAP],
                                                       "fromBlock": hex(a), "toBlock": hex(min(a + 99, b1 - 1))}])
            for a in range(b0, b1, 1024):
                n = min(1024, b1 - a)
                fees += rpc(c["url"], "eth_feeHistory", [hex(n), hex(a + n - 1), []])["baseFeePerGas"][:n]
            out.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(out, "wt", encoding="utf-8") as fh:
                json.dump({"b0": b0, "b1": b1, "base_fee": [int(x, 16) for x in fees],
                           "logs": [[int(l["blockNumber"], 16), int(l["logIndex"], 16), int(l["blockTimestamp"], 16),
                                     l["address"].lower(), l["data"]] for l in logs]}, fh)
            print(chain, day, b1 - b0, "blocks", len(logs), "swaps", flush=True)


def word(data: str, i: int, signed: bool = False) -> int:
    v = int(data[2 + 64 * i: 2 + 64 * (i + 1)], 16)
    return v - (1 << 256) if signed and v >= 1 << 255 else v


def profit(sig, Lh, cb, cs, fp, cap):
    """Best one-shot arb against the pool (sqrt price sig of the risky asset in USD, in-range liquidity Lh) and a CEX
    with effective buy price cb and sell price cs. Notional capped at cap (USD). Returns USD profit before gas."""
    out = np.zeros_like(sig)
    sell = sig ** 2 * (1 - fp) > cb                     # pool pays more than the CEX costs: buy CEX, sell to pool
    s_t = np.sqrt(cb / (1 - fp))
    s_t = np.maximum(s_t, sig - cap / Lh)                # S out of the pool <= cap
    r_paid = Lh * (1 / s_t - 1 / sig) / (1 - fp)
    out = np.where(sell, Lh * (sig - s_t) - r_paid * cb, out)
    buy = sig ** 2 / (1 - fp) < cs                       # pool is cheap: buy from pool, sell on the CEX
    s_t = np.sqrt(cs * (1 - fp))
    s_t = np.minimum(s_t, sig + cap * (1 - fp) / Lh)     # S paid <= cap
    s_paid = Lh * (s_t - sig) / (1 - fp)
    out = np.where(buy, Lh * (1 / sig - 1 / s_t) * cs - s_paid, out)
    return np.maximum(out, 0.0)


def runs1d(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]


def analyze(holdout: bool = False) -> None:
    cfg, _ = C.check_frozen()
    fee = {v: cfg["venues"][v]["fee_bp"] / 1e4 for v in ALL}
    want = set(C.days(cfg, "holdout") if holdout else cfg["days"]["dev"])
    # holdout: the chosen pool at $10k, costs x1.5 and each venue alone (the "2 pairs" of C3)
    scopes = [("accessible", ACCESS, 1.0), ("x1.5", ACCESS, 1.5)] + [(v, [v], 1.0) for v in ACCESS] if holdout else [
        ("accessible", ACCESS, 1.0), ("all", ALL, 1.0)]
    rows = []
    for chain, c in CHAINS.items():
        if holdout and chain != "base":
            continue
        for f in sorted((C.RAW / "amm" / chain).glob("*.json.gz")):
            day = f.name[:10]
            if day not in want:
                continue
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                j = json.load(fh)
            if not j["logs"]:                                       # pool not launched yet
                continue
            blocks = np.arange(j["b0"], j["b1"])
            lg = pd.DataFrame(j["logs"], columns=["block", "li", "ts", "pool", "data"]).sort_values(["block", "li"])
            bts = lg.groupby("block").ts.first()
            ts = np.interp(blocks, bts.index.to_numpy(), bts.to_numpy())    # blocks without swaps: interpolated time
            base_fee = np.array(j["base_fee"], float)
            rate_p = C.DERIVED / day / "cex1s_rate.csv.gz"
            for pool, (coin, orient, d0, d1, fp, quote) in c["pools"].items():
                cex_p = C.DERIVED / day / f"cex1s_{coin}.csv.gz"
                eth_p = C.DERIVED / day / "cex1s_ETH.csv.gz"
                e = lg[lg.pool == pool]
                if e.empty or not cex_p.exists() or not eth_p.exists() or (quote == "USDC" and not rate_p.exists()):
                    continue
                cx, ex = pd.read_csv(cex_p), pd.read_csv(eth_p)
                sq = np.array([word(x, 2) for x in e.data], float) / 2 ** 96
                L = np.array([word(x, 3) for x in e.data], float)
                p01 = sq ** 2 * 10 ** (d0 - d1)
                p = 1 / p01 if orient == "s0" else p01
                Lh = L / 10 ** ((d0 + d1) / 2)
                if quote == "USDC":                        # pool in USDC (= USD) -> USDT units, like the CEX grid
                    rt = pd.read_csv(rate_p).usd_per_usdt.to_numpy()
                    conv = 1 / rt[np.clip((e.ts.to_numpy() - cx.t_ms.iloc[0] / 1000).astype(int), 0, len(rt) - 1)]
                    p, Lh = p * conv, Lh * np.sqrt(conv)   # stable side rescaled: price x conv, liquidity x sqrt(conv)
                ok = (L > 0) & np.isfinite(p)
                # end-of-block state = last swap of the block, carried to later blocks
                last = e.assign(sig=np.sqrt(p), Lh=Lh, ok=ok)[ok].groupby("block").last()
                k = np.searchsorted(last.index.to_numpy(), blocks, side="right") - 1
                have = k >= 0
                sig = np.where(have, last.sig.to_numpy()[np.maximum(k, 0)], np.nan)
                lh = np.where(have, last.Lh.to_numpy()[np.maximum(k, 0)], np.nan)
                swapped_next = np.r_[np.isin(blocks[1:], last.index.to_numpy()), False]
                sec = np.clip(((ts + c["bt"]) - cx.t_ms.iloc[0] / 1000).astype(int), 0, len(cx) - 1)   # CEX one block later
                ethusd = ((ex.filter(like="_bid").median(axis=1) + ex.filter(like="_ask").median(axis=1)) / 2).to_numpy()[sec]
                gas = GAS_UNITS * base_fee * 1e-18 * ethusd
                mid = ((cx.filter(like="_bid").median(axis=1) + cx.filter(like="_ask").median(axis=1)) / 2).to_numpy()[sec]
                for scope, vs, fm in scopes:
                    vs = [v for v in vs if f"{v}_ask" in cx]
                    if not vs:
                        continue
                    cb = np.nanmin(np.stack([cx[f"{v}_ask"].to_numpy()[sec] * (1 + fee[v] * fm) for v in vs]), 0)
                    cs = np.nanmax(np.stack([cx[f"{v}_bid"].to_numpy()[sec] * (1 - fee[v] * fm) for v in vs]), 0)
                    sane = np.abs(sig ** 2 / mid - 1) < 0.02
                    # same block: a profitable state right after a swap that is gone by the end of that block
                    ee = e.assign(sig=np.sqrt(p), Lh=Lh)[ok]
                    isl = ~ee.block.duplicated(keep="last").to_numpy()
                    eb = ee.block.to_numpy()
                    sec0 = np.clip((ee.ts.to_numpy() - cx.t_ms.iloc[0] / 1000).astype(int), 0, len(cx) - 1)
                    cb0 = np.nanmin(np.stack([cx[f"{v}_ask"].to_numpy()[sec0] * (1 + fee[v]) for v in vs]), 0)
                    cs0 = np.nanmax(np.stack([cx[f"{v}_bid"].to_numpy()[sec0] * (1 - fee[v]) for v in vs]), 0)
                    g0 = gas[np.clip(eb - j["b0"], 0, len(gas) - 1)]
                    pe = np.nan_to_num(profit(ee.sig.to_numpy(), ee.Lh.to_numpy(), cb0, cs0, fp, 10_000)) - g0
                    end_ok = pd.Series(pe[isl], index=eb[isl]).reindex(eb).to_numpy() > 0
                    intra = (~isl) & (pe > 0)
                    same = float((~end_ok[intra]).mean()) if intra.any() else np.nan
                    for cap in CAPS:
                        pr = np.nan_to_num(profit(sig, lh, cb, cs, fp * fm, cap)) - gas * fm
                        pr = np.where(sane, pr, 0.0)
                        st, en = runs1d(pr > 0)
                        ln = en - st
                        best = np.array([pr[a:b].max() for a, b in zip(st, en)]) if len(st) else np.zeros(0)
                        second = np.array([pr[a + 1] if b - a >= 2 else 0.0 for a, b in zip(st, en)])
                        by_swap = swapped_next[en - 1] if len(st) else np.zeros(0, bool)
                        untouched = np.array([pr[a + 1] if b - a >= 2 and not swapped_next[a] else 0.0 for a, b in zip(st, en)])
                        short = ln < cfg["ha"]["closed_withdrawal_min"] * 60 / c["bt"]    # run under 30 min: not "closed withdrawal"
                        rows.append({"chain": chain, "pool": pool[:10], "coin": coin, "fee_pool": fp, "day": day,
                                     "scope": scope, "cap": cap, "blocks": len(blocks), "swaps": len(e),
                                     "intra_opps": int(intra.sum()), "share_closed_same": same,
                                     "runs": len(st), "share_closed_next": float((ln == 1).mean()) if len(st) else np.nan,
                                     "share_closed_by_swap": float(by_swap[ln == 1].mean()) if (ln == 1).any() else np.nan,
                                     "oracle_usd": best.sum(), "remainder_usd": second.sum(), "untouched_usd": untouched.sum(),
                                     "untouched_short_usd": untouched[short].sum(),
                                     "gas_med_usd": float(np.nanmedian(gas)), "sane_share": float(sane.mean())})
            print(chain, day, flush=True)
    df = pd.DataFrame(rows)
    tag = "h_c2_holdout" if holdout else "h_c2"
    df.to_csv(C.REPORTS / f"{tag}_days.csv", index=False)
    g = df.groupby(["chain", "pool", "coin", "fee_pool", "scope", "cap"])
    s = g.agg(days=("day", "nunique"), runs_day=("runs", "mean"), closed_same=("share_closed_same", "mean"),
              closed_next=("share_closed_next", "mean"),
              by_swap=("share_closed_by_swap", "mean"), oracle_day=("oracle_usd", "mean"),
              remainder_day=("remainder_usd", "mean"), untouched_day=("untouched_usd", "mean"), gas_med=("gas_med_usd", "median")).reset_index()
    s["oracle_annual"] = s.oracle_day * 365 / s.cap
    s["remainder_annual"] = s.remainder_day * 365 / s.cap
    s["untouched_annual"] = s.untouched_day * 365 / s.cap
    s.to_csv(C.REPORTS / f"{tag}_summary.csv", index=False)
    print(s.round(3).to_string())


if __name__ == "__main__":
    {"fetch": fetch, "analyze": analyze, "fetch-holdout": lambda: fetch(True), "analyze-holdout": lambda: analyze(True)}[sys.argv[1]]()
