"""Contract size (coins per contract) for perps whose Tardis quote amounts are in contracts. Public endpoints, no keys.

Run from xarb_probe/: python scripts/fetch_multipliers.py -> data/raw/multipliers.json {venue: {tardis_symbol: coins_per_contract}}
shortcut: today's values applied to all past days; a venue that changed a contract size in 2023-2025 is mis-sized there.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "multipliers.json"


def get(url: str):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "xarb-probe/X1"}), timeout=60).read())


def main() -> None:
    out = {
        "okex-swap": {x["instId"]: float(x["ctVal"]) for x in get("https://www.okx.com/api/v5/public/instruments?instType=SWAP")["data"]
                      if x["settleCcy"] == "USDT"},
        "gate-io-futures": {x["name"]: float(x["quanto_multiplier"]) for x in get("https://api.gateio.ws/api/v4/futures/usdt/contracts")},
        "kucoin-futures": {x["symbol"]: float(x["multiplier"]) for x in get("https://api-futures.kucoin.com/api/v1/contracts/active")["data"]},
        "huobi-dm-linear-swap": {x["contract_code"]: float(x["contract_size"])
                                 for x in get("https://api.hbdm.com/linear-swap-api/v1/swap_contract_info")["data"]},
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in out.items()}, out["okex-swap"].get("BTC-USDT-SWAP"), out["kucoin-futures"].get("XBTUSDTM"))


if __name__ == "__main__":
    main()
