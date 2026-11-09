"""Press-release timestamps from public Q4 Inc. IR feeds (GetPressReleaseList, no key), years 2025-2026.

Tries investor./investors./ir. prefixes on the company domain plus the guessed IR host from probe_rss.
Raw JSON -> data/raw/q4/<TICKER>_<year>.json; data/ref/q4_hosts.csv lists the host found per ticker.
"""
import csv, json
from common import ROOT, http, save_raw
from probe_rss import HOSTS

DOMAIN = {
 "AAOI": "ao-inc.com", "NFLX": "netflix.net", "AAPL": "apple.com", "ACN": "accenture.com", "AMAT": "appliedmaterials.com", "AMD": "amd.com",
 "AMZN": "aboutamazon.com", "ARM": "arm.com", "ASML": "asml.com", "AVGO": "broadcom.com", "BABA": "alibabagroup.com",
 "BE": "bloomenergy.com", "BMNR": "bitminetech.io", "CBRS": "cerebras.ai", "COIN": "coinbase.com", "COST": "costco.com",
 "CRCL": "circle.com", "CRWD": "crowdstrike.com", "CRWV": "coreweave.com", "CVX": "chevron.com",
 "DELL": "delltechnologies.com", "GEV": "gevernova.com", "GLW": "corning.com", "GME": "gamestop.com", "GOOGL": "abc.xyz",
 "HIMS": "hims.com", "HOOD": "robinhood.com", "IBM": "ibm.com", "ICE": "theice.com", "INTC": "intc.com",
 "IREN": "iren.com", "LITE": "lumentum.com", "LLY": "lilly.com", "LRCX": "lamresearch.com", "MELI": "mercadolibre.com",
 "META": "atmeta.com", "MRNA": "modernatx.com", "MRVL": "marvell.com", "MSFT": "microsoft.com", "MSTR": "strategy.com",
 "MU": "micron.com", "NBIS": "nebius.group", "NET": "cloudflare.net", "NOK": "nokia.com", "NOW": "servicenow.com",
 "NU": "nu.com.br", "NVDA": "nvidia.com", "ORCL": "oracle.com", "PANW": "paloaltonetworks.com", "PLTR": "palantir.com",
 "PURRDAT": "hyperliquidstrategies.com", "QCOM": "qualcomm.com", "QNT": "quantinuum.com", "RDDT": "redditinc.com",
 "RIVN": "rivian.com", "RKLB": "rocketlabcorp.com", "SKHY": "skhynix.com", "SNAP": "snap.com", "SNDK": "sandisk.com",
 "SPCX": "spacex.com", "STX": "seagate.com", "TSLA": "tesla.com", "TSM": "tsmc.com", "TTWO": "take2games.com",
 "TWST": "twistbioscience.com", "UMC": "umc.com", "USAR": "usare.com", "WDC": "wdc.com",
}
Q = ("/feed/PressRelease.svc/GetPressReleaseList?LanguageId=1&bodyType=0&pressReleaseDateFilter=3"
     "&categoryId=1cb807d2-208f-4bc3-9133-6a9ad45ac3b0&pageSize=-1&pageNumber=0&tagList=&includeTags=true"
     "&year={y}&excludeSelection=1")


def try_host(h):
    try:
        d = json.loads(http(f"https://{h}" + Q.format(y=2026), tries=1, timeout=15))["GetPressReleaseListResult"]
        return d if d else None
    except Exception:
        return None


def one(t):
    cands = [HOSTS[t].split("/")[0]] + [p + DOMAIN[t] for p in ("investor.", "investors.", "ir.")]
    host = next((h for h in dict.fromkeys(cands) if try_host(h)), "")
    data = {y: http(f"https://{host}" + Q.format(y=y), timeout=30) for y in (2025, 2026)} if host else {}
    return t, host, data


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    rows = []
    with ThreadPoolExecutor(12) as ex:
        for t, host, data in ex.map(one, sorted(DOMAIN)):
            for y, b in data.items():  # manifest writes stay in the main thread
                save_raw(f"q4/{t}_{y}.json", b, f"https://{host} Q4 GetPressReleaseList year={y}")
            rows.append([t, host])
            print(t, host or "-", flush=True)
    with open(ROOT / "data/ref/q4_hosts.csv", "w", newline="") as f:
        csv.writer(f).writerows([["ticker", "q4_host"]] + rows)
