"""Find free IR press-release RSS feeds per ticker: try common IR-platform URL patterns on a guessed IR host.
Writes data/ref/rss_probe.csv (ticker, url, http, n_items, oldest pubDate). Saves found feeds as raw."""
import csv, re, sys
from email.utils import parsedate_to_datetime
from common import ROOT, http, save_raw

HOSTS = {
 "AAOI": "investors.ao-inc.com", "NFLX": "ir.netflix.net", "AAPL": "www.apple.com/newsroom", "ACN": "newsroom.accenture.com",
 "AMAT": "ir.appliedmaterials.com", "AMD": "ir.amd.com", "AMZN": "ir.aboutamazon.com", "ARM": "investors.arm.com",
 "ASML": "www.asml.com", "AVGO": "investors.broadcom.com", "BABA": "www.alibabagroup.com", "BE": "investor.bloomenergy.com",
 "BMNR": "www.bitminetech.io", "CBRS": "investors.cerebras.ai", "COIN": "investor.coinbase.com", "COST": "investor.costco.com",
 "CRCL": "investor.circle.com", "CRWD": "ir.crowdstrike.com", "CRWV": "investors.coreweave.com", "CVX": "www.chevron.com",
 "DELL": "investors.delltechnologies.com", "GEV": "www.gevernova.com", "GLW": "investor.corning.com",
 "GME": "investor.gamestop.com", "GOOGL": "abc.xyz", "HIMS": "investors.hims.com", "HOOD": "investors.robinhood.com",
 "IBM": "newsroom.ibm.com", "ICE": "ir.theice.com", "INTC": "www.intc.com", "IREN": "investors.iren.com",
 "LITE": "investor.lumentum.com", "LLY": "investor.lilly.com", "LRCX": "investor.lamresearch.com",
 "MELI": "investor.mercadolibre.com", "META": "investor.atmeta.com", "MRNA": "investors.modernatx.com",
 "MRVL": "investor.marvell.com", "MSFT": "news.microsoft.com", "MSTR": "www.strategy.com", "MU": "investors.micron.com",
 "NBIS": "nebius.group", "NET": "cloudflare.net", "NOK": "www.nokia.com", "NOW": "investors.servicenow.com",
 "NU": "www.investidores.nu", "NVDA": "nvidianews.nvidia.com", "ORCL": "investor.oracle.com",
 "PANW": "investors.paloaltonetworks.com", "PLTR": "investors.palantir.com", "PURRDAT": "www.hyperliquidstrategies.com",
 "QCOM": "investor.qualcomm.com", "QNT": "ir.quantinuum.com", "RDDT": "investor.redditinc.com", "RIVN": "rivian.com",
 "RKLB": "investors.rocketlabcorp.com", "SKHY": "news.skhynix.com", "SNAP": "investor.snap.com", "SNDK": "investor.sandisk.com",
 "SPCX": "www.spacex.com", "STX": "investors.seagate.com", "TSLA": "ir.tesla.com", "TSM": "investor.tsmc.com",
 "TTWO": "ir.take2games.com", "TWST": "investors.twistbioscience.com", "UMC": "www.umc.com",
 "USAR": "investors.usare.com", "WDC": "investor.wdc.com",
}
PATTERNS = ["/rss/news-releases.xml", "/news-events/press-releases/rss", "/rss/pressrelease.aspx",
            "/releases.xml", "/rss-feed.rss", "/feed/", "/press-releases/rss", "/news-releases/rss"]


def parse(b):
    items = re.findall(rb"<item>(.*?)</item>", b, re.S)
    dates = []
    for it in items:
        m = re.search(rb"<pubDate>([^<]+)</pubDate>", it)
        if m:
            try:
                dates.append(parsedate_to_datetime(m.group(1).decode().strip()))
            except Exception:
                pass
    return len(items), (min(dates).isoformat() if dates else "")


if __name__ == "__main__":
    rows = []
    for t in sys.argv[1:] or sorted(HOSTS):
        found = False
        for p in PATTERNS:
            url = f"https://{HOSTS[t]}{p}"
            try:
                b = http(url, tries=1)
            except Exception as e:
                continue
            n, oldest = parse(b)
            if n:
                save_raw(f"rss/{t}.xml", b, url)
                rows.append([t, url, n, oldest])
                print(t, url, n, oldest, flush=True)
                found = True
                break
        if not found:
            rows.append([t, "", 0, ""])
            print(t, "-", flush=True)
    with open(ROOT / "data/ref/rss_probe.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "url", "n_items", "oldest"])
        w.writerows(rows)
