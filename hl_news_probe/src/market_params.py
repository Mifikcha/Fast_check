"""Per-market parameters for the stock universe: spec index (bounds, resets, max lev) + API meta (growth mode, fee scale)."""
import csv, glob, json, re
from common import ROOT

spec = {r["instrument"]: r for r in csv.DictReader(open(ROOT / "data/ref/spec_index_20261109.csv", encoding="utf-8"))}
m, _ = json.load(open(sorted(glob.glob(str(ROOT / "data/raw/hl/meta/*.json")))[-1]))
meta = {u["name"].split(":")[1]: u for u in m["universe"]}
rows = []
for s in open(ROOT / "data/ref/universe_stocks.txt").read().split() + ["XYZ100", "SP500"]:
    sp, u = spec.get(s, {}), meta.get(s, {})
    b = re.search(r"(\d+(?:\.\d+)?)%", sp.get("bound", ""))
    rows.append({"sym": s, "delisted": u.get("isDelisted", False), "max_lev": u.get("maxLeverage"),
                 "bound_pct": float(b.group(1)) if b else (100 / u["maxLeverage"] if u else None),
                 "bound_src": "spec" if b else "1/maxLev (not in spec)", "resets": sp.get("resets", ""),
                 "growth_mode": u.get("growthMode") or "off", "growth_since_api": u.get("lastFeeScaleChangeTime") or "",
                 "deployer_fee_scale": u.get("deployerFeeScale")})
with open(ROOT / "data/ref/market_params.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
print(len(rows))
