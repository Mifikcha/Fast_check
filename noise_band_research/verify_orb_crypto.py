"""Independent arithmetic checks for the saved crypto ORB artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
trades = pd.read_csv(HERE / "orb_crypto_trades.csv", parse_dates=["date"])
summary = pd.read_csv(HERE / "orb_crypto_summary.csv")
checks = []

for key, group in trades.groupby(["session", "resolution", "variant"]):
    session, resolution, variant = key
    daily = group.groupby("date").net.sum().sort_index()
    total = 100 * ((1 + daily).prod() - 1)
    row = summary[(summary.session == session) & (summary.resolution == resolution) &
                  (summary.variant == variant) & (summary.cost_bps == 15) & (summary.period == "full")].iloc[0]
    executed = group[group.trade > 0]
    assert len(executed) == row.trades
    assert np.isclose(total, row.total_pct, atol=1e-9)
    assert np.isclose(1e4 * executed.net.mean(), row.avg_trade_bps, atol=1e-9)
    checks.append({"session": session, "resolution": int(resolution), "variant": variant,
                   "trades": len(executed), "total_pct": total})

asset = pd.read_csv(HERE / "orb_crypto_asset_summary.csv")
assert set(asset.symbol) == {"BTCUSDT", "ETHUSDT"}
assert set(asset.cost_bps) == {0, 15}
verification = json.loads((HERE / "orb_crypto_verification.json").read_text(encoding="utf-8"))
assert all(verification["checks"].values())

(HERE / "orb_crypto_recheck.json").write_text(
    json.dumps({"status": "PASS", "independent_groups": checks,
                "asset_summary_rows": len(asset), "source_checks": verification["checks"]}, indent=2),
    encoding="utf-8")
print(f"PASS: {len(checks)} portfolio groups, {len(asset)} asset rows")
