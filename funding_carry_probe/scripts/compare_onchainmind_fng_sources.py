"""Compare fixed F&G rules on independent public Alternative.me and CMC histories."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from reverse_engineer_onchainmind_composite_fng import ideal_multiple, target


ROOT = Path(__file__).resolve().parents[1]
RAW, REPORTS = ROOT / "data/raw", ROOT / "reports"
CANDIDATES = {
    "source_aligned": (90, 60, "sma", 200, 20, 0, "cross", "smoothed", 0, "next_open"),
    "best_cross_fit": (90, 90, "sma", 0, 0, 5, "cross", "smoothed", -10, "next_open"),
    "best_level_extension": (120, 90, "ema", 0, 20, -5, "level", "smoothed", -10, "next_open"),
}


def main() -> None:
    price = pd.read_csv(RAW / "onchainmind_binance_spot_btcusdt_20261120.csv")
    price["date"] = pd.to_datetime(price.open_time_ms, unit="ms", utc=True).dt.normalize()
    panel = price.set_index("date")[["open", "close"]].astype(float)
    alt = pd.DataFrame(json.loads((RAW / "onchainmind_fng_20261120.json").read_text(encoding="utf-8"))["data"])
    alt.index = pd.to_datetime(pd.to_numeric(alt.timestamp), unit="s", utc=True).dt.normalize()
    alt = alt.value.astype(float).rename("alternative")
    cmc = pd.DataFrame(json.loads((RAW / "onchainmind_cmc_fng_20261120.json").read_text(encoding="utf-8-sig"))["data"])
    cmc.index = pd.to_datetime(pd.to_numeric(cmc.timestamp), unit="s", utc=True).dt.normalize()
    cmc = cmc.value.astype(float).rename("coinmarketcap")
    fng = pd.concat([alt, cmc], axis=1).sort_index()
    common = panel.join(fng, how="inner").dropna().loc["2023-06-29":"2026-11-19"]
    agreement = {"common_days": len(common), "pearson_correlation": float(common.alternative.corr(common.coinmarketcap)), "mean_absolute_difference": float((common.alternative - common.coinmarketcap).abs().mean()), "exact_match_share": float(common.alternative.eq(common.coinmarketcap).mean())}
    rows = []
    for source in ("alternative", "coinmarketcap"):
        data = common[["open", "close", source]].rename(columns={source: "fg"})
        for name, args in CANDIDATES.items():
            state = target(data, *args[:-1])
            multiple, actions, exposure, dd = ideal_multiple(data, state, args[-1])
            rows.append({"source": source, "candidate": name, "start": str(data.index[0].date()), "end": str(data.index[-1].date()), "terminal_multiple": multiple, "signal_actions": actions, "exposure": exposure, "max_drawdown": dd})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "onchainmind_public_fng_source_comparison.csv", index=False)
    (REPORTS / "onchainmind_public_fng_source_comparison.json").write_text(json.dumps(agreement, indent=2), encoding="utf-8")
    print(json.dumps(agreement, indent=2))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
