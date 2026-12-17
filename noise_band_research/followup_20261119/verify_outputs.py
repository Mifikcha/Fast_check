"""Independent consistency checks for the H1/H2 continuation artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
VAULT = HERE.parents[1] / "Агент" / "Исследования"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def close(actual: float, expected: float, tolerance=1e-6) -> None:
    assert np.isclose(actual, expected, atol=tolerance, rtol=0), (actual, expected)


def main() -> None:
    checks: list[str] = []
    prereg = json.loads((HERE / "preregister.json").read_text(encoding="utf-8"))
    parent = json.loads((HERE / "parent_reproduction.json").read_text(encoding="utf-8"))
    assert parent["status"] == "passed"
    assert sha256(PARENT / "preregister.json") == prereg["parent_config_sha256"] == parent["parent_config_sha256"]
    assert sha256(PARENT / "research.py") == parent["parent_research_sha256"]
    assert len(parent["checks"]) == 4
    checks.append("parent hashes and 4/4 reproduction remain valid")

    h1 = pd.read_csv(HERE / "h1_period_summary.csv")
    row = h1[(h1.variant == "rvol") & (h1.period == "full") & (h1.scenario == "standard")].iloc[0]
    assert int(row.trades) == 645
    close(row.total_pct, 138.596225516771)
    close(row.sum_bp, 9626.892055750486)
    annual = h1[(h1.variant == "rvol") & h1.period.isin(["2025", "2026"]) & (h1.scenario == "zero_fee")]
    assert (annual.total_pct < 0).all()
    checks.append("H1 full and recent-period economics reconcile")

    bybit = pd.read_csv(HERE / "h1_bybit_vip0_sensitivity.csv")
    close(bybit[(bybit.period == "full") & (bybit.scenario == "bybit_vip0")].total_pct.iloc[0], 123.683873997624)
    assert (bybit[(bybit.period.isin(["2025", "2026"]))].total_pct < 0).all()
    checks.append("H1 Bybit VIP0 sensitivity is present and recent years are negative")

    matched = pd.read_csv(HERE / "h1_matched_control.csv")
    assert len(matched) == 5 and (matched.observed_rvol > matched.null_hi).all()
    assert (matched.p_holm < .01).all()
    tails = pd.read_csv(HERE / "h1_tail_stress.csv")
    close(tails[(tails.unit == "trade") & (tails.top_n == 10)].top_share_of_profit.iloc[0], .9028818430681335)
    assert tails[(tails.unit == "trade") & (tails.top_n == 20)].without_top_sum_bp.iloc[0] < 0
    checks.append("H1 matched-control and tail concentration reconcile")

    h2 = pd.read_csv(HERE / "h2_trade_window_comparison.csv")
    for venue, year, expected in [("binance", 2025, -8.32), ("binance", 2026, -10.83), ("bybit", 2025, -3.55), ("bybit", 2026, -12.97)]:
        actual = h2[(h2.venue == venue) & (h2.symbol == "ETHUSDT") & (h2.year == year) & (h2.scenario == "standard")].total_pct.iloc[0]
        assert abs(actual - expected) < .01, (venue, year, actual)
    checks.append("H2 matched-window PnL reconciles for both venues")

    diffs = pd.read_csv(HERE / "h2_2025_2026_differences.csv")
    eth = diffs[diffs.symbol == "ETHUSDT"]
    assert len(eth) == 16 and (eth.p_holm >= .05).all()
    gate = json.loads((HERE / "h2_model_gate.json").read_text(encoding="utf-8"))
    assert gate["opened"] is False
    assert not list(HERE.glob("*model*.pkl")) and not list(HERE.glob("*model*.joblib"))
    checks.append("H2 has 0/16 Holm passes and model gate stayed closed")

    cutoff = pd.read_csv(HERE / "h2_bybit_2025_cutoff_decomposition.csv")
    late = cutoff[(cutoff.segment == "late_2025_after_oct23") & (cutoff.scenario == "standard")].iloc[0]
    close(late.total_pct, 26.37075056246283)
    checks.append("late-2025 calendar decomposition reconciles")

    daily = list(HERE.glob("daily_pnl_*.csv"))
    assert len(daily) == 6 and all(pd.read_csv(path).date.is_monotonic_increasing for path in daily)
    reports = [
        VAULT / "2026-11-19 Noise band H1 H2 ЕДИНЫЙ ОТЧЕТ.md",
        VAULT / "2026-11-19 Noise band H1 BTC TOKYO RVOL.md",
        VAULT / "2026-11-19 Noise band H2 ETH US REGIMES.md",
        VAULT / "2026-11-19 Noise band H1 H2 FINAL VERDICT.md",
        VAULT / "2026-11-19 Noise band H1 H2 EXPERIMENTS.md",
    ]
    figures = [
        VAULT / "2026-11-19 Noise band H1 диагностика.png",
        VAULT / "2026-11-19 Noise band H1 equity drawdown.png",
        VAULT / "2026-11-19 Noise band H2 диагностика.png",
    ]
    assert all(path.exists() and path.stat().st_size > 1000 for path in reports + figures)
    final_text = reports[0].read_text(encoding="utf-8")
    assert "RESEARCH ONLY" in final_text and "NO-GO" in final_text
    checks.append("six daily PnL files, unified report, archival reports, registry and three figures exist")

    manifest_paths = sorted([p for p in HERE.iterdir() if p.is_file() and p.name not in {"artifact_manifest.json", "verification.json"}] + reports + figures)
    manifest = {str(path.relative_to(HERE.parents[1])): {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in manifest_paths}
    (HERE / "artifact_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {"status": "passed", "checks": checks, "check_count": len(checks), "manifest_files": len(manifest)}
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
