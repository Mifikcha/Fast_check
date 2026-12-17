# Noise band crypto research

This module preserves previous projects and runs. Primary analysis revision: **v2**. Owner-facing reports live in the linked Obsidian vault:

- [FINAL_REPORT](../../Fast_test_vault/Агент/Исследования/2026-11-19%20Noise%20band%20FINAL_REPORT.md)
- [MODEL_SPECIFICATION](../../Fast_test_vault/Агент/Исследования/2026-11-19%20Noise%20band%20MODEL_SPECIFICATION.md)
- [LITERATURE_REVIEW](../../Fast_test_vault/Агент/Исследования/2026-11-19%20Noise%20band%20LITERATURE_REVIEW.md)
- [EXPERIMENTS](../../Fast_test_vault/Агент/Исследования/2026-11-19%20Noise%20band%20EXPERIMENTS.md)
- [NEXT_STEPS](../../Fast_test_vault/Агент/Исследования/2026-11-19%20Noise%20band%20NEXT_STEPS.md)

From `Fast_test`, use `.venv/Scripts/python.exe`. No packages were installed. Dependencies already present: numpy, pandas, pyarrow, scipy, matplotlib, timezone data. `preregister.json` is the immutable study contract. `research_v1.py` and unprefixed historic outputs are retained technical failures, not the final evidence.

```powershell
.\.venv\Scripts\python.exe noise_band_research\research.py --self-check
.\.venv\Scripts\python.exe noise_band_research\independent_check.py
.\.venv\Scripts\python.exe noise_band_research\verify_outputs.py
```

The 4 main commands are `research.py --venue {binance|bybit} --symbol {BTCUSDT|ETHUSDT}`. Each completed revision is guarded against overwrite. To replay on a clean research copy, retain the same script, config, cached data and read-only source paths. To run a new technical revision in place, preserve the current source and use a new `REVISION` prefix; never remove old results/COMPLETE markers to silently replace an experiment. `compare_markets.py`, `analyze_results.py`, `robustness.py`, `write_reports.py` build the downstream artifacts; report creation uses exclusive mode.

Data cache and original source manifests remain in this directory. Original archive paths are under `funding_carry_probe` and `tsmom_probe`. `artifact_manifest.json` and `verification.json` record checks. Existing helpers for funding parsing and block bootstrap/Holm are reused; NYSE calendar is explicit for 2020–2026 with official-source provenance.

No live trading, no private order API, no cloud publication, and no claimed independent holdout success. Statistical gate details and limitations are in the vault reports, not inferred from a COMPLETE marker.
