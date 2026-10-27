# Stage V1 — премия за риск волатильности (продажа путовой страховки BTC/ETH)

Отдельный проект-ветка (`stageV1-vrp`). Файлы других этапов не меняются: из `funding_carry_probe/` читаются только
минутные свечи и фандинг (`data/clean`), из `.worktrees/stageF2/.../stats.py` — статистика (импорт по пути).

- Задание: [`docs/IMPLEMENTATION_PROMPT.md`](docs/IMPLEMENTATION_PROMPT.md); обоснование: [`../docs/RESEARCH_REVIEW.md`](../docs/RESEARCH_REVIEW.md).
- План и решения по ходу: [`docs/stageV1_plan.md`](docs/stageV1_plan.md).
- Проверки: [`docs/source_check.md`](docs/source_check.md), [`docs/fee_check.md`](docs/fee_check.md), [`docs/contract_specs.md`](docs/contract_specs.md), [`docs/margin_check.md`](docs/margin_check.md).
- Итог: [`reports/VERDICT_V1A.md`](reports/VERDICT_V1A.md); таблицы: `reports/report_V1A.md`; качество данных: `reports/data_quality_V1.md`.

## Запуск (из этой папки, Python общего `.venv`)

```
python scripts/run_v1.py check-sources      # доступность и глубина истории -> runs/stageV1/<UTC>/source_check.json
python scripts/run_v1.py download-archive   # архив Bybit: стакан ob25, сделки, марк-свечи опционов (~70 ГБ) + компактизация
python scripts/run_v1.py download           # Deribit (сделки 07-09 UTC, DVOL, поставка) + свечи Bybit до 04.2025
python scripts/run_v1.py clean              # parquet в data/clean
python scripts/run_v1.py quality            # reports/data_quality_V1.md (без P&L)
python scripts/run_v1.py bybit-spreads      # полуспреды, глубина, IV Bybit-Deribit, паритет, срочная структура
python -m pytest -q tests                   # тесты этапа
python scripts/run_v1.py freeze             # хеш конфига и кода -> logs/freeze_V1.jsonl, logs/frozen_hash_V1.txt
python scripts/run_v1.py backtest-dev       # разработка: P, V1-V3, издержки, лесенки -> новая папка runs/stageV1/<UTC>/
python scripts/run_v1.py open-holdout       # ОДИН раз -> logs/holdout_V1.jsonl
python scripts/run_v1.py backtest-holdout   # контроль A в ту же папку прогона
python scripts/run_v1.py report             # таблицы и графики, decisions.json (report --run <path> пересобирает)
python scripts/run_v1.py open-reserve       # в шаге A всегда отказ
```

`record-bybit` не реализован: опционный стакан есть в официальном архиве Bybit (см. `docs/source_check.md`).

Сырые данные (`data/raw`, ~70 ГБ) и parquet (`data/clean`) в git не входят.
