# Stage T1 — трендовый моментум (TSMOM) на USDT-перпетуалах с фактическим фандингом

ТЗ: `../docs/IMPLEMENTATION_PROMPT_TSMOM.md`; план и принятые решения: `docs/stageT1_plan.md`;
итог: `reports/VERDICT_T1A.md`. Только публичные данные, никаких ключей и ордеров.

## Команды (из `tsmom_probe/`, общий `..\.venv`)

```powershell
..\.venv\Scripts\python.exe scripts\run_t1.py check-sources     # -> docs/source_check.md, runs/stageT1/<UTC>/source_check.json
..\.venv\Scripts\python.exe scripts\run_t1.py freeze            # хеши конфига и кода -> logs/freeze_T1.jsonl
..\.venv\Scripts\python.exe scripts\run_t1.py download-daily    # дневные свечи всех USDT-перпетуалов Binance (архив + REST)
..\.venv\Scripts\python.exe scripts\run_t1.py clean             # панели; множество символов для часовых данных
..\.venv\Scripts\python.exe scripts\run_t1.py download-hourly   # часовые свечи, марк-цена, фандинг
..\.venv\Scripts\python.exe scripts\run_t1.py instruments       # Bybit instruments-info (лоты, мин. номинал, плечо)
..\.venv\Scripts\python.exe scripts\run_t1.py clean             # ещё раз: с часовыми данными
..\.venv\Scripts\python.exe scripts\run_t1.py quality           # новый прогон; reports/data_quality_T1.md
..\.venv\Scripts\python.exe -m pytest -q
..\.venv\Scripts\python.exe scripts\run_t1.py freeze            # повторная заморозка кода перед первым P&L
..\.venv\Scripts\python.exe scripts\run_t1.py backtest-dev      # данные обрезаны до контроля
..\.venv\Scripts\python.exe scripts\run_t1.py open-holdout      # ОДИН раз
..\.venv\Scripts\python.exe scripts\run_t1.py backtest-holdout
..\.venv\Scripts\python.exe scripts\run_t1.py report  [--run runs\stageT1\<UTC>]
..\.venv\Scripts\python.exe scripts\run_t1.py verdict [--run runs\stageT1\<UTC>]
```

Без `--run` команды берут последний прогон. Каждая команда пишет строку в `logs/attempts.csv`, сетевые события — в `logs/events.jsonl`.

## Устройство

- `src/binance.py` — архив `data.binance.vision` (листинг S3, проверка размера, MD5 = ETag, `Content-Length`, `.CHECKSUM`), REST-хвост.
- `src/clean.py` — панели (торговый день/час = оборот > 0), причинная вселенная, обрезка данных для разработки.
- `src/signals.py` — сигнал 7/28/84 дн., EWMA σ и ковариация (центр масс 60), веса, зона без сделок.
- `src/costs.py` — комиссия, полуспред и импакт по снимку Stage 4, запасной вариант по децилю оборота.
- `src/backtest.py` — недельная симуляция T, D1–D4, B1–B2 на Binance или Bybit.
- `src/pipeline.py` — сводки, чувствительность, лесенки, Холм, критерии G1–G5; `src/quality.py` — отчёт качества.
- `src/protocol.py` — копия протокола V1: заморозка, одноразовое открытие контроля.

Сырые данные (`data/raw`) неизменяемы и в git не входят. Хеши файлов других этапов — `tests/data/other_stage_hashes.json`.
