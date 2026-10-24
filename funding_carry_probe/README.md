# Stage F1 — фандинг: восстановление истории и потолок carry

Отдельный проект-ветка исследования `microstructure_alpha_probe` (стакан). Код, данные, конфиг и журналы — только здесь;
файлы Stage 1–5 не меняются, из них читается лишь список 80 символов Stage 4
(`../microstructure_alpha_probe/runs/screening/20261015T140624Z/universe.csv`).

Итог: [`VERDICT.md`](VERDICT.md). Отчёты: `reports/`. Задание и правила — в описании Stage F1 (заморожено в `configs/stageF1_frozen.yaml`).

## Запуск (из этой папки, Python общего `.venv` репозитория)

```
python scripts/run_f1.py freeze          # один раз: хеш конфига -> logs/frozen_hash.txt
python scripts/run_f1.py download        # публичный REST Bybit, возобновляемо (готовые файлы пропускаются)
python scripts/run_f1.py clean           # parquet, interval_history, reports/data_quality.md
python scripts/run_f1.py reconstruct     # шаг 3 и гейт (только разработка)
python scripts/run_f1.py ceiling_dev     # шаг 4 на разработке, выбор и заморозка правила C
python scripts/run_f1.py predict_dev     # шаг 5 на разработке (только если гейт пройден)
python scripts/run_f1.py open_holdout    # ОДИН раз: logs/holdout_opened.log
python scripts/run_f1.py holdout         # правило C (и справочно A, B) на контроле
python scripts/run_f1.py predict_holdout # шаг 5 на контроле (если гейт пройден)
python scripts/run_f1.py verdict         # reports/ceiling.md и VERDICT.md
python -m pytest -q tests                # причинность, оракул против перебора, издержки
```

Сырые ответы API (`data/raw/`, ~3 ГБ) и parquet (`data/clean/`) в git не входят.
