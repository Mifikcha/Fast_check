# moex_probe — Stage M1: пилот на срочном рынке MOEX

Описательный скрининг: издержки MOEX против Bybit, потолок движения (H-M1), сигнал стакана (H-M2, один бесплатный
день ордерлога), кэрри вечных и квартальных фьючерсов против RUSFAR (H-M3). Ордеров нет; отложенный период
(с 2026-08-01) не читается.

```
cd moex_probe
..\.venv\Scripts\python.exe scripts\run_m1.py check-sources   # docs/source_check.md, правило добавления
..\.venv\Scripts\python.exe scripts\run_m1.py freeze --reason "..."
..\.venv\Scripts\python.exe scripts\run_m1.py fetch           # ISS / ЦБ / FRED, ~2 ч, докачка без перезаписи
..\.venv\Scripts\python.exe scripts\run_m1.py quality         # reports/data_quality_M1.md
..\.venv\Scripts\python.exe scripts\run_m1.py run             # runs/stageM1/<UTC>/
..\.venv\Scripts\python.exe -m pytest -q
```

- Конфиг: `configs/stageM1_frozen.yaml`; журнал заморозок `logs/freeze_M1.jsonl`, попыток `logs/attempts.csv`.
- `certs/` — корневой сертификат Минцифры (gu-st.ru), только для ftp/fs.moex.com в этом процессе.
- Бесплатный ордерлог 01.10.2024 (тип B) — `data/raw/orderlog_sample/` (с URL, временем и sha256).
- Функции p*, фаз и IC импортируются из `microstructure_alpha_probe/src` (только чтение).
- Итог: `reports/VERDICT_M1.md`.
- Дополнение M1 (28.10.2026): брокер Финам, дивидендная поправка вечных — `run_m1.py fetch-div`, затем `run`; ручные даты дивидендов SBER/GAZP — `configs/dividends_manual.csv`.

## Stage M2 — внутридневной сигнал 15–60 мин

```
..\.venv\Scripts\python.exe scripts\run_m2.py freeze --reason "..."
..\.venv\Scripts\python.exe scripts\run_m2.py dev                                # runs/stageM2/<UTC>/ (разработка)
..\.venv\Scripts\python.exe scripts\run_m2.py s1-threshold --dev-run <UTC>       # вторичный вариант S1
..\.venv\Scripts\python.exe scripts\run_m2.py open-holdout --dev-run <UTC>       # один раз и только при кандидате
```

- Конфиг: `configs/stageM2_frozen.yaml`; журналы `logs/freeze_M2.jsonl`, `logs/pnl_started_M2.json`; план `docs/stageM2_plan.md`.
- Итог: `reports/VERDICT_M2.md` — NO-GO, кандидатов нет, контроль не открывался.
