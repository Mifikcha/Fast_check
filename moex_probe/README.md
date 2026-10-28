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
