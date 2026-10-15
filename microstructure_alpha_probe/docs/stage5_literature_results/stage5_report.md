# Stage 5 — проверка гипотез из литературы на архиве Bybit

Прогон `20261015T202130Z`. Конфиг `stage5_hypotheses.yaml` sha256 `a584fe54464069bf…`. Открытий отложенного периода: 1.

## Что проверялось и почему

- **H1 (утечка?)** — сигнал стакана Stage 2 не должен исчезать, если начинать цель через 250 мс (буфер задержки ≈ реальная задержка домашнего подключения).
- **H2 (OFI против OBI)** — Cont, Kukanov, Stoikov (2014); Kolm, Turiel, Westray (2023): поток заявок на лучших ценах (OFI) объясняет изменение цены лучше, чем мгновенный дисбаланс стакана (OBI).
- **H3 (горизонт)** — Kolm et al.: прогноз сильнее всего на горизонте ~2 изменений mid, а не на фиксированных секундах.
- **H4 (что делает актив предсказуемым)** — Kolm et al., Briola et al. (2025): число обновлений стакана на изменение цены, размер тика.
- **H5 (переносимость)** — Sirignano, Cont (2019): общая модель на нормированных признаках переносится на новые активы и периоды.
- **H6 (maker)** — пассивная заявка зарабатывает спред, но страдает от неблагоприятного отбора; уменьшает ли его сигнал.
- **H7 (поток за часы–сутки)** — Anastasopoulos et al. (2026): постоянная часть потока предсказывает доходность на дневных горизонтах.
- **H8 (лидерство площадок)** — Plazuelo et al. (2025): опережение между крупными биржами — десятки миллисекунд.

Протокол (Gu, Kelly, Xiu 2020): единица — день; среднее дневного rank IC (ранговая корреляция прогноза и будущего движения), t-статистика Ньюи–Уэста (учитывает автокорреляцию дней), доля дней с IC > 0; R² вне выборки против прогноза «ноль»; тест Диболда–Мариано (сравнение ошибок двух моделей по дням); поправка Холма на множественные проверки; признаки-пустышки. Основная ячейка решений: буфер 250 мс, горизонт 10s. Период разработки (dev) — июнь–август 2026, отложенный (holdout) — 1 сен – 4 окт 2026; дни — вт/чт/сб.

## H0. Данные архива

| period | symbol | days | excluded | update_ms | seq_gap_pct | coverage_min |
|---|---|---|---|---|---|---|
| dev | BTCUSDT | 39 | 0 | 100.000 | 0.000 | 100.000 |
| dev | ENAUSDT | 39 | 0 | 100.000 | 0.000 | 99.999 |
| dev | ETHUSDT | 39 | 0 | 100.000 | 0.000 | 99.999 |
| dev | NEARUSDT | 39 | 0 | 100.000 | 0.000 | 100.000 |
| dev | SKHYNIXUSDT | 39 | 2 | 100.000 | 0.000 | 87.796 |
| dev | SOXLUSDT | 39 | 0 | 100.000 | 0.000 | 100.000 |
| dev | UNIUSDT | 39 | 0 | 100.000 | 0.000 | 99.999 |
| dev | ZECUSDT | 39 | 0 | 100.000 | 0.000 | 99.999 |
| holdout | BTCUSDT | 15 | 0 | 100.000 | 0.000 | 100.000 |
| holdout | ENAUSDT | 15 | 0 | 100.000 | 0.000 | 99.999 |
| holdout | ETHUSDT | 15 | 0 | 100.000 | 0.000 | 99.999 |
| holdout | NEARUSDT | 15 | 0 | 100.000 | 0.000 | 100.000 |
| holdout | SKHYNIXUSDT | 15 | 0 | 100.000 | 0.000 | 100.000 |
| holdout | SOXLUSDT | 15 | 0 | 100.000 | 0.000 | 100.000 |
| holdout | UNIUSDT | 15 | 0 | 100.000 | 0.000 | 99.999 |
| holdout | ZECUSDT | 15 | 0 | 100.000 | 0.000 | 100.000 |

Шаг обновлений архива — около 100 мс (`orderbook.200`). Наша живая запись Stage 2 — `orderbook.50`, ~20 мс, поэтому архивный L1 грубее: события внутри 100 мс склеиваются, OFI по архиву занижает число событий, а буферы < 100 мс почти не отличаются от нулевого.

**Сверка с нашей записью (6–12 окт, BTCUSDT).** Совпадение mid на сетке 1 с с точностью до 1 тика: 0.9759 (со сдвигом на нашу задержку приёма: 0.9804; порог 0,999 → не пройдено). Сообщений в день: архив 860525, наша запись 2846166.

| сигнал | archive | stage2 | rel_diff | within_tolerance |
|---|---|---|---|---|
| obi_l1_10s | 0.238 | 0.238 | 0.001 | True |
| obi_l1_30s | 0.155 | 0.155 | 0.000 | True |
| obi_l5_10s | 0.236 | 0.236 | 0.001 | True |
| obi_l5_30s | 0.156 | 0.156 | 0.000 | True |

> ⚠ **Сверка mid не прошла порог 99,9%.** Архив — снимок раз в ~100 мс по времени биржи, наша запись — каждые ~30 мс по времени приёма. На границе секунды состояния расходятся на события последних ~100 мс, а mid BTC за это время нередко сдвигается больше чем на тик. Сдвиг на нашу задержку приёма почти не помогает, значит дело в частоте снимков, а не в часах. При этом дневные IC OBI совпадают в пределах 0,2%, так что статистические выводы по архиву переносимы, а поточечные — нет.

## H1. Не утечка ли сигнал OBI

| symbol | feature | period | 0 | 50 | 100 | 250 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|
| ALL | obi_l1 | dev | 0.149 | 0.142 | 0.139 | 0.126 | 0.113 | 0.095 |
| ALL | obi_l1 | holdout | 0.139 | 0.131 | 0.128 | 0.114 | 0.102 | 0.084 |
| ALL | obi_l5 | dev | 0.119 | 0.114 | 0.111 | 0.101 | 0.091 | 0.076 |
| ALL | obi_l5 | holdout | 0.112 | 0.105 | 0.103 | 0.092 | 0.082 | 0.068 |
| BTCUSDT | obi_l1 | dev | 0.213 | 0.200 | 0.200 | 0.182 | 0.169 | 0.146 |
| BTCUSDT | obi_l1 | holdout | 0.243 | 0.232 | 0.232 | 0.214 | 0.201 | 0.177 |
| BTCUSDT | obi_l5 | dev | 0.209 | 0.196 | 0.196 | 0.178 | 0.165 | 0.143 |
| BTCUSDT | obi_l5 | holdout | 0.240 | 0.229 | 0.229 | 0.211 | 0.198 | 0.175 |
| ENAUSDT | obi_l1 | dev | 0.149 | 0.146 | 0.140 | 0.129 | 0.114 | 0.095 |
| ENAUSDT | obi_l1 | holdout | 0.137 | 0.126 | 0.126 | 0.110 | 0.098 | 0.078 |
| ENAUSDT | obi_l5 | dev | 0.096 | 0.094 | 0.092 | 0.085 | 0.076 | 0.064 |
| ENAUSDT | obi_l5 | holdout | 0.120 | 0.112 | 0.112 | 0.098 | 0.087 | 0.069 |
| ETHUSDT | obi_l1 | dev | 0.158 | 0.151 | 0.142 | 0.126 | 0.108 | 0.086 |
| ETHUSDT | obi_l1 | holdout | 0.187 | 0.172 | 0.172 | 0.151 | 0.136 | 0.112 |
| ETHUSDT | obi_l5 | dev | 0.158 | 0.151 | 0.142 | 0.126 | 0.108 | 0.087 |
| ETHUSDT | obi_l5 | holdout | 0.187 | 0.172 | 0.172 | 0.151 | 0.137 | 0.113 |
| NEARUSDT | obi_l1 | dev | 0.162 | 0.156 | 0.153 | 0.142 | 0.129 | 0.111 |
| NEARUSDT | obi_l1 | holdout | 0.166 | 0.166 | 0.155 | 0.145 | 0.124 | 0.102 |
| NEARUSDT | obi_l5 | dev | 0.118 | 0.115 | 0.113 | 0.105 | 0.097 | 0.084 |
| NEARUSDT | obi_l5 | holdout | 0.083 | 0.083 | 0.078 | 0.073 | 0.062 | 0.050 |
| SKHYNIXUSDT | obi_l1 | dev | 0.059 | 0.057 | 0.054 | 0.049 | 0.043 | 0.038 |
| SKHYNIXUSDT | obi_l1 | holdout | 0.060 | 0.060 | 0.054 | 0.050 | 0.043 | 0.036 |
| SKHYNIXUSDT | obi_l5 | dev | 0.049 | 0.047 | 0.044 | 0.039 | 0.034 | 0.030 |
| SKHYNIXUSDT | obi_l5 | holdout | 0.033 | 0.033 | 0.028 | 0.024 | 0.019 | 0.016 |
| SOXLUSDT | obi_l1 | dev | 0.077 | 0.069 | 0.069 | 0.059 | 0.054 | 0.047 |
| SOXLUSDT | obi_l1 | holdout | 0.097 | 0.086 | 0.086 | 0.072 | 0.065 | 0.054 |
| SOXLUSDT | obi_l5 | dev | 0.052 | 0.048 | 0.048 | 0.041 | 0.038 | 0.033 |
| SOXLUSDT | obi_l5 | holdout | 0.060 | 0.053 | 0.053 | 0.045 | 0.041 | 0.035 |
| UNIUSDT | obi_l1 | dev | 0.210 | 0.200 | 0.200 | 0.182 | 0.168 | 0.142 |
| UNIUSDT | obi_l1 | holdout | 0.118 | 0.108 | 0.108 | 0.093 | 0.082 | 0.063 |
| UNIUSDT | obi_l5 | dev | 0.110 | 0.105 | 0.105 | 0.096 | 0.088 | 0.076 |
| UNIUSDT | obi_l5 | holdout | 0.073 | 0.067 | 0.067 | 0.058 | 0.051 | 0.040 |
| ZECUSDT | obi_l1 | dev | 0.161 | 0.157 | 0.149 | 0.136 | 0.119 | 0.098 |
| ZECUSDT | obi_l1 | holdout | 0.107 | 0.094 | 0.094 | 0.077 | 0.064 | 0.046 |
| ZECUSDT | obi_l5 | dev | 0.159 | 0.155 | 0.147 | 0.134 | 0.117 | 0.096 |
| ZECUSDT | obi_l5 | holdout | 0.102 | 0.090 | 0.090 | 0.074 | 0.062 | 0.046 |

- dev: BTCUSDT obi_l1: IC 0.182, отношение 0.85, доля дней > 0 1.00; BTCUSDT obi_l5: IC 0.178, отношение 0.85, доля дней > 0 1.00 → **проходит**
- holdout: BTCUSDT obi_l1: IC 0.214, отношение 0.88, доля дней > 0 1.00; BTCUSDT obi_l5: IC 0.211, отношение 0.88, доля дней > 0 1.00 → **проходит**

## H2. OFI против OBI

Базовый OBI по символу (лучший уровень на dev): `{"BTCUSDT": "obi_l1", "ENAUSDT": "obi_l1", "ETHUSDT": "obi_l5", "NEARUSDT": "obi_l1", "SKHYNIXUSDT": "obi_l1", "SOXLUSDT": "obi_l1", "UNIUSDT": "obi_l1", "ZECUSDT": "obi_l1"}`. Лучший OFI-вариант (dev): **ofi_l1_w1_orth**; значим после Холма: нет. Самый высокий средний IC: `ofi_l1_w5_orth`.

| variant | mean_ic_variant | mean_ic_baseline | diff_mean | diff_t | diff_p_holm | diff_share_pos |
|---|---|---|---|---|---|---|
| ofi_l1_w1_orth | 0.056 | 0.126 | -0.070 | -7.799 | 0.000 | 0.000 |
| ofi_l5_w1_orth | 0.052 | 0.126 | -0.074 | -7.897 | 0.000 | 0.000 |
| ofi_l10_w1_orth | 0.049 | 0.126 | -0.077 | -8.118 | 0.000 | 0.000 |
| ofi_l1_w1_raw | 0.053 | 0.126 | -0.073 | -8.396 | 0.000 | 0.000 |
| ofi_l1_w1_dn | 0.053 | 0.126 | -0.073 | -8.420 | 0.000 | 0.000 |
| ofi_l5_w1_dn | 0.049 | 0.126 | -0.077 | -8.520 | 0.000 | 0.000 |
| ofi_l5_w1_raw | 0.049 | 0.126 | -0.077 | -8.532 | 0.000 | 0.000 |
| ofi_l10_w1_dn | 0.046 | 0.126 | -0.080 | -8.645 | 0.000 | 0.000 |
| ofi_l10_w1_raw | 0.046 | 0.126 | -0.080 | -8.665 | 0.000 | 0.000 |
| ofi_l1_w5_orth | 0.068 | 0.126 | -0.058 | -10.191 | 0.000 | 0.000 |

Holdout, лучший вариант: | variant | mean_ic_variant | mean_ic_baseline | diff_mean | diff_t | diff_share_pos |
|---|---|---|---|---|---|
| ofi_l1_w1_orth | 0.051 | 0.114 | -0.063 | -13.357 | 0.000 |

Модели (rolling 4/1/1 недели, Huber-Ridge и GBM с функцией потерь Хьюбера, среднее по символам):

| period | set | model | ic_mean | ic_t | ic_share_pos | r2_oos |
|---|---|---|---|---|---|---|
| dev | both | gbm | 0.1464 | 14.3413 | 1.0000 | 0.0090 |
| dev | both | ridge | 0.1419 | 14.1755 | 1.0000 | 0.0067 |
| dev | obi | gbm | 0.1416 | 14.0384 | 1.0000 | 0.0075 |
| dev | obi | ridge | 0.1424 | 14.3424 | 1.0000 | 0.0069 |
| dev | ofi | gbm | 0.1050 | 12.5343 | 1.0000 | 0.0049 |
| dev | ofi | ridge | 0.0658 | 8.7782 | 1.0000 | -0.0002 |
| holdout | both | gbm | 0.1187 | 18.9122 | 1.0000 | 0.0053 |
| holdout | both | ridge | 0.1099 | 18.6223 | 1.0000 | 0.0037 |
| holdout | obi | gbm | 0.1147 | 18.9991 | 1.0000 | 0.0044 |
| holdout | obi | ridge | 0.1146 | 19.2439 | 1.0000 | 0.0038 |
| holdout | ofi | gbm | 0.0831 | 21.0014 | 1.0000 | 0.0026 |
| holdout | ofi | ridge | 0.0516 | 16.1700 | 1.0000 | -0.0000 |

Диболд–Мариано (> 0 — первая модель точнее): | period | set | model | dm_mean | dm_t |
|---|---|---|---|---|
| dev | both_vs_obi | ridge | -0.00051 | -1.19620 |
| dev | ofi_vs_obi | ridge | -0.02036 | -7.98290 |
| dev | both_vs_ofi | ridge | 0.01986 | 8.18136 |
| dev | both_vs_obi | gbm | 0.00427 | 7.18129 |
| dev | ofi_vs_obi | gbm | -0.00753 | -7.05446 |
| dev | both_vs_ofi | gbm | 0.01179 | 7.54393 |
| holdout | both_vs_obi | ridge | -0.00035 | -8.50009 |
| holdout | ofi_vs_obi | ridge | -0.01289 | -9.14002 |
| holdout | both_vs_ofi | ridge | 0.01253 | 8.94645 |
| holdout | both_vs_obi | gbm | 0.00319 | 13.16445 |
| holdout | ofi_vs_obi | gbm | -0.00609 | -9.82325 |
| holdout | both_vs_ofi | gbm | 0.00928 | 12.34321 |

Признаки-пустышки (5 случайных рядов в наборе «оба»): их суммарная доля важности gbm 0.025, ridge 0.035 при пороге 0.05 → флага нет. Важность одной пустышки относительно среднего настоящего признака: gbm 0.16, ridge 0.22 (1 — пустышка неотличима от настоящих).

## H3. IC от горизонта

dev: | symbol | role | kind | peak_horizon | median_seconds_for_events |
|---|---|---|---|---|
| BTCUSDT | baseline_obi | events | 1ev | 3.1 |
| BTCUSDT | baseline_obi | seconds | 1s | — |
| BTCUSDT | best_ofi | events | 1ev | 3.1 |
| BTCUSDT | best_ofi | seconds | 1s | — |
| ENAUSDT | baseline_obi | events | 1ev | 2.7 |
| ENAUSDT | baseline_obi | seconds | 1s | — |
| ENAUSDT | best_ofi | events | 1ev | 2.7 |
| ENAUSDT | best_ofi | seconds | 1s | — |
| ETHUSDT | baseline_obi | events | 1ev | 1.5 |
| ETHUSDT | baseline_obi | seconds | 1s | — |
| ETHUSDT | best_ofi | events | 1ev | 1.5 |
| ETHUSDT | best_ofi | seconds | 1s | — |
| NEARUSDT | baseline_obi | events | 1ev | 2.9 |
| NEARUSDT | baseline_obi | seconds | 5s | — |
| NEARUSDT | best_ofi | events | 1ev | 2.9 |
| NEARUSDT | best_ofi | seconds | 1s | — |
| SKHYNIXUSDT | baseline_obi | events | 1ev | 0.5 |
| SKHYNIXUSDT | baseline_obi | seconds | 5s | — |
| SKHYNIXUSDT | best_ofi | events | 1ev | 0.5 |
| SKHYNIXUSDT | best_ofi | seconds | 1s | — |
| SOXLUSDT | baseline_obi | events | 1ev | 0.5 |
| SOXLUSDT | baseline_obi | seconds | 5s | — |
| SOXLUSDT | best_ofi | events | 2ev | 1.1 |
| SOXLUSDT | best_ofi | seconds | 5s | — |
| UNIUSDT | baseline_obi | events | 1ev | 5.8 |
| UNIUSDT | baseline_obi | seconds | 5s | — |
| UNIUSDT | best_ofi | events | 1ev | 5.8 |
| UNIUSDT | best_ofi | seconds | 5s | — |
| ZECUSDT | baseline_obi | events | 1ev | 1.9 |
| ZECUSDT | baseline_obi | seconds | 1s | — |
| ZECUSDT | best_ofi | events | 1ev | 1.9 |
| ZECUSDT | best_ofi | seconds | 1s | — |

holdout: | symbol | role | kind | peak_horizon | median_seconds_for_events |
|---|---|---|---|---|
| BTCUSDT | baseline_obi | events | 1ev | 2.7 |
| BTCUSDT | baseline_obi | seconds | 5s | — |
| BTCUSDT | best_ofi | events | 1ev | 2.7 |
| BTCUSDT | best_ofi | seconds | 1s | — |
| ENAUSDT | baseline_obi | events | 1ev | 1.1 |
| ENAUSDT | baseline_obi | seconds | 1s | — |
| ENAUSDT | best_ofi | events | 1ev | 1.1 |
| ENAUSDT | best_ofi | seconds | 1s | — |
| ETHUSDT | baseline_obi | events | 1ev | 1.8 |
| ETHUSDT | baseline_obi | seconds | 1s | — |
| ETHUSDT | best_ofi | events | 1ev | 1.8 |
| ETHUSDT | best_ofi | seconds | 1s | — |
| NEARUSDT | baseline_obi | events | 1ev | 3.2 |
| NEARUSDT | baseline_obi | seconds | 1s | — |
| NEARUSDT | best_ofi | events | 1ev | 3.2 |
| NEARUSDT | best_ofi | seconds | 1s | — |
| SKHYNIXUSDT | baseline_obi | events | 1ev | 0.4 |
| SKHYNIXUSDT | baseline_obi | seconds | 5s | — |
| SKHYNIXUSDT | best_ofi | events | 1ev | 0.4 |
| SKHYNIXUSDT | best_ofi | seconds | 1s | — |
| SOXLUSDT | baseline_obi | events | 1ev | 0.8 |
| SOXLUSDT | baseline_obi | seconds | 5s | — |
| SOXLUSDT | best_ofi | events | 1ev | 0.8 |
| SOXLUSDT | best_ofi | seconds | 1s | — |
| UNIUSDT | baseline_obi | events | 1ev | 1.5 |
| UNIUSDT | baseline_obi | seconds | 1s | — |
| UNIUSDT | best_ofi | events | 1ev | 1.5 |
| UNIUSDT | best_ofi | seconds | 1s | — |
| ZECUSDT | baseline_obi | events | 1ev | 0.9 |
| ZECUSDT | baseline_obi | seconds | 1s | — |
| ZECUSDT | best_ofi | events | 1ev | 0.9 |
| ZECUSDT | best_ofi | seconds | 1s | — |

В Stage 2 горизонт был 30 с. Пик в событиях переводится в секунды медианой времени до k-го изменения mid.

## H4. Что делает актив предсказуемым (описательно)

| period | driver | rho_by_symbol | n_symbols | rho_by_symbol_day | p_by_symbol_day | rho_within_symbol_mean |
|---|---|---|---|---|---|---|
| dev | updates_per_mid_change | 0.548 | 8 | 0.843 | 0.000 | 0.839 |
| dev | spread_ticks_median | -0.476 | 8 | -0.458 | 0.000 | -0.255 |
| dev | l1_over_trade_size | 0.952 | 8 | 0.685 | 0.000 | 0.520 |
| dev | rv_daily_bps | -0.619 | 8 | -0.772 | 0.000 | -0.833 |
| holdout | updates_per_mid_change | 0.667 | 8 | 0.769 | 0.000 | 0.813 |
| holdout | spread_ticks_median | 0.119 | 8 | 0.279 | 0.002 | -0.286 |
| holdout | l1_over_trade_size | 0.881 | 8 | 0.741 | 0.000 | 0.213 |
| holdout | rv_daily_bps | -0.357 | 8 | -0.529 | 0.000 | -0.832 |

| period | symbol | updates_per_mid_change | spread_ticks_median | l1_over_trade_size | rv_daily_bps | ic |
|---|---|---|---|---|---|---|
| dev | BTCUSDT | 37.291 | 1.000 | 106.682 | 174.622 | 0.178 |
| dev | ENAUSDT | 24.069 | 1.000 | 6.709 | 566.774 | 0.085 |
| dev | ETHUSDT | 23.612 | 1.000 | 76.502 | 239.672 | 0.126 |
| dev | NEARUSDT | 46.882 | 0.308 | 10.991 | 497.800 | 0.105 |
| dev | SKHYNIXUSDT | 4.127 | 18.784 | 3.268 | 510.854 | 0.039 |
| dev | SOXLUSDT | 8.786 | 2.641 | 4.115 | 765.700 | 0.041 |
| dev | UNIUSDT | 35.371 | 1.000 | 11.627 | 456.847 | 0.096 |
| dev | ZECUSDT | 19.734 | 1.000 | 12.289 | 536.090 | 0.134 |
| holdout | BTCUSDT | 44.334 | 1.000 | 101.749 | 150.645 | 0.211 |
| holdout | ENAUSDT | 12.819 | 1.000 | 6.485 | 627.389 | 0.098 |
| holdout | ETHUSDT | 25.392 | 1.000 | 81.131 | 208.508 | 0.151 |
| holdout | NEARUSDT | 35.234 | 1.000 | 16.881 | 716.775 | 0.073 |
| holdout | SKHYNIXUSDT | 5.320 | 2.667 | 2.676 | 264.171 | 0.024 |
| holdout | SOXLUSDT | 11.472 | 1.000 | 5.994 | 447.807 | 0.045 |
| holdout | UNIUSDT | 15.833 | 1.000 | 5.728 | 629.438 | 0.058 |
| holdout | ZECUSDT | 9.358 | 1.000 | 7.026 | 556.572 | 0.074 |

По символам n ≤ 8 — это описание, а не проверка.

## H5. Переносимость

| period | scheme | model | ic_mean | ic_t | ic_share_pos | r2_oos |
|---|---|---|---|---|---|---|
| dev | loso | gbm | 0.1391 | 11.4719 | 1.0000 | 0.0088 |
| dev | loso | ridge | 0.1354 | 11.4210 | 1.0000 | 0.0064 |
| dev | own | gbm | 0.1464 | 14.3413 | 1.0000 | 0.0090 |
| dev | own | ridge | 0.1419 | 14.1755 | 1.0000 | 0.0067 |
| holdout | loso | gbm | 0.1189 | 18.6742 | 1.0000 | 0.0053 |
| holdout | loso | ridge | 0.1156 | 18.2180 | 1.0000 | 0.0040 |
| holdout | own | gbm | 0.1187 | 18.9122 | 1.0000 | 0.0053 |
| holdout | own | ridge | 0.1099 | 18.6223 | 1.0000 | 0.0037 |

- dev: IC общей модели / собственной = 0.95, доля дней > 0 = 1.00 → **переносится**
- holdout: IC общей модели / собственной = 1.05, доля дней > 0 = 1.00 → **переносится**

Во времени (все символы): | period | feature | trend_rho | trend_p | half1_ic | half2_ic | halves_t |
|---|---|---|---|---|---|---|
| dev | obi_l5 | 0.714 | 0.006 | 0.077 | 0.123 | -4.368 |
| dev | ofi_l1_w1_orth | 0.698 | 0.008 | 0.047 | 0.063 | -4.560 |
| holdout | obi_l5 | -0.500 | 0.391 | 0.096 | 0.088 | 0.503 |
| holdout | ofi_l1_w1_orth | -0.600 | 0.285 | 0.054 | 0.049 | 0.785 |

## H6. Maker: оценка сверху и неблагоприятный отбор

**Это симуляция, а не сделки.** Реальная вероятность исполнения и место в очереди проверяются только вживую.

| period | kind | fill_rule | orders | fill_rate | markout_1s_vs_price_bps | markout_10s_vs_price_bps | markout_60s_vs_price_bps | markout_60s_vs_mid_bps | net_maker_maker_bps | net_maker_taker_bps | net_maker_maker_daily_t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | random | cons | 554820 | 0.82 | -1.86 | -1.94 | -1.92 | -2.10 | -5.92 | -9.76 | -149.56 |
| dev | random | soft | 554820 | 0.83 | -1.71 | -1.79 | -1.77 | -2.05 | -5.77 | -9.61 | -162.82 |
| dev | signal | cons | 554820 | 0.79 | -1.84 | -1.93 | -2.00 | -2.31 | -6.00 | -9.84 | -130.82 |
| dev | signal | soft | 554820 | 0.79 | -1.73 | -1.82 | -1.89 | -2.28 | -5.89 | -9.73 | -142.66 |
| holdout | random | cons | 277079 | 0.84 | -1.76 | -1.89 | -1.89 | -2.18 | -5.89 | -9.64 | -201.78 |
| holdout | random | soft | 277079 | 0.85 | -1.60 | -1.73 | -1.72 | -2.10 | -5.72 | -9.47 | -185.17 |
| holdout | signal | cons | 277079 | 0.81 | -1.77 | -1.88 | -1.86 | -2.28 | -5.86 | -9.62 | -232.85 |
| holdout | signal | soft | 277079 | 0.82 | -1.64 | -1.75 | -1.73 | -2.21 | -5.73 | -9.49 | -283.31 |

maker–maker: выход по mid через 60 с минус 4 б.п. (оптимистично: выход пассивный и всегда исполнен). maker–taker: выход по лучшей встречной цене минус 7,5 б.п.

## H7. Поток агрессоров на горизонтах 1 ч – 1 сутки

| sample | period | version | n_periods | mean_symbols | fm_slope_t | long_short_mean_bps | long_short_t | long_excess_mean_bps | long_excess_t | long_excess_turnover | long_excess_breakeven_bps_rt | long_only_breakeven_bps_rt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | 1h | raw | 13144 | 55.79 | -0.18 | -0.62 | -1.95 | -0.38 | -1.92 | 0.78 | -0.49 | -0.45 |
| dev | 1h | orth | 13144 | 55.79 | -0.18 | 0.07 | 0.23 | 0.06 | 0.34 | 0.76 | 0.08 | 0.12 |
| dev | 4h | raw | 3293 | 55.66 | -0.95 | -1.03 | -0.81 | -0.29 | -0.35 | 0.78 | -0.37 | -0.05 |
| dev | 4h | orth | 3293 | 55.66 | -0.95 | -1.49 | -1.16 | -0.11 | -0.14 | 0.77 | -0.14 | 0.18 |
| dev | 1d | raw | 548 | 54.91 | -0.06 | 4.96 | 0.73 | 0.85 | 0.18 | 0.76 | 1.11 | 2.97 |
| dev | 1d | orth | 548 | 54.91 | -0.06 | -7.01 | -0.92 | -1.80 | -0.38 | 0.76 | -2.36 | -0.51 |
| holdout | 1h | raw | 6551 | 72.95 | -0.32 | -1.18 | -2.81 | -0.50 | -1.88 | 0.77 | -0.65 | 0.26 |
| holdout | 1h | orth | 6551 | 72.95 | -0.32 | 0.29 | 0.62 | 0.39 | 1.48 | 0.76 | 0.52 | 1.43 |
| holdout | 4h | raw | 1637 | 72.76 | 0.81 | 0.37 | 0.22 | 1.89 | 1.76 | 0.77 | 2.45 | 5.85 |
| holdout | 4h | orth | 1637 | 72.76 | 0.81 | 1.62 | 0.94 | 1.81 | 1.70 | 0.76 | 2.39 | 5.82 |
| holdout | 1d | raw | 272 | 71.27 | 1.66 | 17.13 | 1.69 | 11.64 | 1.80 | 0.77 | 15.22 | 31.42 |
| holdout | 1d | orth | 272 | 71.27 | 1.66 | 14.42 | 1.50 | 10.84 | 1.76 | 0.76 | 14.18 | 30.39 |

Описательно: ранговая корреляция часового потока Bybit (тики) и Binance (klines): BTCUSDT 0.60 (n=1248), ETHUSDT 0.60 (n=1248).

## H8. Лидерство площадок (BTCUSDT, сделки)

- dev: максимум корреляции Хаяши–Ёсиды при лаге 50 мс (> 0 — Binance раньше), ρ = 0.263, LLR = 1.03; частичный IC потока Binance сверх OFI Bybit = 0.0342 (t = 6.81).
- holdout: максимум корреляции Хаяши–Ёсиды при лаге 50 мс (> 0 — Binance раньше), ρ = 0.323, LLR = 1.36; частичный IC потока Binance сверх OFI Bybit = 0.0407 (t = 11.35).

Часы бирж не синхронизированы: лаги меньше ~20 мс неразличимы.

## Поправка Холма по H1–H8

| period | hypothesis | p_one_sided | p_holm |
|---|---|---|---|
| dev | h1 | 0.0000 | 0.0000 |
| dev | h2 | 1.0000 | 1.0000 |
| dev | h5 | 0.0000 | 0.0000 |
| dev | h6 | 1.0000 | 1.0000 |
| dev | h7 | 0.4299 | 1.0000 |
| dev | h8 | 0.0000 | 0.0000 |
| holdout | h1 | 0.0000 | 0.0000 |
| holdout | h2 | 1.0000 | 1.0000 |
| holdout | h5 | 0.0000 | 0.0000 |
| holdout | h6 | 1.0000 | 1.0000 |
| holdout | h7 | 0.0356 | 0.1068 |
| holdout | h8 | 0.0000 | 0.0000 |

## Что изменилось относительно Stage 2–4

- Сигнал Stage 2 проверен на 3 месяцах архива и 8 символах, а не на 7 днях BTC; добавлен буфер задержки.
- Вместо одного OBI — OFI-семейство, событийные горизонты, переносимость между активами, maker-симуляция.
- Длинные горизонты (Stage 3–4: нужно p* ≥ 60% при taker) проверены на потоке агрессоров по ~80 монетам за 27 месяцев.

## Оговорки

- **Архив против живого потока:** архив — `orderbook.200` каждые ~100 мс по времени биржи; живой L1 точнее. Буферы 0–100 мс по архиву плохо различимы. Дни — выборка вт/чт/сб (бюджет диска), не все дни.
- **Maker — симуляция:** исполнение по сделке «строго дальше цены» консервативно, но очередь, отмены и скрытые RPI-заявки не моделируются.
- **Survivorship (H7):** вселенная — текущие 80 перпетуалов Stage 4; делистинги не включены. Цена — последняя сделка (close), не mid. Поток и цены — Binance, а не Bybit (тики Bybit за 27 месяцев ≈ 0,5 TB).
- **Множественные проверки:** 27 OFI-вариантов — Холм внутри H2; основные тесты H1–H8 — Холм отдельно в dev и holdout. Финалисты Stage 4 отобраны по прошлому периоду — ожидается регрессия к среднему.
- **Forward-данные после 13 окт 2026 не анализировались.**

Графики: `plot_1_ic_vs_latency_buffer.png`, `plot_2_ic_vs_horizon.png`, `plot_3_ofi_minus_obi_daily.png`, `plot_4_weekly_ic.png`, `plot_5_maker_markout.png`, `plot_6_h7_flow_quintiles.png`.

## Таблица решений

| Гипотеза | Метрика | Порог | dev | holdout | Итог | Что делаем дальше |
|---|---|---|---|---|---|---|
| H1 | IC OBI L1/L5 BTC, 10s, буфер 250 мс | ≥ 0.5×IC(0) и > 0 в ≥ 80% дней | да | да | **прошла** | сигнал Stage 2 не утечка; короткий трек продолжаем |
| H2 | ΔIC (лучший OFI − OBI) по дням | dev: > 0 и значимо по Холму; holdout: t > 2.0 | нет | нет | не прошла | остаёмся на OBI |
| H3 | пик IC по горизонту | описательно | см. H3 | см. H3 | описательно | горизонт следующих этапов — по пику в событиях |
| H4 | ρ(характеристика, IC) | описательно | см. H4 | см. H4 | описательно | критерий скрининга: обновлений на изменение mid (если ρ > 0) |
| H5 | IC общей модели на исключённом символе | ≥ 0.7×IC своей и > 0 в ≥ 70% дней | да | да | **прошла** | общая модель — основа проверки переносимости |
| H6 | maker–maker на сделку, консервативное исполнение | > 0 и t > 2 | нет | нет | не прошла | maker-трек закрываем |
| H7 | безубыточная комиссия, только лонг, 1d | ≥ 2.0× taker за круг (22 б.п.) | нет | нет | не прошла | трек не открываем |
| H8 | частичный IC потока Binance сверх OFI Bybit | > 0 и t > 2 | да | да | **прошла** | включать данные Binance |
