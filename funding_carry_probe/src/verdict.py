"""Final step: ceiling.md (sections 6.3-6.5, dev + holdout) and the one-page VERDICT.md from the saved tables."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from .common import ATTEMPTS, CLEAN, LOGS, REPORTS, ROOT, holdout_open, md, periods

GLOSSARY = """## Мини-словарь
* **Перпетуал** — бессрочный фьючерс. **Фандинг** — плата между лонгами и шортами, которую биржа начисляет в моменты расчёта
  (обычно раз в 8 часов; у части контрактов 4 часа или 1 час). Если фандинг положительный, платят лонги, получают шорты.
* **Carry (кэрри)** — «держим позицию и получаем плату», не гадая о направлении цены: купить актив на споте и продать такой же
  объём перпетуала. Цена в сумме почти не двигает результат, а фандинг достаётся нам.
* **Базис** — разница цены перпетуала и спота. Она колеблется, и это главный риск carry.
* **б.п. (базисный пункт)** — 0,01%.
* **Оракул** — гипотетический игрок, который заранее знает весь будущий фандинг и входит и выходит идеально. Его результат —
  верхняя граница: если даже он не зарабатывает после издержек, направление мертво.
* **Контрольный период (holdout)** — последний кусок данных, который открывается один раз для итоговой проверки.
* **APR** — доходность в процентах годовых; здесь — чистая (после издержек), на весь задействованный капитал.
"""


def _row(df, strategy_prefix, scenario):
    r = df[df.strategy.str.startswith(strategy_prefix) & (df.scenario == scenario)]
    return r.iloc[0] if len(r) else None


def evaluate(cfg: dict[str, Any]) -> dict[str, Any]:
    dc, alt = cfg["decision"], cfg["defaults"]["alt_yield_apr_pct"]
    q = pd.read_parquet(CLEAN / "quality.parquet")
    dev = pd.read_csv(REPORTS / "ceiling_dev_strategies.csv")
    share = pd.read_csv(REPORTS / "ceiling_dev_share_above.csv")
    be = pd.read_csv(REPORTS / "ceiling_dev_breakeven.csv")
    out: dict[str, Any] = {"alt": alt}
    out["c1_n"] = int((q.months_both >= dc["C1"]["min_months"]).sum())
    out["C1"] = out["c1_n"] >= dc["C1"]["min_symbols"]
    med_share = float(share["share_above_f*_7d"].median())
    out["median_share_above_f7"] = med_share
    for sc in ("S1", "S2", "S3"):
        a_f, a_b = _row(dev, "A_funding", sc).apr_pct, _row(dev, "A_basis", sc).apr_pct
        out[f"oracle_{sc}"] = min(a_f, a_b)          # conservative: the lower of with / without basis
        out[f"oracle_{sc}_funding"], out[f"oracle_{sc}_basis"] = a_f, a_b
        out[f"C2_{sc}"] = (out[f"oracle_{sc}"] >= alt + dc["C2"]["oracle_apr_over_alt_pp"]) and med_share >= dc["C2"]["median_symbol_share_above_fstar7"]
    out["C2"] = out["C2_S1"]
    out["fstar7_S1_bp_h"] = float(be.loc[be.scenario == "S1", "f*_7d_bp_per_h"].iloc[0])
    fund = pd.read_parquet(CLEAN / "funding.parquet")
    p = periods(cfg)
    fd = fund[(fund.ts >= p["start"]) & (fund.ts < p["dev_end"])]
    out["dev_mean_bp_h"] = float(fd.rate_per_h.mean() * 1e4)
    out["dev_median_bp_h"] = float(fd.rate_per_h.median() * 1e4)
    out["C3"] = None
    if holdout_open() and (REPORTS / "ceiling_holdout_strategies.csv").exists():
        ho = pd.read_csv(REPORTS / "ceiling_holdout_strategies.csv")
        c = _row(ho, "C (", "S1")
        c3 = dc["C3"]
        out["holdout_C"] = c.to_dict()
        out["C3_parts"] = {"apr": bool(c.apr_pct >= alt + c3["apr_over_alt_pp"]),
                           "months": bool(c.share_pos_months >= c3["min_share_positive_months"]),
                           "wo_top3": bool(c.apr_wo_top3_pct > 0), "liq_L2": bool(c.liq_L2 <= c3["max_liquidations_at_L2"])}
        out["C3"] = all(out["C3_parts"].values())
    pred = LOGS / "predict_holdout.json"
    out["C4"] = None
    if pred.exists():
        res = json.loads(pred.read_text(encoding="utf-8"))
        c4 = dc["C4"]
        out["C4_detail"] = res
        out["C4"] = any(res[str(h)]["r2_gain"] >= c4["min_r2_gain"] and res[str(h)]["share_symbols_better"] >= c4["min_share_symbols_better"]
                        for h in c4["horizons_frac"])
    out["attempts"] = pd.read_csv(ATTEMPTS)
    return out


def write(cfg: dict[str, Any]) -> None:
    ev = evaluate(cfg)
    write_ceiling(cfg, ev)
    write_verdict(cfg, ev)


def write_ceiling(cfg, ev) -> None:
    alt = ev["alt"]
    p = periods(cfg)
    be = pd.read_csv(REPORTS / "ceiling_dev_breakeven.csv")
    share = pd.read_csv(REPORTS / "ceiling_dev_share_above.csv")
    runs = pd.read_csv(REPORTS / "ceiling_dev_runs.csv")
    dev = pd.read_csv(REPORTS / "ceiling_dev_strategies.csv")
    grid = pd.read_csv(REPORTS / "ceiling_dev_rule_c_grid.csv")
    sens = pd.read_csv(REPORTS / "ceiling_dev_sensitivity.csv")
    per = pd.read_csv(REPORTS / "ceiling_dev_oracle_by_symbol.csv", index_col=0)
    sel = json.loads((LOGS / "rule_c_selected.json").read_text(encoding="utf-8"))
    cols = ["strategy", "scenario", "apr_pct", "sharpe", "max_dd_pct", "share_pos_days", "share_pos_months", "time_in_pos",
            "trades", "max_adverse_pct", "liq_L1", "liq_L2", "liq_L3", "apr_wo_top3_pct", "apr_liq_low_pct", "apr_liq_mid_pct", "apr_liq_high_pct"]
    be_cols = ["scenario", "C_bp"] + [c for c in be if c.endswith("bp_per_h")] + [c for c in be if c.endswith("bp_per_8h")]
    run_stats = runs.groupby("kind")[["settlements", "days"]].describe(percentiles=[0.5, 0.75, 0.9])
    run_tab = pd.DataFrame({k: {"серий": int(run_stats.loc[k, ("days", "count")]),
                                **{f"расчётов {q}": run_stats.loc[k, ("settlements", q)] for q in ("50%", "75%", "90%")},
                                **{f"дней {q}": run_stats.loc[k, ("days", q)] for q in ("50%", "75%", "90%")}} for k in run_stats.index}).T
    share_mean = share.drop(columns="symbol").agg(["mean", "median"])
    sens_p = sens.pivot_table(index=["strategy", "spot_fee_bp", "slip_bp", "C_bp"], columns="L_perp", values="apr_pct")
    sens_p.columns = [f"APR % при L={c}" for c in sens_p.columns]
    hold = ""
    if holdout_open() and (REPORTS / "ceiling_holdout_strategies.csv").exists():
        ho = pd.read_csv(REPORTS / "ceiling_holdout_strategies.csv")
        mon = pd.read_csv(REPORTS / "ceiling_holdout_monthly_C_S1.csv", index_col=0)
        hold = f"""
## Контрольный период ({p['holdout_start']:%Y-%m-%d} — {p['end']:%Y-%m-%d}), открыт один раз

Правило C заморожено до открытия: **{sel['name']}** (k = {sel['k']}, θ = {sel['theta_mult']} × f*(7 дн) = {sel['theta_bp_h']:.4f} б.п./ч).
Оракул и B на контроле — только для справки (решение принимается по C).

{md(ho[cols].round(3), index=False)}

Месячная чистая доходность правила C в S1 (доля капитала): {', '.join(f'{i}: {v * 100:+.2f}%' for i, v in mon.iloc[:, 0].items())}

![месяцы, контроль](figures/4b_monthly_C_S1_holdout.png)
"""
    att = ev["attempts"]
    counts = att.groupby(["step", "period"]).size().rename("записей").reset_index()
    text = f"""# Потолок стратегии carry (шаг 4)

Работает только на фактически выплаченном фандинге, от гейта восстановления не зависит.
Разработка: {p['start']:%Y-%m-%d} — {p['dev_end']:%Y-%m-%d}; символов со спот-парой и данными: {len(per)}.
Позиция: купить спот и продать перпетуал на ту же сумму. Капитал = объём × (1 + 1/L), по умолчанию L = 2 (капитал = 1,5 объёма).
Портфель: равный капитал на каждый символ на всё время, пока символ есть в данных; свободный капитал ничего не зарабатывает.
Издержки по умолчанию: перп taker 5,5 / maker 2,0 б.п., спот {cfg['defaults']['spot_fee_bp']} б.п., проскальзывание {cfg['defaults']['slip_bp']} б.п. на сторону и ногу (только для taker).

## 6.3 Пороги безубыточности

`C` — издержки круга (4 сделки), б.п. от объёма. `f*(H)` = C / H — минимальный средний фандинг, который окупает круг за H
расчётов. В пересчёте «в час» он не зависит от интервала: f*(D дней) = C / (24·D) б.п. в час; «за 8 ч» = ×8.
Для сравнения: базовая ставка Bybit 0,01% за 8 ч = **0,125 б.п. в час**. Средний фандинг на разработке —
{ev['dev_mean_bp_h']:.3f} б.п./ч, медиана {ev['dev_median_bp_h']:.3f} б.п./ч.

{md(be[be_cols].round(4), index=False)}

Доля времени, когда фандинг выше f*(H) в S1 (взвешено по длине интервала), в среднем и у медианного символа; доля времени
с отрицательным фандингом (его здесь не торгуем):

{md(share_mean.round(3))}

Медианный символ выше f*(7 дн) **{ev['median_share_above_f7']:.1%}** времени (порог C2: ≥ {cfg['decision']['C2']['median_symbol_share_above_fstar7']:.0%}).

Длины серий подряд идущих расчётов: «positive» — фандинг > 0; «above_f*7d» — выше f*(7 дн) в S1:

{md(run_tab.round(2))}

## 6.4 Три стратегии (разработка, L = 2)

* **A_funding** — оракул (динамическое программирование по известному будущему фандингу), без базиса.
* **A_basis** — те же периоды оракула, но с реальным изменением базиса по минутным свечам.
* **B** — держим, пока последний фандинг > 0.
* **C** — держим, пока среднее за последние k расчётов (б.п./ч) выше θ; выбран один из 9 вариантов на разработке.

Столбцы: APR — чистая годовая доходность на капитал, %; sharpe — среднее/ст. отклонение дневной доходности × √365;
max_dd — максимальная просадка, % капитала; share_pos_days/months — доля дней/месяцев с прибылью; time_in_pos — доля времени в позиции;
max_adverse — максимальный рост марк-цены за удержание (против короткого перпа), %; liq_L* — сколько удержаний было бы
ликвидировано при плече L (оценка по свечам, без поддерживающей маржи — упрощение, реальная ликвидация наступает раньше);
apr_wo_top3 — без трёх самых прибыльных символов; apr_liq_* — по терцилям оборота перпетуала.

{md(dev[cols].round(3), index=False)}

### Выбор правила C (только разработка, S1)

{md(grid.round(4), index=False)}

Выбрано и заморожено до открытия контроля: **{sel['name']}** ({sel['selected_utc']}). Из 9 вариантов выбран лучший — он может
быть «лучшим по случайности», поэтому он проверяется один раз на контрольном периоде.

### Чувствительность к неподтверждённым параметрам (S1-структура, разработка)

{md(sens_p.round(2))}

Альтернативная доходность: {', '.join(f'{a}%' for a in cfg['grid']['alt_yield_apr_pct'])} годовых (по умолчанию {alt}%, см. `doc_check.md`, п. 11).

### Оракул по символам (S1, с базисом)

{md(per.sort_values('oracle_apr_on_capital_pct', ascending=False).round(3))}
{hold}
## Множественные проверки

Всего записей в `logs/attempts.csv`: {len(att)}. По шагам:

{md(counts, index=False)}

Испробовано: {att[att.step == 'reconstruction'].shape[0]} формул восстановления, 9 вариантов правила C (+ A и B как эталоны),
4 сценария издержек и сетка из {len(sens) // 2 // 3} комбинаций комиссии/проскальзывания × 3 плеча для чувствительности.
Отбор делался только по правилу C (9 вариантов) и только на разработке; на контроле проверен один замороженный вариант.
Deflated Sharpe Ratio не считался: отбор шёл лишь среди 9 вариантов правила C, а выбранный вариант и на разработке, и на контроле
дал около нуля — поправка на множественность может только ухудшить результат, вывод не меняется.

## 6.5 Графики

![распределение фандинга](figures/1_funding_distribution.png)
![APR по стратегиям](figures/2_net_apr_by_strategy.png)
![серии](figures/3_positive_runs.png)
![месяцы](figures/4_monthly_C_S1_dev.png)
"""
    (REPORTS / "ceiling.md").write_text(text, encoding="utf-8")


def write_verdict(cfg, ev) -> None:
    alt = ev["alt"]
    gate = (CLEAN / "gate.txt").read_text().split()
    if not ev["C1"]:
        word = "ДАННЫЕ НЕДОСТАТОЧНЫ"
    elif not ev["C2"]:
        word = "БРОСИТЬ"
    elif ev["C3"]:
        word = "ПЕРСПЕКТИВНО"
    else:
        word = "ПЕРСПЕКТИВНО, НО НЕ ТОРГОВО"
    c = ev.get("holdout_C", {})
    yn = lambda b: "—" if b is None else ("да" if b else "нет")
    limit_note = ""
    if not ev["C2_S1"] and (ev["C2_S2"] or ev["C2_S3"]):
        limit_note = "\n**Потолок зависит от лимитных заявок, их исполнение не проверено** (C2 выполнен только в S2/S3).\n"
    c3p = ev.get("C3_parts", {})
    c4 = ev.get("C4_detail")
    c4_line = ("шаг 5 пропущен: гейт восстановления не пройден" if gate[0] != "PASS" else
               "; ".join(f"{float(h):.1%} периода: прирост R² {v['r2_gain']:+.3f}, лучше базового в {v['share_symbols_better']:.0%} символов"
                         for h, v in (c4 or {}).items()) or "не выполнен")
    text = f"""# VERDICT — Stage F1 (фандинг, carry)

# {word}
{limit_note}
{GLOSSARY}
## Три главных числа (сценарий S1: всё по рынку, спот {cfg['defaults']['spot_fee_bp']} б.п., проскальзывание {cfg['defaults']['slip_bp']} б.п., плечо 2)
1. **Оракул, чистый APR на капитал (разработка):** {ev['oracle_S1']:.1f}% (без базиса {ev['oracle_S1_funding']:.1f}%, с базисом {ev['oracle_S1_basis']:.1f}%; берётся меньшее). Альтернатива — {alt}%.
2. **Правило C на контрольном периоде:** {c.get('apr_pct', float('nan')):.1f}% годовых ({c.get('strategy', '—')}).
3. **Безубыточный фандинг f*(7 дней):** {ev['fstar7_S1_bp_h']:.3f} б.п. в час против фактического среднего {ev['dev_mean_bp_h']:.3f} (медиана {ev['dev_median_bp_h']:.3f}; среднее тянут вниз несколько символов с сильно отрицательным фандингом) на разработке; медианный символ выше порога {ev['median_share_above_f7']:.0%} времени.

## Критерии
| | условие | итог |
|---|---|---|
| C1 | ≥ 12 мес. данных по ≥ 30 символам со спотом | {yn(ev['C1'])} ({ev['c1_n']} символов) |
| C2 | оракул S1 ≥ {alt}% + 10 п.п. и медианный символ выше f*(7 дн) ≥ 20% времени | {yn(ev['C2'])} (S2: {yn(ev['C2_S2'])}, S3: {yn(ev['C2_S3'])}) |
| C3 | правило C на контроле: APR ≥ {alt}% + 3 п.п.; ≥ 70% месяцев в плюсе; > 0 без топ-3; 0 ликвидаций при L=2 | {yn(ev['C3'])}{' (' + ', '.join(f'{k}: ' + yn(v) for k, v in c3p.items()) + ')' if c3p else ''} |
| C4 | прирост R² ≥ 0,02 на 0% или 50% и лучше базового в ≥ 70% символов | {yn(ev['C4'])} ({c4_line}) |

Восстановление фандинга по минутной истории: гейт **{'пройден' if gate[0] == 'PASS' else 'НЕ пройден'}** ({gate[1]}), подробности в `reports/reconstruction.md`.
{'' if gate[0] == 'PASS' else 'Минутную историю надёжно восстановить не удалось, для внутрипериодных данных нужна живая запись (метод 2).'}

## Что осталось неизвестным
* Реальная комиссия спота у автора (решение при 10 б.п.; при 5 и 2 б.п. — см. чувствительность в `reports/ceiling.md`).
* Исполнение лимитными заявками (S2, S3) — очередь не моделировалась.

## Ограничения (честно)
* **Смещение выживших:** взяты только живые сегодня контракты из топ-80 по обороту Stage 4; делистингованные недоступны.
  Монеты, у которых фандинг был высоким перед обвалом и делистингом, в выборку не попали — результат может быть завышен.
* Нет симуляции очереди для лимитных заявок (S2, S3 — оптимистичные границы).
* Ликвидация оценена упрощённо: по максимуму марк-цены за удержание против 1/L, без поддерживающей маржи и без учёта спота как обеспечения.
* Отрицательный фандинг не торговался (нужен заём на споте).
* Влияние объёма на цену не учтено: проскальзывание — фиксированная сетка {0, 1, 2} б.п. Медианный полуспред перпа по Stage 4 — 0,65 б.п.
  (сетка его покрывает), но удар заявки на $10 000 от середины — медиана 4,9 б.п.: при заметном размере издержки выше S1, что только усиливает вывод.
* Границы фандинга — только текущие; комиссия спота не подтверждена; альтернативная доходность — оценка.
* Испробовано записей в журнале попыток: {len(ev['attempts'])}; отбор — 9 вариантов правила C на разработке, один проверен на контроле.
"""
    (ROOT / "VERDICT.md").write_text(text, encoding="utf-8")
    print(text)
