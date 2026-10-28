"""Data quality report (coverage and consistency only, no strategy P&L): reports/data_quality_T1.md + run/data_quality_T1.csv."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import binance, clean
from .common import CLEAN, REPORTS, md

D = pd.Timedelta(days=1)


def build(cfg: dict[str, Any], run: Path) -> dict[str, Any]:
    bn = clean.load("binance")
    by = clean.load("bybit")
    weeks = clean.mondays(cfg)
    uni_bn = clean.universe(cfg, bn, weeks)
    uni_by = clean.universe(cfg, by, clean.mondays(cfg, cfg["bybit_period"][0]))
    _save_universe = pd.DataFrame([{"t": t, "exchange": "binance", "n": len(m)} for t, m in uni_bn.items()] +
                                  [{"t": t, "exchange": "bybit", "n": len(m)} for t, m in uni_by.items()])
    per_year = _save_universe.groupby(["exchange", _save_universe["t"].dt.year])["n"].agg(["mean", "min", "max"]).round(1)

    # delisting: last traded day before the end of the data
    qv = bn["qv_d"]
    last_trade = qv.notna()[::-1].idxmax()
    end_day = qv.index[-1]
    delisted = last_trade[last_trade < end_day - 7 * D]
    in_sample = sorted({s for m in uni_bn.values() for s in m})
    del_in_sample = [s for s in in_sample if s in delisted.index]
    member_weeks = sum(len(m) for m in uni_bn.values())
    member_weeks_del = sum(sum(s in delisted.index for s in m) for m in uni_bn.values())

    # hourly coverage inside the downloaded months (universe months) of every symbol that enters the universe
    ch = bn["close_h"]
    need = clean.download_set(cfg)
    month = ch.index.strftime("%Y-%m")
    rows = []
    src = pd.read_parquet(CLEAN / "binance" / "kline_src.parquet")
    present = pd.Series(1.0, index=pd.MultiIndex.from_frame(src[["ts", "symbol"]])).unstack()
    for s in in_sample:
        life = ch[s].dropna()
        if life.empty:
            rows.append({"symbol": s, "hours": 0})
            continue
        lo, hi = life.index[0], life.index[-1]
        m = (ch.index >= lo) & (ch.index <= hi) & np.isin(month, sorted(need.get(s, ())))
        span = int(m.sum())
        rows.append({"symbol": s, "first": str(lo)[:10], "last": str(hi)[:10], "hours": span,
                     "missing_candles": span - int(present[s].reindex(ch.index[m]).notna().sum()),
                     "zero_volume_hours": int(ch[s][m].isna().sum()),
                     "delisted": s in delisted.index})
    cov = pd.DataFrame(rows)

    # daily jumps > 50 %
    ret = bn["close_d"][in_sample].pct_change(fill_method=None)
    jumps = ret.stack()
    jumps = jumps[jumps.abs() > cfg["data"]["jump_flag"]].rename("ret").reset_index()
    jumps.columns = ["day", "symbol", "ret"]

    # ticker changes / scaled tickers: 1000X, 1000000X, 1MX next to X
    names = set(bn["qv_d"].columns)
    scaled = []
    for s in names:
        m = re.match(r"^(1000000|1000|1M)(.+)$", s)
        if m:
            scaled.append({"symbol": s, "base": m.group(2), "base_also_listed": m.group(2) in names,
                           "in_universe_weeks": sum(s in u for u in uni_bn.values())})
    scaled = pd.DataFrame(scaled).sort_values("in_universe_weeks", ascending=False) if scaled else pd.DataFrame()

    # funding coverage and intervals
    f = bn["funding"]
    f["year"] = f["ts"].dt.year
    f["gap_h"] = f.groupby("symbol")["ts"].diff().dt.total_seconds() / 3600
    iv = f.loc[f["gap_h"] < 24 * 7, ["year", "gap_h"]].assign(gap_h=lambda x: x["gap_h"].round().astype(int))
    intervals = pd.crosstab(iv["year"], iv["gap_h"], normalize="index").round(3)
    fcov = []
    for s in in_sample:
        life = ch[s].dropna()
        g = f[f["symbol"] == s]
        if life.empty:
            continue
        lo, hi = life.index[0], life.index[-1]
        g = g[(g["ts"] >= lo) & (g["ts"] <= hi)]
        gap = g["gap_h"][(g["gap_h"] > 8.5) & (g["gap_h"] < 24 * 7)]      # longer gaps = months not downloaded
        fcov.append({"symbol": s, "settlements": len(g), "gaps_over_8h": len(gap),
                     "hours_in_gaps": float((gap - 8).sum())})
    fcov = pd.DataFrame(fcov)

    # Binance vs Bybit on common symbols and dates
    common = sorted(set(bn["close_d"].columns) & set(by["close_d"].columns))
    rb = np.log(bn["close_d"][common]).diff()
    ry = np.log(by["close_d"][common]).diff()
    idx = rb.index.intersection(ry.index)
    cmp_rows = []
    fb = bn["funding"].assign(day=lambda x: x["ts"].dt.floor("D"))
    fy = by["funding"].assign(day=lambda x: x["ts"].dt.floor("D"))
    for s in common:
        a, b = rb.loc[idx, s], ry.loc[idx, s]
        ok = a.notna() & b.notna()
        if ok.sum() < 30:
            continue
        days = idx[ok]
        fa = fb[(fb["symbol"] == s) & fb["day"].isin(days)]["rate"].sum() / ok.sum() * 365
        fbb = fy[(fy["symbol"] == s) & fy["day"].isin(days)]["rate"].sum() / ok.sum() * 365
        cmp_rows.append({"symbol": s, "days": int(ok.sum()), "corr_daily": float(np.corrcoef(a[ok], b[ok])[0, 1]),
                         "funding_pa_binance": fa, "funding_pa_bybit": fbb})
    cmpdf = pd.DataFrame(cmp_rows).sort_values("days", ascending=False)

    # sources of rows (archive / REST) and integrity metadata
    metas = [json.loads(p.read_text()) for p in binance.BIN.rglob("*.meta.json")]
    integ = {"files": len(metas), "size_ok": sum(m["size_ok"] for m in metas), "md5_ok": sum(m["md5_ok"] for m in metas),
             "checksum_checked": sum(m.get("checksum_ok") is not None for m in metas),
             "checksum_ok": sum(m.get("checksum_ok") is True for m in metas)}
    src_share = src["src"].value_counts().to_dict()

    summary = {"binance_symbols_daily": int(qv.shape[1]), "binance_symbols_in_universe": len(in_sample),
               "delisted_in_universe": len(del_in_sample), "share_member_weeks_delisted_symbols": member_weeks_del / member_weeks,
               "jumps": len(jumps), "median_corr_binance_bybit": float(cmpdf["corr_daily"].median()),
               "share_symbols_corr_ge_098": float((cmpdf["corr_daily"] >= 0.98).mean()), **integ}
    out_csv = pd.concat([cov.assign(table="coverage"), fcov.assign(table="funding"), cmpdf.assign(table="binance_vs_bybit"),
                         jumps.assign(table="jumps")], ignore_index=True)
    out_csv.to_csv(run / "data_quality_T1.csv", index=False)
    _save_universe.to_csv(run / "universe_counts_by_week.csv", index=False)

    first_week = {ex: str(min(t for t, m in u.items() if m))[:10] for ex, u in (("binance", uni_bn), ("bybit", uni_by))}
    early = pd.DataFrame([{"t": str(t)[:10], "n": len(m), "members": " ".join(m)} for t, m in list(uni_bn.items())[:8]])
    text = f"""# Качество данных (Stage T1)

Отчёт считает только покрытие и согласованность данных, доходности стратегии здесь нет. Таблицы: `{run.name}/data_quality_T1.csv`.

## Источники и целостность

- Binance: архив `data.binance.vision` (месячные файлы 2020-01 … 2026-09) + публичный REST за 2019-09 … 2019-12 (разгон), 2026-10
  и часы, которых нет в архиве (26–28.02.2022 и 01–02.04.2022 у 18 символов; 23 из 25 участков восстановлены, AERGO и один пустой ответ — нет).
- Часовые данные скачаны только за месяцы, когда символ входит во вселенную (с 5 запасными местами для исключения по одному),
  и за месяц, в котором заканчивается неделя удержания.
  Доля часовых строк: {src_share}.
- Проверено файлов: {integ['files']}; размер совпал с листингом: {integ['size_ok']}; MD5 = ETag: {integ['md5_ok']};
  `.CHECKSUM` проверен у {integ['checksum_checked']}, совпал у {integ['checksum_ok']}.
- Bybit: часовые свечи и фандинг F2 (80 символов по списку 10.2026 — **смещение выживших**), только чтение.

## Вселенная: символов в неделю

Первая неделя с непустой вселенной: Binance {first_week['binance']}, Bybit {first_week['bybit']}.

{md(per_year, index=True)}

Первые недели разработки (архив начинается с 2020-01, REST дал разгон 2019 только для ещё торгующихся символов):

{md(early)}

## Делистинг

- Символов во вселенной Binance хотя бы одну неделю: **{len(in_sample)}**; из них сняты с торгов до конца данных: **{len(del_in_sample)}**
  ({', '.join(del_in_sample[:25])}{' …' if len(del_in_sample) > 25 else ''}).
- Доля «символо-недель» вселенной у символов, которые позже были сняты: **{summary['share_member_weeks_delisted_symbols']:.1%}**.
- После снятия архив публикует плоские свечи с нулевым оборотом; такие дни/часы считаются неторговыми.

## Пропуски и нулевой оборот (часовые свечи, внутри скачанных месяцев вселенной)

Символов с пропущенными часами: {int((cov.get('missing_candles', pd.Series(dtype=float)) > 0).sum())};
с часами без оборота: {int((cov.get('zero_volume_hours', pd.Series(dtype=float)) > 0).sum())}. Худшие 10:

{md(cov.sort_values('zero_volume_hours', ascending=False).head(10), digits=3) if len(cov) else '—'}

## Скачки цены > 50% за день

Всего {len(jumps)} случаев у символов вселенной. Пять наибольших (ручная проверка — в разделе ниже):

{md(jumps.reindex(jumps['ret'].abs().sort_values(ascending=False).index).head(5), digits=3) if len(jumps) else '—'}

Ручная проверка пяти наибольших (дневные закрытия ±3 дня, 28.10.2026): все пять — реальные памп-события, цена держится
несколько дней, а не одна ошибочная свеча: ALPACA (рост перед снятием с торгов, затем торги прекращены), UNFI (06.2022),
HIFI (09.2025), DOGE (28.01.2021), HYPER (07.2025). Данные не исправляются.

## Масштабированные тикеры (1000X и т. п.)

{md(scaled.head(15)) if len(scaled) else '—'}

Масштабированный тикер — отдельный контракт со своей историей; совместного учёта с базовым тикером нет и не нужно
(цена в ln-доходностях не зависит от множителя).

## Фандинг

Доли интервалов между соседними расчётами по годам (столбцы — часы; разрывы ≥ 7 дней = нескачанные месяцы, исключены):

{md(intervals, index=True)}

Символов с разрывами > 8 ч внутри жизни: {int((fcov['gaps_over_8h'] > 0).sum()) if len(fcov) else 0} из {len(fcov)};
часов в таких разрывах всего: {fcov['hours_in_gaps'].sum() if len(fcov) else 0:.0f}. Покрытие удержаний фактической
ставкой считается в бэктесте (`n_fund` в `weekly_*_assets.csv`) и приводится в вердикте.

## Binance против Bybit (общие символы и дни)

Символов: {len(cmpdf)}; медианная корреляция дневных лог-доходностей **{summary['median_corr_binance_bybit']:.4f}**;
доля символов с корреляцией ≥ 0,98: **{summary['share_symbols_corr_ge_098']:.0%}**.

{md(cmpdf.head(15), digits=4)}

Худшие по корреляции:

{md(cmpdf.sort_values('corr_daily').head(5), digits=4)}

## Причинность

Вселенная (оборот и возраст листинга), сигнал, σ и ковариация в момент t используют только данные до t: тесты
`test_universe_by_past_turnover_and_listing_age`, `test_signal_by_hand_and_no_lookahead`, `test_cov_and_sigma_use_past_only`.
Разработка считается на данных, обрезанных до 2024-01-02 01:00 UTC (`clean.truncate`).
"""
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "data_quality_T1.md").write_text(text, encoding="utf-8")
    print(text[:3000])
    return summary
