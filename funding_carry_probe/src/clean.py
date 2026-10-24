"""Step 2: raw API answers -> clean parquet, funding interval history, data quality report.

Parsing covers the whole range (it is storage, not analysis). Any statistic on funding values is
restricted to dev until the holdout is opened; coverage counts (rows present/missing) use all data.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from .common import md, CLEAN, RAW, REPORTS, holdout_open, periods
from .download import read_raw

KCOLS = ["ts", "open", "high", "low", "close"]


def _ms(x) -> pd.Series:
    return pd.to_datetime(pd.to_numeric(x), unit="ms", utc=True)


def parse_funding(uni: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for r in uni.itertuples():
        path = RAW / "funding" / f"{r.symbol}.jsonl.gz"
        rows = [x for rec in read_raw(path) for x in json.loads(rec["body"])["result"]["list"]]
        df = pd.DataFrame(rows)
        df = pd.DataFrame({"symbol": r.symbol, "ts": _ms(df["fundingRateTimestamp"]),
                           "rate": pd.to_numeric(df["fundingRate"])})
        n0 = len(df)
        df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        gap = df["ts"].diff().dt.total_seconds().div(60)
        # first settlement: no previous one; take the next gap (documented in data_quality.md)
        df["interval_min"] = gap.fillna(gap.iloc[1] if len(df) > 1 else r.fundingInterval).round().astype(int)
        df["rate_per_h"] = df["rate"] / (df["interval_min"] / 60)
        df["upper"], df["lower"] = r.upperFundingRate, r.lowerFundingRate
        df["at_bound"] = (df["rate"] >= r.upperFundingRate - 1e-12) | (df["rate"] <= r.lowerFundingRate + 1e-12)
        df.attrs["dups"] = n0 - len(df)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(CLEAN / "funding.parquet", index=False)
    return out


def interval_history(fund: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sym, g in fund.groupby("symbol", sort=False):
        run = (g["interval_min"] != g["interval_min"].shift()).cumsum()
        for _, seg in g.groupby(run):
            rows.append({"symbol": sym, "start": seg["ts"].iloc[0] - pd.Timedelta(minutes=int(seg["interval_min"].iloc[0])),
                         "end": seg["ts"].iloc[-1], "interval_min": int(seg["interval_min"].iloc[0]),
                         "settlements": len(seg)})
    ih = pd.DataFrame(rows)
    ih["is_change"] = ih.groupby("symbol").cumcount() > 0
    ih.to_parquet(CLEAN / "interval_history.parquet", index=False)
    return ih


def parse_klines(series: str, sym: str) -> tuple[pd.DataFrame, int]:
    rows = []
    for path in sorted((RAW / "kline" / series / sym).glob("*.jsonl.gz")):
        for rec in read_raw(path):
            rows.extend(json.loads(rec["body"])["result"]["list"])
    if not rows:
        return pd.DataFrame(columns=KCOLS), 0
    df = pd.DataFrame([x[:5] for x in rows], columns=KCOLS)
    if series in ("last", "spot"):
        df["turnover"] = pd.to_numeric([x[6] for x in rows])
    df["ts"] = _ms(df["ts"])
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c])
    n0 = len(df)
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return df, n0 - len(df)


def clean_all(cfg: dict[str, Any], log=print) -> None:
    p = periods(cfg)
    uni = pd.read_parquet(CLEAN / "universe.parquet")
    uni = uni[uni.has_spot].reset_index(drop=True)
    fund = parse_funding(uni)
    ih = interval_history(fund)
    log(f"funding rows {len(fund)}, interval changes {int(ih.is_change.sum())}")
    q = []
    for r in uni.itertuples():
        row = {"symbol": r.symbol, "spot": r.spot_symbol}
        f = fund[fund.symbol == r.symbol]
        row["funding_first"] = f.ts.min()
        daily = [x for rec in read_raw(RAW / "premium_daily" / f"{r.symbol}.jsonl.gz")
                 for x in json.loads(rec["body"])["result"]["list"]]
        row["premium_earliest"] = _ms(min(int(x[0]) for x in daily)) if daily else pd.NaT
        row["interval_changes"] = int(ih[(ih.symbol == r.symbol)].is_change.sum())
        start = max(p["start"], pd.Timestamp(int(r.launchTime), unit="ms", tz="UTC").ceil("min"))
        for series in cfg["kline_series"]:
            sym = r.spot_symbol if series == "spot" else r.symbol
            df, dups = parse_klines(series, sym)
            out = CLEAN / "kline" / series / f"{r.symbol}.parquet"   # spot stored under the perp name
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False)
            first = df.ts.min() if len(df) else pd.NaT
            expected = (p["end"] - max(start, first)) / pd.Timedelta(minutes=1) if len(df) else 0
            row[f"{series}_first"] = first
            row[f"{series}_missing_pct"] = 100 * (1 - len(df) / expected) if expected else np.nan
            row[f"{series}_dups"] = dups
        q.append(row)
        log(f"cleaned {r.symbol}")
    q = pd.DataFrame(q)
    first_all = q[[f"{s}_first" for s in ("premium", "last", "spot", "mark")]].max(axis=1)
    q["months_both"] = (p["end"] - first_all) / pd.Timedelta(days=30.44)
    q.to_parquet(CLEAN / "quality.parquet", index=False)
    write_quality_report(cfg, q, fund, ih)


def write_quality_report(cfg, q, fund, ih) -> None:
    p = periods(cfg)
    stat_end = p["end"] if holdout_open() else p["dev_end"]
    fd = fund[(fund.ts >= p["start"]) & (fund.ts < stat_end)]
    bound = fd.groupby("symbol").at_bound.mean().mul(100).rename("bound_pct")
    neg = fd.groupby("symbol").rate.apply(lambda s: (s < 0).mean() * 100).rename("neg_pct")
    q = q.join(bound, on="symbol").join(neg, on="symbol")
    c1 = cfg["decision"]["C1"]
    n_ok = int((q.months_both >= c1["min_months"]).sum())
    cols = ["symbol", "spot", "funding_first", "premium_earliest", "premium_first", "spot_first", "months_both",
            "interval_changes", "bound_pct", "neg_pct"] + [f"{s}_missing_pct" for s in cfg["kline_series"]]
    tab = q[cols].copy()
    for c in ("funding_first", "premium_earliest", "premium_first", "spot_first"):
        tab[c] = pd.to_datetime(tab[c]).dt.strftime("%Y-%m-%d")
    dups = int(q[[c for c in q if c.endswith("_dups")]].to_numpy().sum())
    uni = pd.read_parquet(CLEAN / "universe.parquet")
    dropped = uni[~uni.has_spot][["symbol", "reason"]]
    changes = ih[ih.is_change].copy()
    changes["start"] = changes["start"].dt.strftime("%Y-%m-%d %H:%M")
    text = f"""# Качество данных (Stage F1)

Окно минутных данных: {p['start']:%Y-%m-%d} — {p['end']:%Y-%m-%d} (не включительно).
Разработка: до {p['dev_end']:%Y-%m-%d}; эмбарго 3 дня; контрольный период с {p['holdout_start']:%Y-%m-%d}.
Статистики по значениям фандинга (доля упора в границу, доля отрицательного) посчитаны
{'по всему окну (контрольный период уже открыт)' if holdout_open() else 'только на разработке: контрольный период ещё закрыт'}.
Покрытие (сколько минут есть) считается по всему окну — это не результат стратегии.

## Состав
- Взято из Stage 4: {len(uni)} перпетуалов. Есть спот-пара на Bybit: {int(uni.has_spot.sum())}. Отпало: {len(dropped)}.
- 1000PEPEUSDT сопоставлен с PEPEUSDT (цена ×1000, проверено по последней минуте).
- Причины отсева:

{md(dropped, index=False)}

## Условие C1 (≥ {c1['min_months']} мес. минутных данных по ≥ {c1['min_symbols']} символам со спотом)
Символов с покрытием ≥ {c1['min_months']} мес. (по самой поздней из дат начала премиум/перп/спот/марк рядов): **{n_ok}** → C1 {'выполнено' if n_ok >= c1['min_symbols'] else 'НЕ выполнено'}.

## Смены интервала фандинга
Всего смен (по расстояниям между выплатами, вся история фандинга): {int(ih.is_change.sum())}.
Дубликатов строк в минутных рядах (между ответами API): {dups}.
Первая выплата каждого символа не имеет предыдущей: её интервал взят равным следующему.

{md(changes[['symbol', 'start', 'interval_min', 'settlements']].tail(60), index=False) if len(changes) else 'нет'}

(показаны последние 60 смен; полный список в `data/clean/interval_history.parquet`)

## По символам
`premium_earliest` — самая ранняя дневная свеча премиум-индекса (глубина хранения истории);
`*_first` — первая минута в нашем окне; `bound_pct` — % расчётов, где фандинг упёрся в **текущую** границу
(история границ недоступна, поэтому это оценка); `neg_pct` — % отрицательных расчётов; `*_missing_pct` — % пропущенных минут
от первой доступной минуты до конца окна.

{md(tab.round(2), index=False)}
"""
    (REPORTS / "data_quality.md").write_text(text, encoding="utf-8")
