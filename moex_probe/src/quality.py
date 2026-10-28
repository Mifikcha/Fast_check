"""Section 8: data quality -> reports/data_quality_M1.md and logs/quality_M1.json."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from .carry import funding, next_record, reconcile
from .common import LOGS, REPORTS, md
from .iss import load
from .sessions import minute_grid, segment_returns


def trading_date(begin: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Evening session (from 19:00) belongs to the next trading day of the exchange calendar."""
    day = begin.dt.normalize()
    evening = begin.dt.hour >= 19
    nxt = calendar[np.clip(calendar.searchsorted(day + pd.Timedelta(days=1)), 0, len(calendar) - 1)]
    return pd.Series(np.where(evening, nxt, day), index=begin.index)


def candle_checks(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    c = load(f"candles_{name}.parquet")
    g = minute_grid(c, cfg["sessions_msk"])
    inside = g["segment"] >= 0
    seg_has_trade = g[inside].groupby("segment")["traded"].transform("any")
    live = inside & seg_has_trade.reindex(g.index, fill_value=False)
    r = segment_returns(g)
    daily = load(f"daily_{name}.parquet")
    daily = daily[daily["VOLUME"] > 0]
    cal = pd.DatetimeIndex(sorted(daily["TRADEDATE"].unique()))
    c = c.assign(td=trading_date(c["begin"], cal))
    by = c.groupby(["td", "secid"]).agg(volume=("volume", "sum"), last=("close", "last")).reset_index()
    j = by.merge(daily, left_on=["td", "secid"], right_on=["TRADEDATE", "SECID"], how="inner")
    return {"instrument": name, "candles": len(c), "days": int(c["td"].nunique()),
            "session_minutes_live": int(live.sum()),
            "share_minutes_without_trade": float(1 - g.loc[live, "traded"].mean()),
            "bars_abs_ret_gt_2pct": int(np.nansum(np.abs(r) > 0.02)),
            "segments_with_two_contracts": int((g[inside].dropna(subset=["secid"]).groupby("segment")["secid"].nunique() > 1).sum()),
            "days_matched_with_history": len(j),
            # history VOLUME also counts negotiated trades and calendar-spread legs, so candles are a bit lower
            "median_volume_ratio": float((j["volume"] / j["VOLUME"]).median()),
            "share_volume_within_5pct": float((np.abs(j["volume"] / j["VOLUME"] - 1) <= 0.05).mean()),
            "share_close_match": float(np.isclose(j["last"], j["CLOSE"], rtol=1e-6).mean())}


def run(cfg: dict[str, Any]) -> str:
    names = list(cfg["quarterly"]) + list(cfg["perpetual"]) + list(cfg.get("added_perpetual") or [])
    checks = pd.DataFrame([candle_checks(n, cfg) for n in names])
    rates = load("rates.parquet")
    rec = []
    for secid, spec in cfg["carry"]["perp_underlying"].items():
        code = cfg["carry"]["spot"][spec["spot"]]["code"]
        r = reconcile(secid, load(f"candles_{secid}.parquet"), rates.set_index("date")[code].dropna(), spec)
        r = r.dropna(subset=["swaprate_formula"])
        for period, part in (("all", r), ("from 2024-06-13 (CBR rule)", r[r["TRADEDATE"] >= "2024-06-13"])):
            rec.append({"perpetual": secid, "period": period, "days": len(part),
                        "share_match_0.001": float((part["abs_diff"] <= 0.001).mean()),
                        "share_match_0.01": float((part["abs_diff"] <= 0.01).mean()),
                        "share_sign_match": float((np.sign(part["swaprate_formula"]) == np.sign(part["SWAPRATE"])).mean())})
    rec = pd.DataFrame(rec)
    cny = load("spot_CNYRUB_TOM.parquet").set_index("TRADEDATE")["CLOSE"].astype(float)
    cbr = rates.set_index("date")["R01375"].dropna()
    d = pd.DataFrame({"tom": cny, "cbr_set_that_day": next_record(cbr, cny.index.to_series())}, index=cny.index).dropna()
    d["diff_pct"] = 100 * (d["tom"] / d["cbr_set_that_day"] - 1)
    weekend_cbr = cbr[cbr.index.dayofweek >= 5]
    fx = {"days": len(d), "median_abs_diff_pct": float(d["diff_pct"].abs().median()),
          "p99_abs_diff_pct": float(d["diff_pct"].abs().quantile(0.99)), "max_abs_diff_pct": float(d["diff_pct"].abs().max()),
          "max_diff_date": str(d["diff_pct"].abs().idxmax().date()), "cbr_weekend_records": int(len(weekend_cbr))}
    funding_rows = {s: int(len(funding(s))) for s in list(cfg["perpetual"])}
    text = ("# Качество данных Stage M1\n\n*Исследовательский период 2022-03-01 … 2026-07-31; отложенный (с 2026-08-01) не читался.*\n\n"
            "## Минутные свечи ISS\n\n"
            "- «Минута без сделки» внутри сессии: цена = последняя сделка (свеча ISS бывает только при сделках).\n"
            "- Склейка: смена контракта всегда в полночь, ночь и клиринги вне окон сессий; `segments_with_two_contracts` должно быть 0.\n"
            "- Сверка с дневной историей: торговый день = вечер предыдущего дня (с 19:00) + утро и день.\n\n"
            + md(checks) + "\n\n## Фандинг: формула MOEX против опубликованного SWAPRATE\n\n"
            "D = VWAP вечного 10:00–15:30 (минутные close × объём) − курс ЦБ, установленный в этот день; K1 = 0,1%, K2 = 0,15% "
            "(значения из гида MOEX 04.2026; история изменений K1/K2 не публикуется в ISS).\n\n" + md(rec) +
            "\n\n## Спот CNYRUB_TOM против курса ЦБ\n\n" + md(pd.DataFrame([fx])) +
            f"\n\nДней с опубликованным фандингом: {funding_rows}.\n")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_quality_M1.md").write_text(text, encoding="utf-8")
    (LOGS / "quality_M1.json").write_text(json.dumps({"candles": checks.to_dict("records"), "funding": rec.to_dict("records"),
                                                      "fx": fx}, default=str, indent=1), encoding="utf-8")
    return str(REPORTS / "data_quality_M1.md")
