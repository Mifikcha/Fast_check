"""Stage M3 commands: doc_check, quality, freeze, dev, open_holdout, hashes. Outputs in runs/stageM3/<UTC>/."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import m3, m3_model as M
from .common import CLEAN, LOGS, REPORTS, ROOT, Http, load_config, log_attempt, md, now_utc
from .m3_data import M3_CLEAN, orderbook_snapshots

RUNS3 = ROOT / "runs" / "stageM3"


# --------------------------------------------------------------------------- inputs

def _windows() -> list[list[str]]:
    return load_config()[0]["sessions_msk"]


def _moex(name: str) -> pd.DataFrame:
    return M.moex_minutes(pd.read_parquet(M3_CLEAN / f"candles_{name}.parquet"), _windows())


def _ext() -> pd.DataFrame:
    e = pd.read_parquet(M3_CLEAN / "paxg_perp_1m.parquet").set_index("ts")
    return e[["close", "high", "low", "volume"]]


def _expiry(name: str) -> dict[str, pd.Timestamp]:
    ch = pd.read_parquet(M3_CLEAN / f"chain_{name}.parquet")
    return dict(zip(ch["secid"], pd.to_datetime(ch["expiration_date"]) + pd.Timedelta(hours=16)))   # ~19:00 MSK


def _rates() -> pd.DataFrame:
    r = pd.read_parquet(M3_CLEAN / "rates.parquet").set_index("date").sort_index()
    return r.ffill()


def inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    ext = _ext()
    gd, si, gld = _moex("GD"), _moex("Si"), _moex("GLDRUBF")
    rates = _rates()
    fund = pd.read_parquet(M3_CLEAN / "paxg_funding.parquet").set_index("ts")["rate"]
    dg = pd.read_parquet(M3_CLEAN / "daily_GLDRUBF.parquet")
    gld_f = pd.Series(1e4 * dg["SWAPRATE"].astype(float).to_numpy() / dg["CLOSE"].astype(float).to_numpy(),
                      index=pd.to_datetime(dg["TRADEDATE"])).fillna(0.0).sort_index()
    cap, cost = cfg["capital"]["moex_margin_frac"], cfg["costs"]
    ext_rt = 2 * (cost["external"]["taker_fee_bps_side"] + cfg["costs"]["external"]["half_spread_bps_used"])
    out = {"rates": rates, "fund": fund}
    p1 = M.panel(gd, ext)
    out["E1"] = {"p": p1, "leg": M.Leg(cost["moex_round_trip_bps"]["GD"], ext_rt, cap["GD"], fund),
                 "carry": lambda c: M.carry_theo(c.index, c["m_secid"], _expiry("GD"), rates["SOFR"])}
    p2 = M.panel(M.synthetic_gold(gld, si, cfg["oz_grams"]), ext)
    # Si leg carries the RUB-USD rate difference: synthetic = GLD / Si, so s contains -(RUSFAR - SOFR) * T_Si
    out["E1b"] = {"p": p2, "leg": M.Leg(cost["moex_round_trip_bps"]["GLDRUBF"] + cost["moex_round_trip_bps"]["Si"], ext_rt,
                                        cap["GLDRUBF"] + cap["Si"], fund, gld_f),
                  "carry": lambda c: -M.carry_theo(c.index, c["m_secid"], _expiry("Si"), rates["RUSFAR"] - rates["SOFR"])}
    return out


def _cut(p: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    return p.loc[pd.Timestamp(a) - pd.Timedelta(days=45): pd.Timestamp(b) + pd.Timedelta(days=1) - pd.Timedelta(hours=3)]


# --------------------------------------------------------------------------- doc check / quality

def doc_check(cfg, hashes, args) -> None:
    snaps = orderbook_snapshots(Http(max_per_s=2), "PAXGUSDT")
    path = LOGS / "m3_orderbook_snapshots.csv"
    snaps.to_csv(path, index=False)
    log_attempt("M3 doc-check", "Bybit PAXGUSDT order book x12", f"median spread {snaps['spread_bps'].median():.2f} bps")
    print(snaps.describe())


def quality(cfg, hashes, args) -> None:
    ext = _ext()
    rows, lines = [], []
    for name in ("GD", "GLDRUBF", "Si"):
        g = _moex(name)
        tr = g[g["traded"]]
        common = ext.reindex(tr.index)
        no_upd = (common["volume"].fillna(0) <= 0).mean()
        rows.append({"MOEX": name, "first": str(tr.index.min()), "last": str(tr.index.max()),
                     "MOEX traded minutes": len(tr), "MOEX days": tr["day"].nunique(),
                     "PAXG quote missing at these minutes": float(common["close"].isna().mean()),
                     "PAXG minutes without a trade": float(no_upd)})
    q = pd.DataFrame(rows)
    # Roll (1984) effective spread from 1-min closes, by year (no historical bid/ask in a free archive)
    e = ext[ext["volume"] > 0]
    dp = np.log(e["close"]).diff()
    roll = []
    for y, x in dp.groupby(dp.index.year):
        cov = np.cov(x.to_numpy()[1:][np.isfinite(x.to_numpy()[1:]) & np.isfinite(x.to_numpy()[:-1])],
                     x.to_numpy()[:-1][np.isfinite(x.to_numpy()[1:]) & np.isfinite(x.to_numpy()[:-1])])[0, 1]
        roll.append({"year": y, "roll_spread_bps": 2e4 * np.sqrt(-cov) if cov < 0 else 0.0,
                     "share_minutes_with_trade": float((ext.loc[str(y), "volume"] > 0).mean())})
    roll = pd.DataFrame(roll)
    snaps = pd.read_csv(LOGS / "m3_orderbook_snapshots.csv")
    # second source on check days
    ss = pd.read_parquet(M3_CLEAN / "second_source.parquet")
    sec = []
    for day, part in ss.groupby("day"):
        perp = ext.loc[day, "close"]
        for src, x in part.groupby("src"):
            j = pd.concat([perp, x.set_index("ts")["close"]], axis=1, keys=["perp", "other"]).dropna()
            diff = 1e4 * np.log(j["perp"] / j["other"])
            r = np.log(j).diff().dropna()
            sec.append({"day": day, "source": src, "minutes": len(j), "median diff bps": float(diff.median()),
                        "p99 |diff| bps": float(diff.abs().quantile(0.99)),
                        "corr 1-min returns": float(r["perp"].corr(r["other"]))})
    sec = pd.DataFrame(sec)
    # UTC alignment: GD vs PAXG 1-min return correlation by lag (peak at 0 = clocks aligned)
    g = _moex("GD")
    j = pd.concat([g.loc[g["traded"], "close"], ext["close"]], axis=1, keys=["gd", "paxg"]).dropna()
    j = j[~j.index.duplicated()]
    rg = np.log(j["gd"]).diff()
    rp = np.log(ext["close"]).diff()
    lag = [{"lag_min (PAXG later)": L, "corr": float(rg.corr(rp.shift(-L).reindex(rg.index)))} for L in range(-3, 4)]
    one_side = 1 - utc_share(ext.index)
    hist_months = (pd.Timestamp(q["last"].iloc[0]) - max(pd.Timestamp(q["first"].iloc[0]), ext.index.min())).days / 30.44
    gate = cfg["quality_gate"]
    months = lambda i: (pd.Timestamp(q["last"].iloc[i]) - max(pd.Timestamp(q["first"].iloc[i]), ext.index.min())).days / 30.44
    ok = lambda i: bool(q["PAXG minutes without a trade"].iloc[i] <= gate["max_share_minutes_without_update"]
                        and snaps["spread_bps"].median() <= gate["max_median_spread_bps"]
                        and months(i) >= gate["min_history_months"])
    passed = {"E1": ok(0), "E1b": ok(1)}
    (LOGS / "m3_gate.json").write_text(json.dumps(passed), encoding="utf-8")
    txt = f"""# Stage M3 — качество данных

*Создано `run_m3.py quality` {now_utc()}. Данные: ISS MOEX (минутные свечи фронтальных контрактов, ролл за 5 торговых
дней до экспирации, как в M1), Bybit PAXGUSDT вечный фьючерс (минутные свечи и фандинг, публичный API без ключа).*

## Источники внешней цены

- **Dukascopy datafeed** (XAU/USD, USD/CNH, Brent CFD, USD/RUB): HTTP 429 на первый запрос; официальный путь — платный
  S3-бакет (Requester Pays). Владелец 2026-11-08 выбрал бесплатные замены.
- **Yahoo Finance** (GC=F, BZ=F, CNH=X, RUB=X): HTTP 429 на первый запрос. Не используется.
- **Золото (E1, E1b)** — Bybit PAXGUSDT (вечный фьючерс на токен PAXG, 1 токен = 1 тройская унция), с 2022-03-14.
  Это доступная владельцу нога (Bybit). Это **не** XAU/USD: у токена своя премия/дисконт к спотовому золоту.
- **E2 Brent, E3 USD/CNH** — бесплатных минутных котировок не найдено; FRED дневные DCOILBRENTEU (EIA, Europe Brent spot)
  и DEXCHUS (ФРС, оншорный юань, полдень Нью-Йорка) — только справочно, гейт по минутам не применим.
- **E4 USD/RUB** — бесплатной внешней котировки после 2022 нет (ЕЦБ прекратил курс рубля 01.03.2022). Данных нет.

## Покрытие (минуты, когда MOEX торгуется)

{md(q)}

## Обновление и спред внешней цены

Живой стакан Bybit PAXGUSDT, {len(snaps)} снимков {pd.to_datetime(snaps['ts_ms'].iloc[0], unit='ms')} UTC: медианный спред
**{snaps['spread_bps'].median():.2f} б.п.**, максимум {snaps['spread_bps'].max():.2f} б.п. Исторического bid/ask в бесплатных
архивах нет, поэтому по годам — оценка спреда по Роллу из минутных цен сделок (грубая, по верхней границе шума):

{md(roll)}

Доля внешних минут, когда MOEX закрыт (выходные, ночь, клиринг): {one_side:.1%} — разрывы в эти минуты по обеим ногам
не торгуются и идут в отчёт отдельной строкой.

## Сверка со вторым источником (3 дня)

Bybit PAXGUSDT perp против Bybit spot PAXGUSDT и Binance spot PAXGUSDT (архив data.binance.vision), минутные закрытия.
Спот PAXGUSDT на Bybit делистингован (последние свечи 2025-03-11, `instruments-info` пуст), поэтому на 2026-10-21 сверка
только с Binance. Делистинг спота — пример остановки внешнего инструмента; вечный фьючерс торгуется.

{md(sec)}

## Совмещение времени

Корреляция минутных доходностей GD и PAXG perp при сдвиге PAXG (минуты). Пик на 0 — часы совмещены (MSK → UTC −3 ч):

{md(pd.DataFrame(lag))}

## Гейт качества

«Обновление» внешней цены измеряется по сделке в минуте (бесплатного архива котировок bid/ask нет): это строже, чем
обновление котировки, но другого измерения у бесплатных данных нет.

| пара | минут без сделки у PAXG, когда MOEX торгуется (≤ {gate['max_share_minutes_without_update']:.0%}) | медианный спред, б.п. (≤ {gate['max_median_spread_bps']}) | история, мес. (≥ {gate['min_history_months']}) | гейт |
|---|---|---|---|---|
| E1 (GD) | {q['PAXG minutes without a trade'].iloc[0]:.1%} | {snaps['spread_bps'].median():.2f} (живой) / до {roll['roll_spread_bps'].max():.1f} (Ролл) | {months(0):.0f} | **{'пройден' if passed['E1'] else 'НЕ пройден'}** |
| E1b (GLDRUBF/Si) | {q['PAXG minutes without a trade'].iloc[1]:.1%} | то же | {months(1):.0f} | **{'пройден' if passed['E1b'] else 'НЕ пройден'}** |
| E2 Brent, E3 USD/CNH | дневные данные FRED, минутного гейта нет | — | — | справочно |
| E4 USD/RUB | внешней цены нет | — | — | данных нет |
"""
    (REPORTS / "M3_data_quality.md").write_text(txt, encoding="utf-8")
    log_attempt("M3 quality", "reports/M3_data_quality.md", f"gate {passed}")
    print("gate E1:", passed)


def utc_share(index: pd.DatetimeIndex) -> float:
    """Share of the given UTC minutes inside MOEX session windows (by time of day and weekday Mon-Fri)."""
    inside = M.utc_session_open(index, _windows()) & ((index + M.MSK).dayofweek < 5)
    return float(inside.mean())


# --------------------------------------------------------------------------- freeze

def freeze(cfg, hashes, args) -> None:
    e = m3.freeze(hashes, args.reason)
    log_attempt("M3 freeze", "configs/stageM3_frozen.yaml", e["section_sha256"])
    print(e)


# --------------------------------------------------------------------------- evaluation

def _events(cfg) -> list[tuple[str, pd.Timestamp]]:
    return [(k, pd.Timestamp(v["date"])) for k, v in cfg["events"].items()]


def _rf(rates: pd.DataFrame, a, b, m_margin: float, L: float) -> float:
    r = rates.loc[a:b]
    return float(((m_margin * r["RUSFAR"] + (1 / L) * r["SOFR"]) / (m_margin + 1 / L)).mean())


def counterparty(tr: pd.DataFrame, p: pd.DataFrame, leg: M.Leg, ev_days: list[pd.Timestamp]) -> pd.DataFrame:
    """Trades open on an event day: external leg closed at that day's worst price, MOEX leg at that day's last price."""
    out = []
    for r in tr.itertuples(index=False):
        hit = [d for d in ev_days if pd.Timestamp(r.entry_utc) < d + pd.Timedelta(hours=21) and pd.Timestamp(r.exit_utc) > d - pd.Timedelta(hours=3)]
        if not hit:
            out.append(r._asdict())
            continue
        d = hit[0]
        day = p.loc[max(d - pd.Timedelta(hours=3), pd.Timestamp(r.entry_utc)): d + pd.Timedelta(hours=21)]
        ext_side = -r.side
        e_worst = day["e_low"].min() if ext_side > 0 else day["e_high"].max()
        m_last = day["m_close"].dropna().iloc[-1]
        t1 = day.index[-1]
        row = M._close(p, pd.Timestamp(r.entry_utc), t1, r.side, leg, ext_price=e_worst, moex_price=m_last)
        row.update(reason="counterparty", d_entry=r.d_entry, d_exit=np.nan, norm_entry=r.norm_entry, norm_exit=np.nan,
                   signal_utc=r.signal_utc, day_entry=r.day_entry, day_exit=d)
        out.append(row)
    return M.finish(pd.DataFrame(out))


def summarize(tr: pd.DataFrame, years: float, capital: float, used: float, rf: float) -> dict[str, float]:
    if tr.empty:
        return {"trades": 0, "excess_pp": -rf * 0, "conv_excess_pp": 0.0, "mean_net_bps": np.nan, "share_pos": np.nan,
                "worst_bps": np.nan, "max_dd_pct_capital": 0.0, "liquidations": 0, "net_sum_bps": 0.0}
    cum = tr.sort_values("exit_utc")["net_bps"].cumsum() / 1e4 / capital
    dd = float((cum - np.maximum.accumulate(np.r_[0, cum.to_numpy()])[1:]).min())
    conv = (tr["convergence_bps"] - tr["moex_cost_bps"] - tr["ext_cost_bps"]).sum()
    return {"trades": len(tr), "excess_pp": M.excess_pp(tr["net_bps"].sum(), years, capital, used, rf),
            "conv_excess_pp": M.excess_pp(conv, years, capital, used, rf),
            "mean_net_bps": float(tr["net_bps"].mean()), "share_pos": float((tr["net_bps"] > 0).mean()),
            "worst_bps": float(tr["net_bps"].min()), "max_dd_pct_capital": 100 * dd,
            "liquidations": int(tr["liquidated"].sum()), "net_sum_bps": float(tr["net_bps"].sum()),
            "convergence_bps": float(tr["convergence_bps"].sum()), "carry_bps": float(tr["carry_bps"].sum()),
            "funding_bps": float(tr["funding_bps"].sum()), "moex_cost_bps": float(tr["moex_cost_bps"].sum()),
            "ext_cost_bps": float(tr["ext_cost_bps"].sum())}


def _used(tr: pd.DataFrame, a, b) -> float:
    if tr.empty:
        return 0.0
    held = (pd.to_datetime(tr["exit_utc"]) - pd.to_datetime(tr["entry_utc"])).sum()
    return float(held / (pd.Timestamp(b) - pd.Timestamp(a) + pd.Timedelta(days=1)))


def evaluate_rule(c, p, leg, var, L, a, b, rates, tc, cost_mult=1.0) -> pd.DataFrame:
    cc = c.loc[pd.Timestamp(a) - pd.Timedelta(hours=3): pd.Timestamp(b) + pd.Timedelta(hours=21)]
    tr = M.rule_trades(cc, p, leg, var["k"], var["exit_at_sigma"], var["time_stop_days"], tc["worsen_stop_mult"],
                       tc["delay_min"], L)
    return M.finish(tr, cost_mult) if not tr.empty else tr


def oracle_eval(c, p, leg, cfg, a, b, rates) -> tuple[dict[str, Any], pd.DataFrame]:
    """Oracle on the common 15-min grid and on the 'all minutes' grid (MOEX price carried over closures)."""
    oc = cfg["trading"]["oracle"]
    a = _start(c, a)
    cc = c.loc[pd.Timestamp(a) - pd.Timedelta(hours=3): pd.Timestamp(b) + pd.Timedelta(hours=21)]
    g = cc[["s", "d", "norm", "m_secid"]].groupby(cc.index.floor(f"{oc['grid_min']}min")).last()
    cost_unit = (leg.moex_rt_bps + leg.ext_rt_bps) / 2
    pnl, pos = M.oracle(g["s"].to_numpy(), g["m_secid"].astype(str).to_numpy(), cost_unit, oc["max_positions"])
    held = pos[:-1].astype(float)
    ds, dd = np.diff(g["s"].to_numpy()), np.diff(g["d"].to_numpy())
    conv = float(np.nansum(held * dd))
    # external funding along the path: spread long = external short, which receives positive rates
    f = leg.funding.loc[g.index[0]: g.index[-1]]
    pos_at = pd.Series(pos, index=g.index).reindex(f.index, method="ffill").fillna(0).to_numpy()
    fund = float(1e4 * np.sum(pos_at * f.to_numpy()))
    if leg.moex_funding_bps_day is not None:
        day_pos = pd.Series(pos, index=(g.index + M.MSK).normalize()).groupby(level=0).last()
        fund -= float((day_pos * leg.moex_funding_bps_day.reindex(day_pos.index).fillna(0)).sum())
    changes = float(np.abs(np.diff(np.r_[0, pos, 0])).sum())
    costs = cost_unit * changes
    gross = pnl + costs
    # all-minutes grid: s with the MOEX price carried over its closures inside the same contract
    pa = p.loc[cc.index[0]: cc.index[-1], ["m_close", "m_secid", "e_close"]].copy()
    pa[["m_close", "m_secid"]] = pa[["m_close", "m_secid"]].ffill()
    pa = pa.dropna()
    ga = pa.groupby(pa.index.floor(f"{oc['grid_min']}min")).last()
    pnl_all, _ = M.oracle(1e4 * np.log(ga["m_close"] / ga["e_close"]).to_numpy(), ga["m_secid"].astype(str).to_numpy(),
                          cost_unit, oc["max_positions"])
    years = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
    res = {"pnl_bps_units": pnl, "gross_bps": gross, "convergence_bps": conv, "carry_bps": gross - conv, "funding_bps": fund,
           "costs_bps": costs, "pnl_all_minutes_bps": pnl_all,
           "share_from_one_side_closed": float(1 - pnl / pnl_all) if pnl_all > 0 else np.nan,
           "used_share": float(np.mean(np.abs(pos)) / oc["max_positions"]), "years": years}
    for L in cfg["trading"]["leverage"]:
        cap = oc["max_positions"] * (leg.moex_margin + 1 / L)
        rf = _rf(rates, a, b, leg.moex_margin, L)
        res[f"excess_pp_L{L}"] = M.excess_pp(pnl + fund, years, cap, res["used_share"], rf)
        res[f"conv_excess_pp_L{L}"] = M.excess_pp(conv - costs, years, cap, res["used_share"], rf)
    # liquidations along the oracle path (episodes of constant sign), one unit per episode
    sgn = np.sign(pos)
    ep, start = [], None
    for i in range(len(sgn)):
        if start is None and sgn[i] != 0:
            start = i
        elif start is not None and (sgn[i] != sgn[start] or i == len(sgn) - 1):
            ep.append((g.index[start], g.index[i], int(sgn[start])))
            start = i if sgn[i] != 0 else None
    for L in cfg["trading"]["leverage"]:
        n_liq = 0
        for t0, t1, sd in ep:
            t0 = cc.index[cc.index.searchsorted(t0)]
            n_liq += M.liquidation(p, t0, t1, sd, leg.moex_margin, L) is not None
        res[f"liquidations_L{L}"] = n_liq
    res["episodes"] = len(ep)
    return res, pd.DataFrame({"utc": g.index, "s": g["s"].to_numpy(), "d": g["d"].to_numpy(), "pos": pos})


def deviation_stats(c: pd.DataFrame, a, b, k: float) -> dict[str, float]:
    cc = c.loc[pd.Timestamp(a) - pd.Timedelta(hours=3): pd.Timestamp(b) + pd.Timedelta(hours=21)]
    x = cc["d"].abs().dropna()
    hl = M.half_lives(cc, k)
    hd = hl[hl["done"]]
    return {"abs_d_median_bps": float(x.median()), "abs_d_p90_bps": float(x.quantile(0.9)),
            "abs_d_p99_bps": float(x.quantile(0.99)), "sigma_median_bps": float(cc["sigma"].median()),
            "episodes": len(hl), "half_life_median_h": float(hl["hours"].median()) if len(hl) else np.nan,
            "half_life_median_done_h": float(hd["hours"].median()) if len(hd) else np.nan,
            "share_live_ge_1h": float((hl["hours"] >= 1).mean()) if len(hl) else np.nan,
            "ar1_half_life_h": M.ar1_half_life_h(cc)}


def _start(c: pd.DataFrame, a) -> pd.Timestamp:
    """Effective start: the later of `a` and the first MSK day with a valid deviation (E1b starts in 2023-07)."""
    first = c.loc[c["d"].notna(), "m_day"].min()
    return max(pd.Timestamp(a), pd.Timestamp(first)) if pd.notna(first) else pd.Timestamp(a)


def rule_block(tr_all, c, p, leg, cfg, a, b, rates, L) -> dict[str, Any]:
    """All rule metrics of one variant at leverage L over [a, b]."""
    a = _start(c, a)
    years = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
    cap, rf = leg.moex_margin + 1 / L, _rf(rates, a, b, leg.moex_margin, L)
    tr = tr_all
    used = _used(tr, a, b)
    out = {f"all_{k}": v for k, v in summarize(tr, years, cap, used, rf).items()}
    srt = tr.sort_values("net_bps", ascending=False) if not tr.empty else tr
    for n in cfg["criteria"]["C3"]["drop_best"]:
        out[f"excess_pp_without_best{n}"] = summarize(srt.iloc[n:], years, cap, used, rf)["excess_pp"]
    ev = _events(cfg)
    if not tr.empty:
        ent = pd.to_datetime(tr["entry_utc"])
        near = np.zeros(len(tr), bool)
        for _, d in ev:
            near |= (ent >= d - pd.Timedelta(days=10)).to_numpy() & (ent <= d + pd.Timedelta(days=10)).to_numpy()
        out["excess_pp_without_events"] = summarize(tr[~near], years, cap, used, rf)["excess_pp"]
        cp = counterparty(tr, p, leg, [d for k, d in ev if k != "pause_2022"])
        out["excess_pp_counterparty"] = summarize(cp, years, cap, used, rf)["excess_pp"]
        out["net_sum_bps_counterparty"] = float(cp["net_bps"].sum())
        daily = (tr.assign(day=pd.to_datetime(tr["exit_utc"]).dt.normalize()).groupby("day")["net_bps"].sum()
                 .reindex(pd.date_range(a, b), fill_value=0.0) / 1e4 / cap * 100)
        lo, hi = M.block_bootstrap(daily, cfg["criteria"]["bootstrap"]["n"], cfg["criteria"]["bootstrap"]["seed"])
        out["ci5_pp"], out["ci95_pp"] = lo - rf * used, hi - rf * used
    out["rf_pct"], out["used_share"], out["years"] = rf, used, years
    return out


def _variants(cfg) -> list[dict[str, Any]]:
    g = cfg["trading"]["rule_grid"]
    return [{"k": k, "exit_at_sigma": e, "time_stop_days": t} for k in g["k"] for e in g["exit_at_sigma"]
            for t in g["time_stop_days"]]


def _out_dir(tag: str) -> Path:
    d = RUNS3 / (pd.Timestamp.now("UTC").strftime("%Y%m%dT%H%M%SZ") + tag)
    d.mkdir(parents=True, exist_ok=True)
    return d


def dev(cfg, hashes, args) -> None:
    frozen = m3.check(hashes)
    a, b = cfg["periods"]["dev"]
    m3.control_guard(b, cfg)
    out = _out_dir("_dev")
    log_attempt("M3 dev", str(out), "started")
    inp = inputs(cfg)
    rates, tc = inp["rates"], cfg["trading"]
    rows_dev, rows_grid, rows_or, rows_reg, rows_L, rows_ev, chosen = [], [], [], [], [], [], {}
    for pair in ("E1", "E1b"):
        P = inp[pair]
        p = _cut(P["p"], cfg["periods"]["data_start"], b)
        m3.control_guard(p.index.max() + M.MSK - pd.Timedelta(hours=1), cfg)
        for var in ("median", "theo"):
            c = M.deviation(p, cfg["deviation"], var, P["carry"](p[p["common"]]) if var == "theo" else None)
            c.to_parquet(out / f"d_{pair}_{var}.parquet")
            rows_dev.append({"pair": pair, "variant": var, **deviation_stats(c, a, b, cfg["deviation"]["episode_k"])})
            o, path = oracle_eval(c, p, P["leg"], cfg, a, b, rates)
            path.to_parquet(out / f"oracle_path_{pair}_{var}.parquet")
            rows_or.append({"pair": pair, "variant": var, **o})
            for reg, (ra, rb) in cfg["periods"]["regimes"].items():
                o2, _ = oracle_eval(c, p, P["leg"], cfg, ra, rb, rates)
                rows_reg.append({"pair": pair, "variant": var, "who": "oracle", "regime": reg,
                                 "excess_pp_L5": o2["excess_pp_L5"], "conv_excess_pp_L5": o2["conv_excess_pp_L5"]})
            best = None
            for v in _variants(cfg):
                tr = evaluate_rule(c, p, P["leg"], v, cfg["trading"]["base_leverage"], a, b, rates, tc)
                s = rule_block(tr, c, p, P["leg"], cfg, a, b, rates, cfg["trading"]["base_leverage"])
                rows_grid.append({"pair": pair, "variant": var, **v, **s})
                if best is None or s["all_excess_pp"] > best[1]["all_excess_pp"]:
                    best = (v, s, tr)
            v, s, tr = best
            chosen[f"{pair}_{var}"] = v
            tr.to_csv(out / f"trades_{pair}_{var}.csv", index=False)
            for L in tc["leverage"]:
                trL = evaluate_rule(c, p, P["leg"], v, L, a, b, rates, tc)
                rows_L.append({"pair": pair, "variant": var, "L": L, **rule_block(trL, c, p, P["leg"], cfg, a, b, rates, L)})
            st = evaluate_rule(c, p, P["leg"], v, 5, a, b, rates, tc, cfg["costs"]["stress_mult"])
            rows_L.append({"pair": pair, "variant": var, "L": "5_costx1.5",
                           **rule_block(st, c, p, P["leg"], cfg, a, b, rates, 5)})
            for reg, (ra, rb) in cfg["periods"]["regimes"].items():
                trr = evaluate_rule(c, p, P["leg"], v, 5, ra, rb, rates, tc)
                s2 = rule_block(trr, c, p, P["leg"], cfg, ra, rb, rates, 5)
                rows_reg.append({"pair": pair, "variant": var, "who": "rule", "regime": reg,
                                 "excess_pp_L5": s2["all_excess_pp"], "conv_excess_pp_L5": s2["all_conv_excess_pp"],
                                 "trades": s2["all_trades"], "counterparty_pp": s2.get("excess_pp_counterparty")})
            rows_ev += event_rows(cfg, pair, var, c, p, path, tr, a, b)
    for name, rows in (("deviation", rows_dev), ("oracle", rows_or), ("rule_grid", rows_grid),
                       ("rule_chosen_by_L", rows_L), ("regimes", rows_reg), ("events", rows_ev)):
        pd.DataFrame(rows).to_csv(out / f"dev_{name}.csv", index=False)
    (out / "chosen.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"utc": now_utc(), "segment": "dev", "freeze": frozen, **hashes},
                                                  indent=1, ensure_ascii=False), encoding="utf-8")
    log_attempt("M3 dev", str(out), "done")
    print(out)


def event_rows(cfg, pair, var, c, p, path, tr, a, b) -> list[dict[str, Any]]:
    rows = []
    for name, d in _events(cfg):
        w0, w1 = d - pd.Timedelta(days=10), d + pd.Timedelta(days=10)
        if name == "pause_2022":
            w0, w1 = pd.Timestamp(cfg["events"][name]["date"]), pd.Timestamp(cfg["events"][name]["end"])
        cw = c.loc[w0:w1]
        pw = path[(path["utc"] >= w0) & (path["utc"] <= w1)]
        ow = float(np.nansum(pw["pos"].to_numpy()[:-1] * np.diff(pw["s"].to_numpy()))) if len(pw) > 1 else np.nan
        tw = tr[(pd.to_datetime(tr["entry_utc"]) >= w0) & (pd.to_datetime(tr["entry_utc"]) <= w1)] if not tr.empty else tr
        pr = p.loc[w0:w1]
        rows.append({"pair": pair, "variant": var, "event": name, "from": str(w0.date()), "to": str(w1.date()),
                     "in_segment": "dev" if w1 <= pd.Timestamp(b) else ("before dev" if w0 < pd.Timestamp(a) else "control"),
                     "max_abs_d_bps": float(cw["d"].abs().max()) if len(cw) else np.nan,
                     "max_abs_s_move_bps": float((cw["s"] - cw["s"].median()).abs().max()) if len(cw) else np.nan,
                     "moex_range_pct": float(100 * (pr["m_close"].max() / pr["m_close"].min() - 1)) if pr["m_close"].notna().any() else np.nan,
                     "ext_range_pct": float(100 * (pr["e_close"].max() / pr["e_close"].min() - 1)) if pr["e_close"].notna().any() else np.nan,
                     "oracle_gross_bps": ow, "rule_trades": len(tw),
                     "rule_net_bps": float(tw["net_bps"].sum()) if len(tw) else 0.0,
                     "rule_worst_bps": float(tw["net_bps"].min()) if len(tw) else np.nan})
    return rows


def open_holdout(cfg, hashes, args) -> None:
    """One time: chosen variants from the dev run are evaluated on the control segment."""
    frozen = m3.check(hashes)
    m3.open_holdout_once()
    dev_dir = sorted(RUNS3.glob("*_dev"))[-1]
    chosen = json.loads((dev_dir / "chosen.json").read_text(encoding="utf-8"))
    gate = json.loads((LOGS / "m3_gate.json").read_text(encoding="utf-8"))
    orc = pd.read_csv(dev_dir / "dev_oracle.csv").query("variant == 'median'").set_index("pair")
    dv = pd.read_csv(dev_dir / "dev_deviation.csv").query("variant == 'median'").set_index("pair")
    c2 = cfg["criteria"]["C2"]
    eligible = [x for x in ("E1", "E1b") if gate[x] and orc.at[x, f"excess_pp_L{c2['leverage']}"] >= c2["oracle_excess_pp_min"]
                and dv.at[x, "half_life_median_h"] >= c2["median_half_life_h_min"]]
    if not eligible:
        raise m3.HoldoutLocked("no pair passed C1 and C2 on dev: the control stays closed (NO-GO without control)")
    m3.HOLDOUT_M3.write_text(json.dumps({"utc": now_utc(), "dev_run": dev_dir.name, "chosen": chosen,
                                         "section_sha256": hashes["section_sha256"]}), encoding="utf-8")
    a, b = cfg["periods"]["control"]
    out = _out_dir("_control")
    log_attempt("M3 open-holdout", str(out), f"dev run {dev_dir.name}")
    inp = inputs(cfg)
    rates, tc = inp["rates"], cfg["trading"]
    rows, rows_or, rows_dev, rows_ev = [], [], [], []
    for pair in eligible:
        P = inp[pair]
        p = _cut(P["p"], cfg["periods"]["data_start"], b)
        for var in ("median", "theo"):
            c = M.deviation(p, cfg["deviation"], var, P["carry"](p[p["common"]]) if var == "theo" else None)
            v = chosen[f"{pair}_{var}"]
            rows_dev.append({"pair": pair, "variant": var, **deviation_stats(c, a, b, cfg["deviation"]["episode_k"])})
            o, path = oracle_eval(c, p, P["leg"], cfg, a, b, rates)
            rows_or.append({"pair": pair, "variant": var, **o})
            tr = pd.DataFrame()
            for L in tc["leverage"]:
                trL = evaluate_rule(c, p, P["leg"], v, L, a, b, rates, tc)
                rows.append({"pair": pair, "variant": var, **v, "L": L, **rule_block(trL, c, p, P["leg"], cfg, a, b, rates, L)})
                if L == 5:
                    tr = trL
                    trL.to_csv(out / f"trades_{pair}_{var}.csv", index=False)
            st = evaluate_rule(c, p, P["leg"], v, 5, a, b, rates, tc, cfg["costs"]["stress_mult"])
            rows.append({"pair": pair, "variant": var, **v, "L": "5_costx1.5", **rule_block(st, c, p, P["leg"], cfg, a, b, rates, 5)})
            rows_ev += event_rows(cfg, pair, var, c, p, path, tr, a, b)
    for name, r in (("rule", rows), ("oracle", rows_or), ("deviation", rows_dev), ("events", rows_ev)):
        pd.DataFrame(r).to_csv(out / f"control_{name}.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({"utc": now_utc(), "segment": "control", "dev_run": dev_dir.name,
                                                   "freeze": frozen, **hashes}, indent=1, ensure_ascii=False), encoding="utf-8")
    log_attempt("M3 open-holdout", str(out), "done")
    print(out)


def daily_reference(cfg, hashes, args) -> None:
    """E2/E3 reference only: daily MOEX price at 16:30 UTC vs FRED daily; d = s - median of previous 20 days."""
    rows = []
    specs = {"E2": ("BR", None, "DCOILBRENTEU"), "E3": ("Si", "CR", "DEXCHUS")}
    for pair, (n1, n2, fred) in specs.items():
        m = _moex(n1)
        if n2:
            m = M.cross_usdcny(m, _moex(n2))
        m = m[m["traded"]] if "traded" in m else m
        at = m[(m.index.hour == 16) & (m.index.minute <= 30)].groupby(lambda t: t.normalize()).last()
        f = pd.read_parquet(M3_CLEAN / f"fred_{fred}.parquet").set_index("date").iloc[:, 0]
        j = pd.concat([at["close"], f], axis=1, keys=["moex", "ext"]).dropna()
        s = 1e4 * np.log(j["moex"] / j["ext"])
        d = s - s.shift(1).rolling(20, min_periods=10).median()
        for seg, (sa, sb) in (("dev", cfg["periods"]["dev"]), ("control", cfg["periods"]["control"])):
            x = d.loc[sa:sb].dropna()
            phi = np.polyfit(x.to_numpy()[:-1], x.to_numpy()[1:], 1)[0] if len(x) > 20 else np.nan
            rows.append({"pair": pair, "segment": seg, "days": len(x), "abs_d_median_bps": float(x.abs().median()),
                         "abs_d_p90_bps": float(x.abs().quantile(0.9)), "abs_d_p99_bps": float(x.abs().quantile(0.99)),
                         "ar1_phi_daily": float(phi),
                         "half_life_days": float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(REPORTS / "M3_daily_reference.csv", index=False)
    log_attempt("M3 daily-reference", "reports/M3_daily_reference.csv", "descriptive")
    print(t)


def hashes(cfg, hashes_, args) -> None:
    before = json.loads((LOGS / "m1m2_hashes_before_M3_normalized.json").read_text(encoding="utf-8"))
    bad = [f for f, h in before.items() if not Path(ROOT / f).exists()
           or hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"")).hexdigest() != h]
    (LOGS / "m1m2_hashes_after_M3.txt").write_text(f"{now_utc()} checked {len(before)} files, changed: {bad}\n", encoding="utf-8")
    print(len(before), "files checked; changed:", bad)
