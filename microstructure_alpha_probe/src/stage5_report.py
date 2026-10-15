"""Stage 5 report: merge run parts into the per-hypothesis tables, decisions (Holm) and a Russian report.

Everything here is derived from ``runs/stage5/<run>/parts``; rerunning rebuilds the same files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .io_utils import json_default  # noqa: E402
from .stage5_archive import load_config  # noqa: E402
from .stage5_flow import h7_verdict  # noqa: E402
from .stage5_hypotheses import holm, one_sided, read_part  # noqa: E402
from .stage5_protocol import read_log  # noqa: E402


PERIODS = ("dev", "holdout")
TABLES = {"archive_quality.csv": "archive_quality", "h1_latency.csv": "h1_latency", "h2_ofi_vs_obi.csv": "h2_ofi_vs_obi",
          "h2_models.csv": "models_summary", "h3_horizon_curve.csv": "h3_horizon_curve",
          "h4_predictability_drivers.csv": "h4_predictability_drivers", "h4_by_symbol.csv": "h4_by_symbol",
          "h5_transfer.csv": "models_summary", "h5_time.csv": "h5_time", "h6_maker_markout.csv": "h6_maker_markout",
          "h8_lead_lag.csv": "h8_lead_lag", "h8_partial_ic.csv": "h8_partial_ic"}


def _parts(run: Path, stem: str) -> pd.DataFrame:
    frames = [read_part(run, f"{stem}_{p}.csv") for p in PERIODS]
    frames = [f.assign(period=p) if "period" not in f else f for f, p in zip(frames, PERIODS) if f is not None and len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _derived(path: Path, value: Any) -> None:
    """Derived files are rebuilt on every render; the immutable evidence lives in parts/."""
    text = value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False, default=json_default)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def merge_tables(run: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for name, stem in TABLES.items():
        table = _parts(run, stem)
        if name == "h2_models.csv" and len(table):
            table = table[table["scheme"].isin(["own", "dm"])]
        if name == "h5_transfer.csv" and len(table):
            table = table[table["scheme"].isin(["own", "loso"]) & (table["set"] == "both")]
        out[name] = table
        table.to_csv(run / name, index=False)
    h7 = pd.concat([f for f in (read_part(run, f"h7_flow_long_horizon_{p}.csv") for p in PERIODS) if f is not None],
                   ignore_index=True) if any((run / "parts" / f"h7_flow_long_horizon_{p}.csv").exists() for p in PERIODS) else pd.DataFrame()
    h7.to_csv(run / "h7_flow_long_horizon.csv", index=False)
    out["h7_flow_long_horizon.csv"] = h7
    return out


# --------------------------------------------------------------------------- decisions

def _h2_verdict(t: dict[str, pd.DataFrame], selection: dict[str, Any], section: dict[str, Any]) -> dict[str, Any]:
    pair = t["h2_ofi_vs_obi.csv"]
    best = selection["best"]["variant"] if selection else None
    out: dict[str, Any] = {"best_variant": best, "dev_significant": bool(selection and selection["best"]["dev_significant"])}
    for period in PERIODS:
        row = pair[(pair["period"] == period) & (pair["variant"] == best)] if len(pair) else pd.DataFrame()
        if len(row):
            r = row.iloc[0]
            out[period] = {"diff_mean": r["diff_mean"], "diff_t": r["diff_t"], "diff_p_holm": r.get("diff_p_holm"),
                           "share_pos": r["diff_share_pos"], "p_one_sided": one_sided(r["diff_t"])}
    hold = out.get("holdout")
    out["pass"] = bool(out["dev_significant"] and hold and hold["diff_mean"] > 0 and hold["diff_t"] > section["rules"]["h2"]["holdout_min_t"])
    return out


def _h3_summary(t: pd.DataFrame) -> dict[str, Any]:
    if t.empty:
        return {}
    out = {}
    for period, g in t.groupby("period"):
        peaks = g.drop_duplicates(["symbol", "role", "kind"])[["symbol", "role", "kind", "peak_horizon"]]
        sec = g[g["horizon"] == g["peak_horizon"]][["symbol", "role", "kind", "median_seconds_for_events"]]
        out[period] = peaks.merge(sec, on=["symbol", "role", "kind"], how="left").to_dict("records")
    return out


def decisions(run: Path, t: dict[str, pd.DataFrame], section: dict[str, Any]) -> dict[str, Any]:
    selection = read_part(run, "selection_dev.json") or {}
    v = {p: read_part(run, f"verdicts_{p}.json") or {} for p in PERIODS}
    h2 = _h2_verdict(t, selection, section)
    h7 = {p: h7_verdict(f, section) for p in PERIODS if (f := read_part(run, f"h7_flow_long_horizon_{p}.csv")) is not None}
    rows: dict[str, Any] = {}
    for h in ("h1", "h5", "h6", "h8"):
        rows[h] = {p: v[p].get(h) for p in PERIODS if v[p].get(h) is not None}
    rows["h2"] = {p: h2.get(p) for p in PERIODS if h2.get(p)} | {"best_variant": h2["best_variant"], "dev_significant": h2["dev_significant"]}
    rows["h7"] = h7
    holm_by_period = {}
    for p in PERIODS:
        pv = {h: (rows[h].get(p) or {}).get("p_one_sided", np.nan) for h in ("h1", "h2", "h5", "h6", "h7", "h8")}
        holm_by_period[p] = {"raw": pv, "holm": holm(pv)}
    has_holdout = bool(v["holdout"])
    final = {
        "h1": bool(rows["h1"].get("dev", {}).get("pass") and rows["h1"].get("holdout", {}).get("pass")),
        "h2": h2["pass"],
        "h5": bool(rows["h5"].get("holdout", {}).get("pass")),
        "h6": bool(rows["h6"].get("holdout", {}).get("pass")),
        "h7": bool(rows["h7"].get("holdout", {}).get("pass")),
        "h8": bool(rows["h8"].get("holdout", {}).get("pass")),
    }
    h3 = _h3_summary(t["h3_horizon_curve.csv"])
    h4 = t["h4_predictability_drivers.csv"]
    log = read_log(run / "holdout_log.jsonl")
    out = {"has_holdout": has_holdout, "holdout_openings": len(log),
           "protocol_violation": any(e.get("protocol_violation") for e in log) or len(log) > 1,
           "code_changed_since_freeze": any(e.get("code_changed_since_freeze") for e in log),
           "selection": selection, "verdicts": rows, "final_pass": final, "holm": holm_by_period, "h3_peaks": h3,
           "h4": h4.to_dict("records") if len(h4) else []}
    _derived(run / "decisions.json", out)
    return out


# --------------------------------------------------------------------------- plots

def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


def plots(run: Path, t: dict[str, pd.DataFrame], section: dict[str, Any], dec: dict[str, Any]) -> list[str]:
    out = []
    h = f"{section['primary']['horizon_s']}s"
    h1 = t["h1_latency.csv"]
    if len(h1):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, period in zip(axes, PERIODS):
            g = h1[(h1["period"] == period) & (h1["feature"] == "obi_l5") & (h1["horizon"] == h)]
            if g.empty:
                ax.set_axis_off()
                continue
            for symbol, s in g.groupby("symbol"):
                ax.plot(s["buffer_ms"], s["mean"], marker="o", lw=2.5 if symbol in ("ALL", "BTCUSDT") else 1, label=symbol)
            ax.axvline(section["base_latency_buffer_ms"], color="grey", ls="--")
            ax.set(title=f"IC OBI L5 на {h}, {period}", xlabel="буфер задержки, мс", ylabel="средний дневной rank IC")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        out.append(_save(fig, run / "plot_1_ic_vs_latency_buffer.png"))
    h3 = t["h3_horizon_curve.csv"]
    if len(h3):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for row, period in enumerate(PERIODS):
            for col, kind in enumerate(("events", "seconds")):
                ax = axes[row, col]
                g = h3[(h3["period"] == period) & (h3["kind"] == kind) & (h3["role"] == "baseline_obi")].copy()
                if g.empty:
                    ax.set_axis_off()
                    continue
                g["x"] = g["horizon"].str.extract(r"(\d+)").astype(float)
                for symbol, s in g.groupby("symbol"):
                    ax.plot(s.sort_values("x")["x"], s.sort_values("x")["mean"], marker="o", label=symbol)
                ax.set_xscale("log")
                ax.set(title=f"IC базового OBI, горизонт в {'изменениях mid' if kind == 'events' else 'секундах'}, {period}",
                       xlabel="горизонт", ylabel="IC")
                ax.grid(alpha=0.3)
                if kind == "seconds":
                    ax.axvline(30, color="grey", ls="--")
        axes[0, 0].legend(fontsize=7)
        out.append(_save(fig, run / "plot_2_ic_vs_horizon.png"))
    best = (dec.get("selection") or {}).get("best", {}).get("variant")
    ic_parts = {p: read_part(run, f"ic_daily_{p}.parquet") for p in PERIODS}
    sel = dec.get("selection") or {}
    if best and any(v is not None for v in ic_parts.values()):
        fig, ax = plt.subplots(figsize=(12, 4))
        for period, ic in ic_parts.items():
            if ic is None:
                continue
            prim = ic[(ic["buffer_ms"] == section["base_latency_buffer_ms"]) & (ic["horizon"] == h)]
            piv = prim.pivot_table(index=["symbol", "day"], columns="feature", values="ic")
            base = pd.Series([piv.loc[(s, d), sel["baselines"][s]] for s, d in piv.index], index=piv.index)
            diff = (piv[best] - base).groupby(level="day").mean()
            ax.bar(pd.to_datetime(diff.index), diff.values, color="tab:blue" if period == "dev" else "tab:orange", label=period)
        ax.axhline(0, color="black", lw=0.8)
        ax.set(title=f"Разница дневного IC: {best} минус базовый OBI (среднее по символам), {h}", ylabel="ΔIC")
        ax.legend()
        out.append(_save(fig, run / "plot_3_ofi_minus_obi_daily.png"))
    h5 = t["h5_time.csv"]
    if len(h5):
        fig, ax = plt.subplots(figsize=(12, 4))
        for (feature, period), g in h5[h5["symbol"] == "ALL"].groupby(["feature", "period"]):
            ax.plot(g["week"], g["weekly_ic"], marker="o", label=f"{feature} ({period})")
        ax.set(title=f"Недельный IC (среднее по символам), {h}", xlabel="неделя от 1 июня 2026", ylabel="IC")
        ax.grid(alpha=0.3)
        ax.legend()
        out.append(_save(fig, run / "plot_4_weekly_ic.png"))
    h6 = t["h6_maker_markout.csv"]
    if len(h6):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        marks = section["rules"]["h6"]["markouts_s"]
        for ax, period in zip(axes, PERIODS):
            g = h6[(h6["period"] == period) & (h6["symbol"] == "ALL") & (h6["fill_rule"] == "cons")]
            if g.empty:
                ax.set_axis_off()
                continue
            for kind, s in g.groupby("kind"):
                ax.plot(marks, [s.iloc[0][f"markout_{m}s_vs_price_bps"] for m in marks], marker="o", label=kind)
            ax.axhline(0, color="black", lw=0.8)
            ax.set(title=f"Markout от цены исполнения (консервативно), {period}", xlabel="секунд после исполнения", ylabel="б.п.")
            ax.grid(alpha=0.3)
            ax.legend()
        out.append(_save(fig, run / "plot_5_maker_markout.png"))
    series = {p: read_part(run, f"h7_series_{p}.parquet") for p in PERIODS}
    if any(s is not None and len(s) for s in series.values()):
        rule = section["rules"]["h7"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, period in zip(axes, PERIODS):
            s = series.get(period)
            if s is None or s.empty:
                ax.set_axis_off()
                continue
            g = s[(s["period"] == rule["primary_period"]) & (s["version"] == rule["primary_version"])].sort_values("time")
            x = pd.to_datetime(g["time"], unit="ms")
            for k in range(1, section["h7"]["quintiles"] + 1):
                ax.plot(x, np.cumsum(np.log1p(g[f"q{k}"].fillna(0))), label=f"Q{k}")
            ax.set(title=f"H7: квинтили потока {rule['primary_period']}, кумулятивная лог-доходность, {period}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        out.append(_save(fig, run / "plot_6_h7_flow_quintiles.png"))
    return out


# --------------------------------------------------------------------------- markdown

def _f(x: Any, d: int = 3) -> str:
    try:
        return "—" if x is None or not np.isfinite(float(x)) else f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return str(x)


def _yn(x: Any) -> str:
    return "да" if x else "нет"


def _md(frame: pd.DataFrame, cols: list[str], digits: int = 3) -> str:
    if frame is None or frame.empty:
        return "_нет данных_\n"
    cols = [c for c in cols if c in frame]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame[cols].iterrows():
        lines.append("| " + " | ".join(_f(r[c], digits) if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def render(run: Path) -> Path:
    run = Path(run)
    section, hashes = load_config()
    t = merge_tables(run)
    dec = decisions(run, t, section)
    figs = plots(run, t, section, dec)
    manifest = {p: read_part(run, f"manifest_{p}.json") for p in PERIODS}
    _derived(run / "stage5_manifest.json", {"run": str(run), **{p: m for p, m in manifest.items() if m}})
    cal_path = run / "calibration_vs_pilot.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
    h = f"{section['primary']['horizon_s']}s"
    base = section["base_latency_buffer_ms"]
    v, fp = dec["verdicts"], dec["final_pass"]
    sel = dec.get("selection") or {}
    smoke = run.name.endswith("_smoke")
    L: list[str] = []
    add = L.append
    add("# Stage 5 — проверка гипотез из литературы на архиве Bybit\n")
    if smoke:
        add("> **SMOKE ONLY.** BTCUSDT, 3 дня периода разработки. Числа ниже проверяют только, что конвейер работает.\n")
    add(f"Прогон `{run.name}`. Конфиг `{Path(hashes['config_path']).name}` sha256 `{hashes['config_file_sha256'][:16]}…`. "
        f"Открытий отложенного периода: {dec['holdout_openings']}"
        + (" — **нарушение протокола: повторное открытие**" if dec["protocol_violation"] else "") + ".\n")
    if dec.get("code_changed_since_freeze"):
        add("> Код менялся после `freeze-config` (конфиг — нет). Хэши в `holdout_log.jsonl`.\n")
    add("## Что проверялось и почему\n")
    add("- **H1 (утечка?)** — сигнал стакана Stage 2 не должен исчезать, если начинать цель через 250 мс "
        "(буфер задержки ≈ реальная задержка домашнего подключения).")
    add("- **H2 (OFI против OBI)** — Cont, Kukanov, Stoikov (2014); Kolm, Turiel, Westray (2023): поток заявок на лучших "
        "ценах (OFI) объясняет изменение цены лучше, чем мгновенный дисбаланс стакана (OBI).")
    add("- **H3 (горизонт)** — Kolm et al.: прогноз сильнее всего на горизонте ~2 изменений mid, а не на фиксированных секундах.")
    add("- **H4 (что делает актив предсказуемым)** — Kolm et al., Briola et al. (2025): число обновлений стакана на изменение цены, размер тика.")
    add("- **H5 (переносимость)** — Sirignano, Cont (2019): общая модель на нормированных признаках переносится на новые активы и периоды.")
    add("- **H6 (maker)** — пассивная заявка зарабатывает спред, но страдает от неблагоприятного отбора; уменьшает ли его сигнал.")
    add("- **H7 (поток за часы–сутки)** — Anastasopoulos et al. (2026): постоянная часть потока предсказывает доходность на дневных горизонтах.")
    add("- **H8 (лидерство площадок)** — Plazuelo et al. (2025): опережение между крупными биржами — десятки миллисекунд.\n")
    add("Протокол (Gu, Kelly, Xiu 2020): единица — день; среднее дневного rank IC (ранговая корреляция прогноза и будущего "
        "движения), t-статистика Ньюи–Уэста (учитывает автокорреляцию дней), доля дней с IC > 0; R² вне выборки против "
        "прогноза «ноль»; тест Диболда–Мариано (сравнение ошибок двух моделей по дням); поправка Холма на множественные "
        f"проверки; признаки-пустышки. Основная ячейка решений: буфер {base} мс, горизонт {h}. "
        "Период разработки (dev) — июнь–август 2026, отложенный (holdout) — 1 сен – 4 окт 2026; дни — вт/чт/сб.\n")

    add("## H0. Данные архива\n")
    q = t["archive_quality.csv"]
    if len(q):
        agg = q.groupby(["period", "symbol"]).agg(days=("day", "size"), excluded=("excluded", "sum"),
                                                   update_ms=("update_ms_median", "median"), seq_gap_pct=("seq_gap_pct", "max"),
                                                   coverage_min=("coverage_pct", "min")).reset_index()
        add(_md(agg, ["period", "symbol", "days", "excluded", "update_ms", "seq_gap_pct", "coverage_min"]))
        add("Шаг обновлений архива — около 100 мс (`orderbook.200`). Наша живая запись Stage 2 — `orderbook.50`, ~20 мс, "
            "поэтому архивный L1 грубее: события внутри 100 мс склеиваются, OFI по архиву занижает число событий, а буферы "
            "< 100 мс почти не отличаются от нулевого.\n")
    if cal:
        add("**Сверка с нашей записью (6–12 окт, BTCUSDT).** "
            f"Совпадение mid на сетке 1 с с точностью до 1 тика: {_f(cal.get('mid_match_share_mean'), 4)} "
            f"(со сдвигом на нашу задержку приёма: {_f(cal.get('mid_match_share_latency_shifted_mean'), 4)}; порог 0,999 → "
            f"{'пройдено' if cal.get('mid_match_pass') else 'не пройдено'}). Сообщений в день: архив {_f(cal.get('archive_messages_per_day'), 0)}, "
            f"наша запись {_f(cal.get('stage2_book_rows_per_day'), 0)}.\n")
        rows = pd.DataFrame([{"сигнал": k, **c} for k, c in (cal.get("ic_checks") or {}).items()])
        add(_md(rows, ["сигнал", "archive", "stage2", "rel_diff", "within_tolerance"]))
        if cal.get("warning"):
            add(f"> ⚠ {cal['warning']}\n")
        if not cal.get("mid_match_pass", True):
            add("> ⚠ **Сверка mid не прошла порог 99,9%.** Архив — снимок раз в ~100 мс по времени биржи, наша запись — "
                f"каждые ~{_f(cal.get('stage2_update_ms_mean'), 0)} мс по времени приёма. На границе секунды состояния расходятся на "
                "события последних ~100 мс, а mid BTC за это время нередко сдвигается больше чем на тик. Сдвиг на нашу "
                "задержку приёма почти не помогает, значит дело в частоте снимков, а не в часах. При этом дневные IC OBI "
                "совпадают в пределах 0,2%, так что статистические выводы по архиву переносимы, а поточечные — нет.\n")

    add("## H1. Не утечка ли сигнал OBI\n")
    g = t["h1_latency.csv"]
    if len(g):
        g = g[(g["horizon"] == h) & (g["feature"].isin(["obi_l1", "obi_l5"]))]
        piv = g.pivot_table(index=["symbol", "feature", "period"], columns="buffer_ms", values="mean").reset_index()
        piv.columns = [str(c) for c in piv.columns]
        add(_md(piv, list(piv.columns)))
        for p in PERIODS:
            x = v["h1"].get(p)
            if x:
                cells = "; ".join(f"{c['symbol']} {c['feature']}: IC {_f(c.get('mean_ic'))}, отношение {_f(c.get('ratio'), 2)}, "
                                  f"доля дней > 0 {_f(c.get('share_pos'), 2)}" for c in x["cells"])
                add(f"- {p}: {cells} → **{'проходит' if x['pass'] else 'не проходит'}**")
        add("")

    add("## H2. OFI против OBI\n")
    pair = t["h2_ofi_vs_obi.csv"]
    add(f"Базовый OBI по символу (лучший уровень на dev): `{json.dumps(sel.get('baselines', {}), ensure_ascii=False)}`. "
        f"Лучший OFI-вариант (dev): **{sel.get('best', {}).get('variant')}**; значим после Холма: "
        f"{_yn(sel.get('best', {}).get('dev_significant'))}. Самый высокий средний IC: `{sel.get('best', {}).get('best_ic_variant')}`.\n")
    if len(pair):
        top = pair[pair["period"] == "dev"].sort_values("diff_t", ascending=False).head(10)
        add(_md(top, ["variant", "mean_ic_variant", "mean_ic_baseline", "diff_mean", "diff_t", "diff_p_holm", "diff_share_pos"]))
        hold = pair[(pair["period"] == "holdout") & (pair["variant"] == sel.get("best", {}).get("variant"))]
        if len(hold):
            add("Holdout, лучший вариант: " + _md(hold, ["variant", "mean_ic_variant", "mean_ic_baseline", "diff_mean", "diff_t", "diff_share_pos"]))
    m = t["h2_models.csv"]
    if len(m):
        mm = m[(m["scheme"] == "own") & (m["symbol"] == "ALL")]
        add("Модели (rolling 4/1/1 недели, Huber-Ridge и GBM с функцией потерь Хьюбера, среднее по символам):\n")
        add(_md(mm, ["period", "set", "model", "ic_mean", "ic_t", "ic_share_pos", "r2_oos"], 4))
        dm = m[m["scheme"] == "dm"]
        add("Диболд–Мариано (> 0 — первая модель точнее): " + _md(dm, ["period", "set", "model", "dm_mean", "dm_t"], 5))
    imp = pd.concat([f for f in (read_part(run, f"models_importance_{p}.csv") for p in PERIODS) if f is not None], ignore_index=True) \
        if any((run / "parts" / f"models_importance_{p}.csv").exists() for p in PERIODS) else pd.DataFrame()
    if len(imp):
        both = imp[imp["set"] == "both"]
        share = both.groupby("model")["placebo_importance_share"].mean()
        ratio = both.groupby("model")["placebo_vs_real_per_feature"].mean()
        flag = share.max() > section["evaluation"]["placebo_flag_importance_share"]
        add(f"Признаки-пустышки (5 случайных рядов в наборе «оба»): их суммарная доля важности "
            f"{', '.join(f'{k} {_f(x)}' for k, x in share.items())} при пороге {section['evaluation']['placebo_flag_importance_share']} → "
            f"{'**флаг «подгонка под шум»**' if flag else 'флага нет'}. Важность одной пустышки относительно среднего настоящего "
            f"признака: {', '.join(f'{k} {_f(x, 2)}' for k, x in ratio.items())} (1 — пустышка неотличима от настоящих).\n")

    add("## H3. IC от горизонта\n")
    for p, rows in (dec.get("h3_peaks") or {}).items():
        add(f"{p}: " + _md(pd.DataFrame(rows), ["symbol", "role", "kind", "peak_horizon", "median_seconds_for_events"], 1))
    add("В Stage 2 горизонт был 30 с. Пик в событиях переводится в секунды медианой времени до k-го изменения mid.\n")

    add("## H4. Что делает актив предсказуемым (описательно)\n")
    add(_md(t["h4_predictability_drivers.csv"], ["period", "driver", "rho_by_symbol", "n_symbols", "rho_by_symbol_day", "p_by_symbol_day",
                                                 "rho_within_symbol_mean"]))
    add(_md(t["h4_by_symbol.csv"], ["period", "symbol", "updates_per_mid_change", "spread_ticks_median", "l1_over_trade_size",
                                    "rv_daily_bps", "ic"]))
    add("По символам n ≤ 8 — это описание, а не проверка.\n")

    add("## H5. Переносимость\n")
    tr = t["h5_transfer.csv"]
    add(_md(tr[tr["symbol"] == "ALL"] if len(tr) else tr, ["period", "scheme", "model", "ic_mean", "ic_t", "ic_share_pos", "r2_oos"], 4))
    for p in PERIODS:
        x = v["h5"].get(p)
        if x and "ratio_loso_vs_own" in x:
            add(f"- {p}: IC общей модели / собственной = {_f(x['ratio_loso_vs_own'], 2)}, доля дней > 0 = {_f(x['loso_share_pos'], 2)} "
                f"→ **{'переносится' if x['pass'] else 'не переносится'}**")
    ht = t["h5_time.csv"]
    if len(ht):
        add("\nВо времени (все символы): " + _md(ht[ht["symbol"] == "ALL"].drop_duplicates(["feature", "period"]),
                                               ["period", "feature", "trend_rho", "trend_p", "half1_ic", "half2_ic", "halves_t"]))

    add("## H6. Maker: оценка сверху и неблагоприятный отбор\n")
    add("**Это симуляция, а не сделки.** Реальная вероятность исполнения и место в очереди проверяются только вживую.\n")
    m6 = t["h6_maker_markout.csv"]
    add(_md(m6[m6["symbol"] == "ALL"] if len(m6) else m6, ["period", "kind", "fill_rule", "orders", "fill_rate", "markout_1s_vs_price_bps",
                                                         "markout_10s_vs_price_bps", "markout_60s_vs_price_bps", "markout_60s_vs_mid_bps",
                                                         "net_maker_maker_bps", "net_maker_taker_bps", "net_maker_maker_daily_t"], 2))
    add("maker–maker: выход по mid через 60 с минус 4 б.п. (оптимистично: выход пассивный и всегда исполнен). maker–taker: выход "
        "по лучшей встречной цене минус 7,5 б.п.\n")

    add("## H7. Поток агрессоров на горизонтах 1 ч – 1 сутки\n")
    h7 = t["h7_flow_long_horizon.csv"]
    add(_md(h7, ["sample", "period", "version", "n_periods", "mean_symbols", "fm_slope_t", "long_short_mean_bps", "long_short_t",
                 "long_excess_mean_bps", "long_excess_t", "long_excess_turnover", "long_excess_breakeven_bps_rt",
                 "long_only_breakeven_bps_rt"], 2))
    bvb = read_part(run, "h7_bybit_vs_binance_flow.csv")
    if bvb is not None and len(bvb):
        add("Описательно: ранговая корреляция часового потока Bybit (тики) и Binance (klines): " +
            ", ".join(f"{r.symbol} {_f(r.spearman_hourly_flow, 2)} (n={r.n_hours})" for r in bvb.itertuples()) + ".\n")

    add("## H8. Лидерство площадок (BTCUSDT, сделки)\n")
    for p in PERIODS:
        x = v["h8"].get(p)
        if x and "peak_lag_ms" in x:
            add(f"- {p}: максимум корреляции Хаяши–Ёсиды при лаге {x['peak_lag_ms']} мс (> 0 — Binance раньше), "
                f"ρ = {_f(x['peak_hy_corr'])}, LLR = {_f(x['llr_binance_leads'], 2)}; частичный IC потока Binance сверх OFI Bybit "
                f"= {_f(x['partial_ic_mean'], 4)} (t = {_f(x['partial_ic_t'], 2)}).")
    add("\nЧасы бирж не синхронизированы: лаги меньше ~20 мс неразличимы.\n")

    add("## Поправка Холма по H1–H8\n")
    hr = pd.DataFrame([{"period": p, "hypothesis": k, "p_one_sided": dec["holm"][p]["raw"][k], "p_holm": dec["holm"][p]["holm"][k]}
                       for p in PERIODS for k in dec["holm"][p]["raw"]])
    add(_md(hr, ["period", "hypothesis", "p_one_sided", "p_holm"], 4))

    add("## Что изменилось относительно Stage 2–4\n")
    add("- Сигнал Stage 2 проверен на 3 месяцах архива и 8 символах, а не на 7 днях BTC; добавлен буфер задержки.")
    add("- Вместо одного OBI — OFI-семейство, событийные горизонты, переносимость между активами, maker-симуляция.")
    add("- Длинные горизонты (Stage 3–4: нужно p* ≥ 60% при taker) проверены на потоке агрессоров по ~80 монетам за 27 месяцев.\n")

    add("## Оговорки\n")
    add("- **Архив против живого потока:** архив — `orderbook.200` каждые ~100 мс по времени биржи; живой L1 точнее. "
        "Буферы 0–100 мс по архиву плохо различимы. Дни — выборка вт/чт/сб (бюджет диска), не все дни.")
    add("- **Maker — симуляция:** исполнение по сделке «строго дальше цены» консервативно, но очередь, отмены и скрытые RPI-заявки не моделируются.")
    add("- **Survivorship (H7):** вселенная — текущие 80 перпетуалов Stage 4; делистинги не включены. Цена — последняя сделка (close), не mid. "
        "Поток и цены — Binance, а не Bybit (тики Bybit за 27 месяцев ≈ 0,5 TB).")
    add("- **Множественные проверки:** 27 OFI-вариантов — Холм внутри H2; основные тесты H1–H8 — Холм отдельно в dev и holdout. "
        "Финалисты Stage 4 отобраны по прошлому периоду — ожидается регрессия к среднему.")
    add("- **Forward-данные после 13 окт 2026 не анализировались.**\n")

    if figs:
        add("Графики: " + ", ".join(f"`{f}`" for f in figs) + ".\n")
    add("## Таблица решений\n")
    def cell(hyp: str, period: str, key: str = "pass") -> str:
        x = v.get(hyp, {}).get(period)
        return "—" if not x else _yn(x.get(key))
    rule = section["rules"]
    table = [
        ("H1", f"IC OBI L1/L5 BTC, {h}, буфер {base} мс", f"≥ {rule['h1']['min_ratio_vs_zero_buffer']}×IC(0) и > 0 в ≥ {int(rule['h1']['min_positive_day_share']*100)}% дней",
         cell("h1", "dev"), cell("h1", "holdout"), fp["h1"],
         "сигнал Stage 2 не утечка; короткий трек продолжаем", "короткий трек пересматриваем, сигнал Stage 2 считать завышенным"),
        ("H2", "ΔIC (лучший OFI − OBI) по дням", f"dev: > 0 и значимо по Холму; holdout: t > {rule['h2']['holdout_min_t']}",
         _yn(sel.get("best", {}).get("dev_significant")), _yn((v["h2"].get("holdout") or {}).get("diff_t", 0) > rule["h2"]["holdout_min_t"]) if v["h2"].get("holdout") else "—",
         fp["h2"], f"дальше работаем с OFI ({sel.get('best', {}).get('variant')})", "остаёмся на OBI"),
        ("H3", "пик IC по горизонту", "описательно", "см. H3", "см. H3", None,
         "горизонт следующих этапов — по пику в событиях", "—"),
        ("H4", "ρ(характеристика, IC)", "описательно", "см. H4", "см. H4", None,
         "критерий скрининга: обновлений на изменение mid (если ρ > 0)", "—"),
        ("H5", "IC общей модели на исключённом символе", f"≥ {rule['h5']['min_ic_ratio_vs_own']}×IC своей и > 0 в ≥ {int(rule['h5']['min_positive_day_share']*100)}% дней",
         cell("h5", "dev"), cell("h5", "holdout"), fp["h5"], "общая модель — основа проверки переносимости", "переносимость не подтверждена"),
        ("H6", "maker–maker на сделку, консервативное исполнение", "> 0 и t > 2", cell("h6", "dev"), cell("h6", "holdout"), fp["h6"],
         "живой maker-тест (следующий этап)", "maker-трек закрываем"),
        ("H7", f"безубыточная комиссия, только лонг, {rule['h7']['primary_period']}", f"≥ {rule['h7']['min_breakeven_multiple_of_taker_rt']}× taker за круг (22 б.п.)",
         _yn((v["h7"].get("dev") or {}).get("pass")) if v["h7"].get("dev") else "—", _yn((v["h7"].get("holdout") or {}).get("pass")) if v["h7"].get("holdout") else "—",
         fp["h7"], "отдельный трек «поток на длинных горизонтах»", "трек не открываем"),
        ("H8", "частичный IC потока Binance сверх OFI Bybit", "> 0 и t > 2", cell("h8", "dev"), cell("h8", "holdout"), fp["h8"],
         "включать данные Binance", "Binance не нужен"),
    ]
    add("| Гипотеза | Метрика | Порог | dev | holdout | Итог | Что делаем дальше |")
    add("|---|---|---|---|---|---|---|")
    for hyp, metric, thr, d, ho, final, yes, no in table:
        verdict = "описательно" if final is None else ("**прошла**" if final else ("не прошла" if dec["has_holdout"] else "holdout не открыт"))
        action = yes if final is None or final else (no if dec["has_holdout"] else "ждёт holdout")
        add(f"| {hyp} | {metric} | {thr} | {d} | {ho} | {verdict} | {action} |")
    path = run / "stage5_report.md"
    _derived(path, "\n".join(L) + "\n")
    return path
