"""Step 4: economic ceiling of spot-long / perp-short carry on the funding actually paid.

Notional N = 1 per symbol, capital = N (1 + 1/L). Funding at each settlement inside a holding:
rate x mark/P0 (the short perp has N/P0 contracts). Basis: S1/S0 - P1/P0 (equal money on both legs).
Costs: 4 trades, fee per leg/side + slippage on taker legs. All decisions use data <= t, execution at t+1min.
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import CLEAN, FIG, LOGS, REPORTS, log_attempt, now_utc, sha256_file, window
from .reconstruct import minute_array

BP = 1e4
DAY_MIN = 1440


# --------------------------------------------------------------------------- costs / breakeven

def round_trip_cost_bp(scenario: str, cfg: dict[str, Any], spot_fee_bp: float, slip_bp: float) -> float:
    sc = cfg["scenarios"][scenario]
    if sc.get("free"):
        return 0.0
    fees = cfg["fees_bp"]
    total = 0.0
    for leg in ("perp_entry", "perp_exit", "spot_entry", "spot_exit"):
        taker = sc[leg] == "taker"
        if leg.startswith("perp"):
            total += fees["perp_taker"] if taker else fees["perp_maker"]
        else:
            total += spot_fee_bp            # Bybit VIP0 spot: maker = taker (doc_check.md, item 10)
        total += slip_bp if taker else 0.0
    return total


def fstar_per_hour_bp(cost_bp: float, days: float) -> float:
    """Break-even mean funding in bp per hour: C / hours held. Per settlement = this x interval_h."""
    return cost_bp / (days * 24)


# --------------------------------------------------------------------------- data

def load_symbol(sym: str, t0: pd.Timestamp, t1: pd.Timestamp, mult: float) -> dict[str, Any] | None:
    """Minute grid [t0, t1) of prices (forward-filled) and the settlements tradable inside it."""
    arr = {}
    for series, col, key in (("last", "open", "P"), ("spot", "open", "S"), ("mark", "open", "M"), ("mark", "high", "MH")):
        df = pd.read_parquet(CLEAN / "kline" / series / f"{sym}.parquet", columns=["ts", col])
        arr[key] = pd.Series(minute_array(df, col, t0, t1)).ffill().to_numpy()
    arr["S"] = arr["S"] * mult
    first = max(int(np.argmax(~np.isnan(arr[k]))) if (~np.isnan(arr[k])).any() else len(arr[k]) for k in ("P", "S", "M"))
    fund = pd.read_parquet(CLEAN / "funding.parquet")
    f = fund[(fund.symbol == sym) & (fund.ts >= t0) & (fund.ts < t1)].reset_index(drop=True)
    bar = ((f.ts - t0) // pd.Timedelta(minutes=1)).to_numpy()
    n = len(arr["P"])
    ok = (bar - 1 >= first) & (bar + 1 < n)      # oracle entry t-1min and any exit t+1min fit in the window
    f, bar = f[ok].reset_index(drop=True), bar[ok]
    if len(f) < 2:
        return None
    turn = pd.read_parquet(CLEAN / "kline" / "last" / f"{sym}.parquet", columns=["ts", "turnover"])
    turn = turn[(turn.ts >= t0) & (turn.ts < t1)]
    return {"sym": sym, "t0": t0, "first_bar": first, "n": n, "f": f, "bar": bar, **arr,
            "turnover_per_day": turn.turnover.sum() / max(1, (n - first) / DAY_MIN)}


# --------------------------------------------------------------------------- strategies -> holdings

def oracle_holdings(d: dict[str, Any], cost: float) -> list[tuple[int, int, int, int]]:
    """Exact DP on known future funding: disjoint runs [i..j] maximising sum(rate) - cost per run."""
    r = d["f"].rate.to_numpy()
    n = len(r)
    S = np.concatenate([[0.0], np.cumsum(r)])
    best = np.zeros(n + 1)
    start = np.full(n + 1, -1)
    m_val, m_idx = -np.inf, -1
    for i in range(1, n + 1):
        if best[i - 1] - S[i - 1] > m_val:
            m_val, m_idx = best[i - 1] - S[i - 1], i
        cand = S[i] + m_val - cost
        best[i] = best[i - 1]
        if cand > best[i]:
            best[i], start[i] = cand, m_idx
    out, i = [], n
    while i > 0:
        if start[i] > 0:
            a, b = start[i] - 1, i - 1               # 0-based settlement indices
            out.append((a, b, int(d["bar"][a]) - 1, int(d["bar"][b]) + 1))
            i = start[i] - 1
        else:
            i -= 1
    return out[::-1]


def signal_holdings(d: dict[str, Any], signal: np.ndarray, theta: float) -> list[tuple[int, int, int, int]]:
    """In position iff signal_k > theta, decided at settlement k, executed at bar t_k + 1min."""
    want = np.nan_to_num(signal, nan=-np.inf) > theta
    bar = d["bar"]
    out, entry = [], None
    for k in range(len(want)):
        if entry is None and want[k] and k + 1 < len(want):
            entry = k
        elif entry is not None and (not want[k] or k == len(want) - 1):
            if k > entry:                              # collected settlements entry+1 .. k
                out.append((entry + 1, k, int(bar[entry]) + 1, int(bar[k]) + 1))
            entry = None
    return out


def rolling_signal(d: dict[str, Any], k: int) -> np.ndarray:
    """Mean funding per hour (bp) over the last k settlements, including the current one (known at t_k)."""
    return d["f"].rate_per_h.rolling(k, min_periods=k).mean().to_numpy() * BP


# --------------------------------------------------------------------------- pnl

def simulate(d: dict[str, Any], holdings, cost: float, with_basis: bool = True) -> dict[str, Any]:
    t0, f, bar = d["t0"], d["f"], d["bar"]
    rate = f.rate.to_numpy()
    daily: dict[pd.Timestamp, float] = {}

    def add(b: int, v: float) -> None:
        day = (t0 + pd.Timedelta(minutes=int(b))).normalize()
        daily[day] = daily.get(day, 0.0) + v

    trades = []
    for a, b, e_bar, x_bar in holdings:
        P0, S0 = d["P"][e_bar], d["S"][e_bar]
        fund = 0.0
        for k in range(a, b + 1):
            v = rate[k] * d["M"][bar[k]] / P0
            fund += v
            add(bar[k], v)
        add(e_bar, -cost / 2)
        add(x_bar, -cost / 2)
        basis = 0.0
        if with_basis:
            marks = list(range((e_bar // DAY_MIN + 1) * DAY_MIN, x_bar, DAY_MIN)) + [x_bar]
            prev, prev_bar = 0.0, e_bar
            for m in marks:   # mark to market at each midnight and at exit
                v = d["S"][m] / S0 - d["P"][m] / P0
                add(prev_bar, v - prev)
                prev, prev_bar = v, m
            basis = prev
        adverse = np.nanmax(d["MH"][e_bar:x_bar + 1]) / d["M"][e_bar] - 1
        trades.append({"symbol": d["sym"], "entry": t0 + pd.Timedelta(minutes=e_bar), "exit": t0 + pd.Timedelta(minutes=x_bar),
                       "settlements": b - a + 1, "funding": fund, "basis": basis, "cost": cost,
                       "pnl": fund + basis - cost, "max_adverse": adverse})
    held = sum(x - e for _, _, e, x in holdings)
    return {"daily": pd.Series(daily, dtype=float), "trades": trades, "time_in_pos": held / (d["n"] - d["first_bar"])}


def portfolio(results: dict[str, dict[str, Any]], data: dict[str, dict[str, Any]], L: float,
              t0: pd.Timestamp, t1: pd.Timestamp, drop: set[str] = frozenset()) -> dict[str, Any]:
    """Equal capital per symbol, reserved for the symbol's whole active period; idle capital earns 0."""
    days = pd.date_range(t0.normalize(), (t1 - pd.Timedelta(minutes=1)).normalize(), freq="D")
    syms = [s for s in results if s not in drop]
    if not syms:
        return {}
    cap = 1 + 1 / L
    pnl = pd.DataFrame({s: results[s]["daily"].reindex(days, fill_value=0.0) for s in syms})
    active = pd.DataFrame({s: days >= (t0 + pd.Timedelta(minutes=data[s]["first_bar"])).normalize() for s in syms}, index=days)
    r = pnl.sum(axis=1) / (active.sum(axis=1) * cap).replace(0, np.nan)
    r = r.fillna(0.0)
    cum = r.cumsum()
    monthly = r.groupby(r.index.tz_localize(None).to_period("M")).sum()
    trades = [t for s in syms for t in results[s]["trades"]]
    adv = np.array([t["max_adverse"] for t in trades]) if trades else np.array([np.nan])
    return {"apr_pct": 100 * r.mean() * 365, "sharpe": r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else np.nan,
            "max_dd_pct": 100 * float((cum.cummax() - cum).max()), "share_pos_days": float((r > 0).mean()),
            "share_pos_months": float((monthly > 0).mean()), "time_in_pos": float(np.mean([results[s]["time_in_pos"] for s in syms])),
            "trades": len(trades), "max_adverse_pct": 100 * float(np.nanmax(adv)) if trades else np.nan,
            **{f"liq_L{l}": int((adv >= 1 / l).sum()) for l in (1, 2, 3)},
            "daily": r, "monthly": monthly}


def symbol_pnl(results) -> pd.Series:
    return pd.Series({s: sum(t["pnl"] for t in v["trades"]) for s, v in results.items()})


# --------------------------------------------------------------------------- runners

def _universe() -> pd.DataFrame:
    u = pd.read_parquet(CLEAN / "universe.parquet")
    return u[u.has_spot].reset_index(drop=True)


def load_all(t0, t1) -> dict[str, dict[str, Any]]:
    data = {}
    for r in _universe().itertuples():
        d = load_symbol(r.symbol, t0, t1, r.multiplier)
        if d is not None:
            data[r.symbol] = d
    return data


def strategy_results(name: str, data, cost: float, cfg, rule: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    out = {}
    for s, d in data.items():
        if name.startswith("A"):
            h = oracle_holdings(d, cost)
            out[s] = simulate(d, h, cost, with_basis=(name == "A_basis"))
        elif name == "B":
            out[s] = simulate(d, signal_holdings(d, d["f"].rate.to_numpy(), 0.0), cost)
        else:
            out[s] = simulate(d, signal_holdings(d, rolling_signal(d, rule["k"]), rule["theta_bp_h"]), cost)
    return out


def scenario_costs(cfg) -> dict[str, float]:
    dft = cfg["defaults"]
    return {sc: round_trip_cost_bp(sc, cfg, dft["spot_fee_bp"], dft["slip_bp"]) for sc in ("S0", "S1", "S2", "S3")}


def c_grid(cfg) -> list[dict[str, Any]]:
    c1 = scenario_costs(cfg)["S1"]
    f7 = fstar_per_hour_bp(c1, 7)
    return [{"name": f"C_k{k}_x{m}", "k": k, "theta_mult": m, "theta_bp_h": m * f7}
            for k in cfg["rule_c"]["k"] for m in cfg["rule_c"]["theta_mult_of_fstar_7d"]]


def describe(port: dict[str, Any], results, data, L, t0, t1, terciles: pd.Series) -> dict[str, Any]:
    row = {k: v for k, v in port.items() if k not in ("daily", "monthly")}
    top3 = set(symbol_pnl(results).nlargest(3).index)
    row["apr_wo_top3_pct"] = portfolio(results, data, L, t0, t1, drop=top3)["apr_pct"]
    for t in ("low", "mid", "high"):
        keep = set(terciles[terciles == t].index)
        row[f"apr_liq_{t}_pct"] = portfolio(results, data, L, t0, t1, drop=set(results) - keep).get("apr_pct", np.nan)
    return row


def liquidity_terciles(data) -> pd.Series:
    tv = pd.Series({s: d["turnover_per_day"] for s, d in data.items()})
    return pd.qcut(tv.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)


def breakeven_tables(cfg, data) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    costs = scenario_costs(cfg)
    days = cfg["breakeven_days"]
    rows = []
    for sc, c in costs.items():
        row = {"scenario": sc, "C_bp": c}
        for D in days:
            row[f"f*_{D}d_bp_per_h"] = fstar_per_hour_bp(c, D)
            row[f"f*_{D}d_bp_per_8h"] = fstar_per_hour_bp(c, D) * 8
        rows.append(row)
    be = pd.DataFrame(rows)
    share, runs = [], []
    c1 = costs["S1"]
    for s, d in data.items():
        f = d["f"]
        w = f.interval_min.to_numpy()
        rph = f.rate_per_h.to_numpy() * BP
        row = {"symbol": s, "neg_time_share": float(np.average(rph < 0, weights=w))}
        for D in days:
            row[f"share_above_f*_{D}d"] = float(np.average(rph > fstar_per_hour_bp(c1, D), weights=w))
        share.append(row)
        for label, cond in (("positive", rph > 0), ("above_f*7d", rph > fstar_per_hour_bp(c1, 7))):
            grp = (cond != np.roll(cond, 1)).cumsum()
            for g in np.unique(grp[cond]):
                sel = (grp == g) & cond
                runs.append({"symbol": s, "kind": label, "settlements": int(sel.sum()), "days": float(w[sel].sum() / DAY_MIN)})
    return be, pd.DataFrame(share), pd.DataFrame(runs)


def run_dev(cfg: dict[str, Any]) -> None:
    t0, t1 = window(cfg, "dev")
    data = load_all(t0, t1)
    costs = scenario_costs(cfg)
    L = cfg["defaults"]["L_perp"]
    terc = liquidity_terciles(data)
    out: dict[str, Any] = {"window": [str(t0), str(t1)], "symbols": len(data), "costs_bp": costs}

    # 6.3 breakeven
    be, share, runs = breakeven_tables(cfg, data)

    # 6.4 strategies A, B and the 9 C variants (selection on S1 only)
    table, monthly = [], {}
    for sc in ("S0", "S1", "S2", "S3"):
        c = costs[sc] / BP
        for name in ("A_funding", "A_basis", "B"):
            res = strategy_results(name, data, c, cfg)
            port = portfolio(res, data, L, t0, t1)
            table.append({"strategy": name, "scenario": sc, **describe(port, res, data, L, t0, t1, terc)})
            log_attempt("ceiling", f"{name} {sc}", "dev", f"apr={port['apr_pct']:.2f}")
            if name == "A_basis" and sc == "S1":
                a_res = res
    grid = []
    for rule in c_grid(cfg):
        res = strategy_results("C", data, costs["S1"] / BP, cfg, rule)
        port = portfolio(res, data, L, t0, t1)
        grid.append({**rule, "apr_pct": port["apr_pct"], "sharpe": port["sharpe"], "trades": port["trades"]})
        log_attempt("rule_c_selection", rule["name"], "dev", f"S1 apr={port['apr_pct']:.3f}")
    grid = pd.DataFrame(grid)
    sel = grid.loc[grid.apr_pct.idxmax()].to_dict()
    sel = {k: (v.item() if hasattr(v, "item") else v) for k, v in sel.items()}
    for sc in ("S0", "S1", "S2", "S3"):
        res = strategy_results("C", data, costs[sc] / BP, cfg, sel)
        port = portfolio(res, data, L, t0, t1)
        table.append({"strategy": f"C ({sel['name']})", "scenario": sc, **describe(port, res, data, L, t0, t1, terc)})
        if sc == "S1":
            monthly["C_S1"] = port["monthly"]
    table = pd.DataFrame(table)

    # sensitivity of S1 to the unconfirmed grid (spot fee x slippage x leverage)
    sens = []
    for fee in cfg["grid"]["spot_fee_bp"]:
        for slip in cfg["grid"]["slip_bp"]:
            c = round_trip_cost_bp("S1", cfg, fee, slip)
            for name, rule in (("A_basis", None), ("C", sel)):
                res = strategy_results(name, data, c / BP, cfg, rule)
                for Lx in cfg["grid"]["L_perp"]:
                    sens.append({"strategy": name, "spot_fee_bp": fee, "slip_bp": slip, "L_perp": Lx, "C_bp": c,
                                 "apr_pct": portfolio(res, data, Lx, t0, t1)["apr_pct"]})
    sens = pd.DataFrame(sens)

    # per-symbol oracle (S1, with basis)
    per_sym = pd.DataFrame({s: {"oracle_pnl_bp": sum(t["pnl"] for t in v["trades"]) * BP, "trades": len(v["trades"]),
                                "time_in_pos": v["time_in_pos"]} for s, v in a_res.items()}).T
    years = {s: (d["n"] - d["first_bar"]) / DAY_MIN / 365 for s, d in data.items()}
    per_sym["oracle_apr_on_capital_pct"] = [per_sym.at[s, "oracle_pnl_bp"] / BP / years[s] / (1 + 1 / L) * 100 for s in per_sym.index]
    per_sym = per_sym.join(share.set_index("symbol")).join(terc.rename("liquidity"))

    sel_out = {"selected_utc": now_utc(), "config_sha256": sha256_file(LOGS.parent / "configs" / "stageF1_frozen.yaml"), **sel,
               "chosen_by": "max dev net APR on capital, S1", "grid_size": len(grid)}
    sel_path = LOGS / "rule_c_selected.json"
    if sel_path.exists() and json.loads(sel_path.read_text(encoding="utf-8"))["name"] != sel["name"]:
        raise RuntimeError("rule C was already frozen with a different choice; refusing to overwrite")
    if not sel_path.exists():
        sel_path.write_text(json.dumps(sel_out, indent=1), encoding="utf-8")
        log_attempt("rule_c_frozen", sel["name"], "dev", json.dumps({k: sel[k] for k in ("k", "theta_mult", "theta_bp_h")}))

    for name, df in (("dev_strategies", table), ("dev_breakeven", be), ("dev_share_above", share), ("dev_runs", runs),
                     ("dev_rule_c_grid", grid), ("dev_sensitivity", sens), ("dev_oracle_by_symbol", per_sym)):
        df.to_csv(REPORTS / f"ceiling_{name}.csv", index=name == "dev_oracle_by_symbol")
    pd.concat(monthly, axis=1).to_csv(REPORTS / "ceiling_dev_monthly.csv")
    figures(cfg, data, be, table, runs, monthly["C_S1"], None)
    print(table[["strategy", "scenario", "apr_pct", "sharpe", "max_dd_pct", "time_in_pos", "trades", "liq_L2"]].round(3).to_string())
    print(grid.round(3).to_string())


def run_holdout(cfg: dict[str, Any]) -> None:
    t0, t1 = window(cfg, "holdout")       # raises unless open_holdout ran
    sel = json.loads((LOGS / "rule_c_selected.json").read_text(encoding="utf-8"))
    data = load_all(t0, t1)
    costs = scenario_costs(cfg)
    L = cfg["defaults"]["L_perp"]
    terc = liquidity_terciles(data)
    table, monthly = [], None
    for sc in ("S0", "S1", "S2", "S3"):
        for name in ("C", "B", "A_funding", "A_basis"):
            res = strategy_results(name, data, costs[sc] / BP, cfg, sel if name == "C" else None)
            port = portfolio(res, data, L, t0, t1)
            table.append({"strategy": f"C ({sel['name']})" if name == "C" else name, "scenario": sc,
                          **describe(port, res, data, L, t0, t1, terc)})
            log_attempt("holdout", f"{name} {sc}", "holdout", f"apr={port['apr_pct']:.3f}")
            if name == "C" and sc == "S1":
                monthly = port["monthly"]
    table = pd.DataFrame(table)
    table.to_csv(REPORTS / "ceiling_holdout_strategies.csv", index=False)
    monthly.to_csv(REPORTS / "ceiling_holdout_monthly_C_S1.csv")
    be, share, _ = breakeven_tables(cfg, data)
    share.to_csv(REPORTS / "ceiling_holdout_share_above.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(monthly.index.astype(str), monthly.values * 100, color=np.where(monthly.values > 0, "#3b8a4a", "#c44"))
    ax.set(ylabel="чистая доходность за месяц, % капитала", title=f"Правило C ({sel['name']}), S1, контрольный период")
    fig.tight_layout()
    fig.savefig(FIG / "4b_monthly_C_S1_holdout.png", dpi=120)
    plt.close(fig)
    print(table[["strategy", "scenario", "apr_pct", "share_pos_months", "apr_wo_top3_pct", "liq_L2", "trades"]].round(3).to_string())


# --------------------------------------------------------------------------- figures

def figures(cfg, data, be, table, runs, monthly_c, _) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rph = np.concatenate([d["f"].rate_per_h.to_numpy() * BP for d in data.values()])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.clip(rph, -1, 2), bins=300, color="#7a8ca3")
    ax.set_yscale("log")
    colors = {"S1": "#c44", "S2": "#d98c1f", "S3": "#3b8a4a"}
    for _, r in be[be.scenario.isin(colors)].iterrows():
        ax.axvline(r["f*_7d_bp_per_h"], color=colors[r.scenario], lw=1.2, label=f"f*(7 дн) {r.scenario}: {r['f*_7d_bp_per_h']:.3f}")
        ax.axvline(r["f*_30d_bp_per_h"], color=colors[r.scenario], lw=1, ls="--", label=f"f*(30 дн) {r.scenario}: {r['f*_30d_bp_per_h']:.3f}")
    ax.axvline(0.125, color="k", lw=0.8, ls=":", label="0,01% за 8 ч = 0,125")
    ax.set(xlabel="фандинг, б.п. в час (обрезано −1…2)", ylabel="число расчётов", title="Распределение фандинга (разработка)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "1_funding_distribution.png", dpi=120)
    plt.close(fig)

    t = table[table.scenario.isin(["S1", "S2", "S3"])]
    piv = t.pivot(index="strategy", columns="scenario", values="apr_pct")
    fig, ax = plt.subplots(figsize=(8, 4))
    piv.plot.bar(ax=ax, color=["#c44", "#d98c1f", "#3b8a4a"], rot=0)
    for y, ls in zip(cfg["grid"]["alt_yield_apr_pct"], (":", "-", "--")):
        ax.axhline(y, color="k", lw=0.8, ls=ls, label=f"альтернатива {y}%")
    ax.set(ylabel="чистый APR на капитал, %", xlabel="", title="Чистая доходность стратегий (разработка, L=2)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "2_net_apr_by_strategy.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for kind, color in (("positive", "#3b6ea5"), ("above_f*7d", "#c44")):
        x = runs[runs.kind == kind].days
        ax.hist(np.clip(x, 0, 30), bins=60, alpha=0.6, color=color, label=f"{kind}: медиана {x.median():.2f} дн, p90 {x.quantile(.9):.1f} дн")
    ax.set(yscale="log", xlabel="длина серии, дни (обрезано на 30)", ylabel="число серий", title="Серии положительного фандинга (разработка)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "3_positive_runs.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(monthly_c.index.astype(str), monthly_c.values * 100, color=np.where(monthly_c.values > 0, "#3b8a4a", "#c44"))
    ax.set(ylabel="% капитала за месяц", title="Правило C, S1: чистая доходность по месяцам (разработка)")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(FIG / "4_monthly_C_S1_dev.png", dpi=120)
    plt.close(fig)
