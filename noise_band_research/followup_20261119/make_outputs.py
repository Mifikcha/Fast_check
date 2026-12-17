from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
VAULT = HERE.parents[1] / "Агент" / "Исследования"


def daily_file(name: str, parquet: str) -> pd.DataFrame:
    trades = pd.read_parquet(HERE / parquet)
    trades["date"] = pd.to_datetime(trades["date"])
    columns = [c for c in trades if c.startswith("pnl_")]
    daily = trades.groupby("date", as_index=False)[columns].sum().sort_values("date")
    daily.insert(1, "trades", trades.groupby("date").size().reindex(daily["date"]).to_numpy())
    daily.to_csv(HERE / f"daily_pnl_{name}.csv", index=False)
    return daily


def equity_drawdown(daily: pd.DataFrame, column: str) -> tuple[pd.Series, pd.Series]:
    equity = (1 + daily[column] / 10_000).cumprod()
    drawdown = equity / equity.cummax() - 1
    return equity, drawdown


def h1_figure(h1: pd.DataFrame) -> None:
    annual = h1[(h1.variant == "rvol") & (h1.latency == 1) & h1.period.str.fullmatch(r"20\d\d")]
    pivot = annual.pivot(index="period", columns="scenario", values="total_pct")
    tail = pd.read_csv(HERE / "h1_tail_stress.csv")
    match = pd.read_csv(HERE / "h1_matched_control.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    pivot[["standard", "zero_fee"]].plot.bar(ax=axes[0], color=["#d55e5e", "#3b82f6"])
    legend_handles, _ = axes[0].get_legend_handles_labels()
    axes[0].axhline(0, color="black", lw=.8)
    axes[0].set(title="H1: доходность по годам", xlabel="", ylabel="% капитала")
    axes[0].legend(legend_handles, ["standard", "fee=0"])
    t = tail[tail.unit == "trade"]
    axes[1].bar(t.top_n.astype(str), t.top_share_of_profit * 100, color="#f59e0b")
    axes[1].axhline(100, color="black", lw=.8, ls="--")
    axes[1].set(title="Концентрация прибыли", xlabel="Лучших сделок", ylabel="% полной прибыли")
    x = np.arange(len(match))
    ratio = match.observed_rvol / match.null_hi
    axes[2].bar(x, ratio, color="#2563eb")
    axes[2].axhline(1, color="#dc2626", lw=1, ls="--", label="верхняя 95% граница null")
    axes[2].set_xticks(x, ["gross/trade", "net/trade", "gross/turn.", "net total", "Sharpe"], rotation=30, ha="right")
    axes[2].set(title="RVOL / верхняя граница matched null", ylabel="отношение")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(VAULT / "2026-11-19 Noise band H1 диагностика.png", dpi=160)
    plt.close(fig)


def h1_equity_figure(daily: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for column, label, color in [("pnl_standard_bp", "standard", "#dc2626"), ("pnl_zero_fee_bp", "fee=0", "#2563eb")]:
        equity, dd = equity_drawdown(daily, column)
        axes[0].plot(daily.date, (equity - 1) * 100, label=label, color=color)
        axes[1].plot(daily.date, dd * 100, label=label, color=color)
    axes[0].set(title="H1 BTC Tokyo Monday + RVOL: equity", ylabel="доходность, %")
    axes[1].set(title="Drawdown", ylabel="%", xlabel="дата")
    for ax in axes: ax.axhline(0, color="black", lw=.6); ax.legend()
    fig.tight_layout()
    fig.savefig(VAULT / "2026-11-19 Noise band H1 equity drawdown.png", dpi=160)
    plt.close(fig)


def h2_figure() -> None:
    windows = pd.read_csv(HERE / "h2_trade_window_comparison.csv")
    windows = windows[(windows.symbol == "ETHUSDT") & windows.scenario.isin(["standard", "zero_fee"])]
    windows["label"] = windows.venue + " " + windows.year.astype(str)
    pivot = windows.pivot(index="label", columns="scenario", values="total_pct")
    diffs = pd.read_csv(HERE / "h2_2025_2026_differences.csv")
    diffs = diffs[(diffs.symbol == "ETHUSDT") & (diffs.venue == "binance")]
    descript = pd.read_csv(HERE / "h2_descriptive_2025_2026.csv")
    follow = descript[(descript.venue == "binance") & (descript.symbol == "ETHUSDT") & (descript.source == "trade") & descript.metric.isin(["winner_standard_bp", "loser_standard_bp", "hold_minutes", "vwap_exit_trigger_rate"])]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    pivot[["standard", "zero_fee"]].plot.bar(ax=axes[0], color=["#dc2626", "#2563eb"])
    legend_handles, _ = axes[0].get_legend_handles_labels()
    axes[0].axhline(0, color="black", lw=.8)
    axes[0].set(title="ETH US: совпадающие окна", xlabel="", ylabel="доходность, %")
    axes[0].legend(legend_handles, ["standard", "fee=0"])
    x = np.arange(len(diffs))
    axes[1].bar(x, diffs.p_holm, color="#7c3aed")
    axes[1].axhline(.05, color="#dc2626", lw=1, ls="--")
    axes[1].set_xticks(x, ["ER", "ADX", "RV", "false60", "follow60", "VWAP cross", "reversals", "inside time"], rotation=35, ha="right")
    axes[1].set(title="Binance ETH: Holm-adjusted p", ylabel="p-value")
    labels = ["winner bp", "loser bp", "hold min", "VWAP exit"]
    y25 = follow.mean_2025.to_numpy(); y26 = follow.mean_2026.to_numpy()
    axes[2].scatter(y25, np.arange(len(y25)), label="2025", color="#059669")
    axes[2].scatter(y26, np.arange(len(y26)), label="2026", color="#f97316")
    for i in range(len(y25)): axes[2].plot([y25[i], y26[i]], [i, i], color="#9ca3af", lw=1)
    axes[2].set_yticks(np.arange(len(labels)), labels)
    axes[2].axvline(0, color="black", lw=.8)
    axes[2].set(title="Binance ETH: trade diagnostics", xlabel="уровень метрики")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(VAULT / "2026-11-19 Noise band H2 диагностика.png", dpi=160)
    plt.close(fig)


def main() -> None:
    dailies = {
        "h1_base": "h1_base_decisions.parquet",
        "h1_rvol": "h1_rvol_trades_enriched.parquet",
        "h2_binance_eth": "h2_binance_ETHUSDT_trades_enriched.parquet",
        "h2_binance_btc": "h2_binance_BTCUSDT_trades_enriched.parquet",
        "h2_bybit_eth": "h2_bybit_ETHUSDT_trades_enriched.parquet",
        "h2_bybit_btc": "h2_bybit_BTCUSDT_trades_enriched.parquet",
    }
    made = {name: daily_file(name, file) for name, file in dailies.items()}
    h1_figure(pd.read_csv(HERE / "h1_period_summary.csv"))
    h1_equity_figure(made["h1_rvol"])
    h2_figure()
    print(f"wrote {len(made)} daily PnL files and 3 figures")


if __name__ == "__main__":
    main()
