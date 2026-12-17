"""Independent source comparison and a single-day ORB arithmetic check."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OHLC = ["open", "high", "low", "close"]
DATES = ["2024-07-01", "2024-11-04", "2025-03-13", "2025-03-17", "2025-04-09", "2026-03-09", "2026-06-05"]


def quality(frame, path):
    prices = frame[OHLC]
    invalid = (frame.high < prices.max(axis=1)) | (frame.low > prices.min(axis=1))
    return dict(rows=len(frame), start=str(frame.index.min()), end=str(frame.index.max()),
                duplicate_timestamps=int(frame.index.duplicated().sum()), sorted=frame.index.is_monotonic_increasing,
                missing=frame.isna().sum().to_dict(), invalid_ohlc=int(invalid.sum()),
                non_quarter_prices=int((~np.isclose(prices.to_numpy()*4, np.round(prices.to_numpy()*4), rtol=0, atol=1e-8)).sum()),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def rth(frame, date):
    return frame.loc[date].between_time("09:30", "15:59")


def orb(frame):
    day = rth(frame, "2025-04-09")
    assert len(day) == 390 and day.index.is_unique
    assert (day.index[1:] - day.index[:-1] == pd.Timedelta(minutes=1)).all()
    opening = day.between_time("09:30", "09:59")
    assert len(opening) == 30
    hi, lo = opening.high.max(), opening.low.min()
    after = day.between_time("10:00", "15:58")
    signals = after[(after.close > hi) | (after.close < lo)]
    signal_time, signal = next(signals.iterrows())
    side = 1 if signal.close > hi else -1
    entry_time = signal_time + pd.Timedelta(minutes=1)
    entry = float(day.loc[entry_time, "open"])
    stop = lo if side == 1 else hi
    exit_time, exit_price, reason = day.index[-1], float(day.close.iloc[-1]), "eod"
    for stamp, bar in day.loc[entry_time:].iterrows():
        if side == 1 and bar.low <= stop:
            exit_time, exit_price, reason = stamp, float(min(bar.open, stop)), "stop"
            break
        if side == -1 and bar.high >= stop:
            exit_time, exit_price, reason = stamp, float(max(bar.open, stop)), "stop"
            break
    pnl_points = side * (exit_price-entry)
    assert (side == 1 and signal.close > hi) or (side == -1 and signal.close < lo)
    return dict(range_high=float(hi), range_low=float(lo), signal_time=str(signal_time),
                signal_close=float(signal.close), side=side, entry_time=str(entry_time), entry=entry,
                stop=float(stop), exit_time=str(exit_time), exit=exit_price, exit_reason=reason,
                pnl_points=pnl_points, gross_usd=pnl_points*20, net_current_fee_usd=pnl_points*20-4.48,
                net_fee_one_tick_each_side_usd=pnl_points*20-4.48-10,
                signal_bar_ohlc=signal[OHLC].to_dict(), entry_bar_ohlc=day.loc[entry_time, OHLC].to_dict(),
                last_bar_ohlc=day.iloc[-1][OHLC].to_dict())


def rebuild_bars(frame):
    # Calendar is shared and separately inspected; trade reconstruction is independent.
    from nyse_calendar import schedule
    config = json.loads((ROOT / "orb30_frozen.json").read_text(encoding="utf-8"))
    source = ROOT / "orb30_NQ_BARS_NYSE_trades.csv"
    reference = pd.read_csv(source).set_index("date")
    records, no_signals, rejected = [], [], []
    for date, session in schedule(config["nq_start"], config["end"]).iterrows():
        minutes = pd.date_range(session.market_open, session.market_close, freq="min", inclusive="left")
        bars = frame.reindex(minutes)
        if bars[OHLC].isna().any().any():
            rejected.append(date)
            continue
        hi, lo = float(bars.high.iloc[:30].max()), float(bars.low.iloc[:30].min())
        trade = None
        for i, bar in enumerate(bars.itertuples()):
            if i < 30:
                continue
            if trade is None:
                if i == len(bars)-1 or lo <= bar.close <= hi:
                    continue
                side = 1 if bar.close > hi else -1
                trade = dict(date=date, side=side, signal_i=i, entry_i=i+1, entry=float(bars.open.iloc[i+1]),
                             stop=lo if side==1 else hi, or_high=hi, or_low=lo)
                continue  # signal candle is never used for post-entry stop checks
            touched = bar.low <= trade["stop"] if trade["side"] == 1 else bar.high >= trade["stop"]
            if touched:
                fill = min(bar.open, trade["stop"]) if trade["side"]==1 else max(bar.open, trade["stop"])
                trade.update(exit_i=i, exit=float(fill), reason="stop")
                break
        if trade is None:
            no_signals.append(date)
            continue
        if "exit" not in trade:
            trade.update(exit_i=len(bars)-1, exit=float(bars.close.iloc[-1]), reason="eod")
        trade["gross_usd"] = 20 * trade["side"] * (trade["exit"]-trade["entry"])
        trade["net_usd"] = trade["gross_usd"] - 4.48 - 10
        trade["signal_time"] = str(minutes[trade["signal_i"]]+pd.Timedelta(minutes=1))
        trade["entry_time"] = str(minutes[trade["entry_i"]])
        trade["exit_time"] = str(session.market_close if trade["reason"]=="eod" else minutes[trade["exit_i"]])
        records.append(trade)
    independent = pd.DataFrame(records).set_index("date")
    missing = sorted(set(reference.index) ^ set(independent.index))
    mismatches = []
    for date, row in independent.iterrows():
        if date not in reference.index:
            continue
        expected = reference.loc[date]
        for col, value in row.items():
            if col.endswith("_time"):
                equal = pd.Timestamp(value) == pd.Timestamp(expected[col]).tz_localize("UTC")
            elif isinstance(value, str):
                equal = value == expected[col]
            else:
                equal = np.isclose(value, expected[col], rtol=0, atol=1e-8)
            if not equal:
                mismatches.append(dict(date=date, field=col, independent=str(value), reference=str(expected[col])))
    return dict(reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), trades=len(independent),
                reference_trades=len(reference), no_signal_dates=no_signals, rejected_dates=rejected,
                unmatched_dates=missing, mismatches=mismatches, gross_usd=float(independent.gross_usd.sum()),
                net_usd=float(independent.net_usd.sum()),
                note="Independent event loop; shared NYSE calendar; every trade price/index/side/stop/reason/time/gross/net checked")


def main():
    csv_path = ROOT / "orb30_nq_bars.csv.gz"
    pq_path = ROOT / "orb30_nq_abacus.parquet"
    a = pd.read_csv(csv_path)
    a.index = pd.DatetimeIndex(pd.to_datetime(a.datetime, utc=True)).tz_convert("America/New_York").as_unit("ns")
    b = pd.read_parquet(pq_path)
    b.index = pd.DatetimeIndex(b.datetime_utc).tz_convert("America/New_York").as_unit("ns")
    result = {"csv_quality": quality(a, csv_path), "abacus_quality": quality(b, pq_path),
              "csv_sources": a.source.value_counts().to_dict(), "comparisons": [],
              "timestamp_definition": "offset minute = delta added to Abacus timestamps before join; no price adjustment applied"}
    for date in DATES:
        aa, bb = rth(a, date), rth(b, date)
        for shift in [-1, 0, 1]:
            shifted = b.loc[date, OHLC].copy()
            shifted.index += pd.Timedelta(minutes=shift)
            shifted = shifted.between_time("09:30", "15:59")
            common = aa[OHLC].join(shifted, how="inner", lsuffix="_a", rsuffix="_b")
            diff = common[[x+"_a" for x in OHLC]].to_numpy() - common[[x+"_b" for x in OHLC]].to_numpy()
            median = np.median(diff)
            result["comparisons"].append(dict(date=date, shift=shift, a_rows=len(aa), b_rows=len(bb), common_rows=len(common),
                median_price_offset_a_minus_b=float(median), mean_abs_raw_difference=float(np.abs(diff).mean()),
                mean_abs_after_median_offset=float(np.abs(diff-median).mean()), max_abs_after_median_offset=float(np.abs(diff-median).max()),
                matching_cells_after_offset=int(np.isclose(diff, median).sum()), total_cells=diff.size,
                close_difference_min=float(diff[:,3].min()), close_difference_max=float(diff[:,3].max()),
                close_difference_std=float(diff[:,3].std()), sources=aa.source.value_counts().to_dict()))
    shifted_b = b.copy()
    shifted_b.index -= pd.Timedelta(minutes=1)
    result["april9_orb"] = {"csv": orb(a), "abacus_raw_timestamp": orb(b), "abacus_timestamp_minus_1m": orb(shifted_b)}
    # Runnable arithmetic check: a constant additive adjustment cannot change points PnL.
    april9_shifted_prices = rth(a, "2025-04-09").copy()
    april9_shifted_prices[OHLC] += 708.5
    assert orb(april9_shifted_prices)["gross_usd"] == result["april9_orb"]["csv"]["gross_usd"]
    if (ROOT / "orb30_NQ_BARS_NYSE_trades.csv").exists():
        result["full_bars_rebuild"] = rebuild_bars(a)
    out = ROOT / "orb30_source_audit.json"
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
