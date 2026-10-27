"""Deribit public market data (history only, no account): option trades in the 07-09 UTC window, DVOL, delivery prices.

One raw file per currency/day (trades), per currency (DVOL), per index (delivery). Re-runs skip existing files.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd

from .common import RAW, Rest, log_event, now_utc, write_once


def trades_day(rest: Rest, base: str, cur: str, day: pd.Timestamp, hours: tuple[int, int]) -> None:
    path = RAW / "deribit" / "trades" / cur / f"{day:%Y-%m-%d}.jsonl.gz"
    if path.exists():
        return
    start = int((day + pd.Timedelta(hours=hours[0])).value // 10**6)
    end = int((day + pd.Timedelta(hours=hours[1])).value // 10**6) - 1
    recs, t, seen = [], start, set()
    while True:
        params = {"currency": cur, "kind": "option", "start_timestamp": t, "end_timestamp": end,
                  "count": 1000, "sorting": "asc"}
        rec, js = rest.get(f"{base}/get_last_trades_by_currency_and_time", params)
        if "result" not in js:
            raise RuntimeError(f"deribit error {js.get('error')}")
        recs.append(rec)
        tr = js["result"]["trades"]
        new = [x for x in tr if x["trade_id"] not in seen]
        seen.update(x["trade_id"] for x in tr)
        if not js["result"]["has_more"] or not tr:
            break
        nxt = tr[-1]["timestamp"]                   # same-ms trades can straddle pages: restart at it, dedupe by id
        if not new or nxt < t:
            raise RuntimeError(f"pagination stuck at {cur} {day:%F} ts={t}")
        t = nxt if nxt > t else t + 1
    write_once(path, recs)


def dvol(rest: Rest, base: str, cur: str, start_ms: int, end_ms: int, res: int) -> None:
    path = RAW / "deribit" / "dvol" / f"{cur}.jsonl.gz"
    if path.exists():
        return
    recs, e = [], end_ms
    while True:                                     # continuation pages backwards in time
        rec, js = rest.get(f"{base}/get_volatility_index_data",
                           {"currency": cur, "start_timestamp": start_ms, "end_timestamp": e, "resolution": res})
        recs.append(rec)
        cont = js["result"].get("continuation")
        if not js["result"]["data"] or not cont or cont >= e:
            break
        e = cont
    write_once(path, recs)


def delivery(rest: Rest, base: str, index_name: str) -> None:
    path = RAW / "deribit" / "delivery" / f"{index_name}.jsonl.gz"
    if path.exists():
        return
    recs, off = [], 0
    while True:
        rec, js = rest.get(f"{base}/get_delivery_prices", {"index_name": index_name, "offset": off, "count": 1000})
        recs.append(rec)
        got = len(js["result"]["data"])
        off += got
        if got == 0 or off >= js["result"]["records_total"]:
            break
    write_once(path, recs)


def download(cfg: dict[str, Any], log=print) -> None:
    d = cfg["data"]
    rest = Rest(d["max_requests_per_s"])
    hist, www = d["deribit_history"], d["deribit_www"]
    start, end = pd.Timestamp(d["start"], tz="UTC"), pd.Timestamp(d["end"], tz="UTC")
    s_ms, e_ms = int(start.value // 10**6), int(end.value // 10**6) - 1
    for cur, a in cfg["assets"].items():
        dvol(rest, www, cur, s_ms, e_ms, d["dvol_resolution_s"])
        delivery(rest, www, a["index_name"])
    days = pd.date_range(start, end - pd.Timedelta(days=1), freq="D")
    jobs = [(cur, day) for day in days for cur in cfg["assets"]]
    done = failed = 0
    with ThreadPoolExecutor(16) as pool:
        futs = {pool.submit(trades_day, rest, hist, cur, day, tuple(d["trade_window_utc_h"])): (cur, day) for cur, day in jobs}
        for f in as_completed(futs):
            try:
                f.result()
                done += 1
            except Exception as exc:          # keep going; a re-run fills the gaps
                failed += 1
                log_event("deribit_failed", job=str(futs[f]), error=repr(exc))
            if (done + failed) % 200 == 0:
                log(f"{now_utc()} deribit trades {done + failed}/{len(jobs)} failed={failed} requests={rest.requests}")
    log(f"deribit finished ok={done} failed={failed} requests={rest.requests}")
