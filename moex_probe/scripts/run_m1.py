"""Stage M1 CLI: check-sources -> freeze -> fetch -> quality -> run (costs, ceiling, book, carry, compare, report).

    ..\\.venv\\Scripts\\python.exe scripts\\run_m1.py check-sources
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import common, iss, protocol  # noqa: E402
from src.common import CLEAN, RUNS, Http, load_config, log_attempt  # noqa: E402


def cmd_check_sources(cfg, hashes, http):
    from src import sources
    out = sources.check_sources(http, cfg)
    t = iss.turnover(http, cfg, iss.series(http))
    out["turnover"] = t.to_dict("records")
    (common.LOGS).mkdir(parents=True, exist_ok=True)
    (common.LOGS / "source_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(t.to_string(index=False))
    log_attempt("check-sources", "sources + add-rule turnover", f"added: {t.loc[t['added'], 'instrument'].tolist()}")


def cmd_freeze(cfg, hashes, http, reason=""):
    print(protocol.freeze(hashes, reason=reason))


def perpetuals(cfg) -> list[str]:
    return list(cfg["perpetual"]) + list(cfg.get("added_perpetual") or [])


def cmd_fetch(cfg, hashes, http):
    protocol.check_frozen(hashes)
    ser = iss.series(http)
    end = common.research_end(cfg)

    def quarterly(name):
        daily, chain = iss.quarterly_daily(http, cfg, name, ser)
        iss.save(daily, f"daily_{name}.parquet"), iss.save(chain, f"chain_{name}.parquet")
        windows = chain.dropna(subset=["from"])
        iss.save(iss.chain_candles(http, cfg, windows), f"candles_{name}.parquet")
        return f"{name}: {len(windows)} contracts"

    def perpetual(secid):
        daily = iss.perp_daily(http, cfg, secid)
        iss.save(daily, f"daily_{secid}.parquet")
        first = max(daily.loc[daily["VOLUME"] > 0, "TRADEDATE"].min(), iss.pd.Timestamp(cfg["periods"]["research"][0]))
        c = iss.candles(http, secid, first, end, cfg).assign(secid=secid)
        iss.save(c, f"candles_{secid}.parquet")
        return f"{secid}: {len(c)} candles"

    # one thread per instrument; the shared limiter keeps the total at <= 5 requests/s (ISS answers in ~1 s)
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(quarterly, n) for n in cfg["quarterly"]] + [pool.submit(perpetual, s) for s in perpetuals(cfg)]
        for j in as_completed(jobs):
            print(j.result(), http.requests, "requests", flush=True)
    for name, spec in cfg["carry"]["spot"].items():
        if spec["source"] == "iss":
            iss.save(iss.spot_daily(http, cfg, spec), f"spot_{spec['secid']}.parquet")
    from src import cbr
    rates = iss.pd.concat([cbr.iss_index(http, "RUSFAR", cfg), cbr.iss_index(http, "RUSFARCNY", cfg),
                           cbr.key_rate(http, cfg), cbr.cbr_fx(http, "R01235", cfg), cbr.cbr_fx(http, "R01239", cfg),
                           cbr.cbr_fx(http, "R01375", cfg)] +
                          [cbr.fred(http, s, cfg) for s in cfg["carry"]["foreign_rates_fred"].values()], axis=1)
    iss.save(rates.rename_axis("date").reset_index(), "rates.parquet")
    desc = iss.pd.DataFrame([{"secid": s, **iss.description(http, s)} for s in perpetuals(cfg)] +
                            [{"secid": iss.load(f"chain_{n}.parquet")["secid"].iloc[-1], "instrument": n,
                              **iss.description(http, iss.load(f"chain_{n}.parquet")["secid"].iloc[-1])} for n in cfg["quarterly"]])
    iss.save(desc.astype(str), "descriptions.parquet")
    iss.save(iss.specs(http).astype({"LASTTRADEDATE": str}), "specs.parquet")
    log_attempt("fetch", "ISS/CBR/FRED research period", f"{http.requests} requests")


def cmd_fetch_div(cfg, hashes, http):
    """Dividend adjustment inputs (follow-up 2026-10-28): IMOEXDIV points and SBER/GAZP dividends per share."""
    protocol.check_frozen(hashes)
    for perp, spec in cfg["carry"]["dividend_adjustment"].items():
        if spec["source"] == "index":
            h = iss.history(http, spec["secid"], cfg["periods"]["research"][0], cfg["periods"]["research"][1], cfg,
                            path="stock/markets/index", board=None)
            d = h.rename(columns={"TRADEDATE": "date", "CLOSE": "value"})[["date", "value"]]
            d = d[d["value"].astype(float) != 0]
        else:
            d = iss.pd.read_csv(ROOT / "configs" / "dividends_manual.csv", parse_dates=["date"])
            d = d[(d["secid"] == spec["secid"]) & (d["date"] <= common.research_end(cfg))][["date", "value"]]
        iss.save(d.astype({"value": float}), f"div_{perp}.parquet")
        print(perp, len(d), "records", float(d["value"].sum()))
    log_attempt("fetch-div", "IMOEXDIV + SBER/GAZP dividends (research period)", f"{http.requests} requests")


def cmd_run(cfg, hashes, http, what):
    protocol.check_frozen(hashes)
    from src import report
    run = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run.mkdir(parents=True, exist_ok=True)
    report.run_all(cfg, hashes, run, what)
    print(run)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["check-sources", "freeze", "fetch", "fetch-div", "quality", "run", "open-holdout"])
    p.add_argument("--reason", default="")
    p.add_argument("--only", default="all")
    a = p.parse_args(argv)
    cfg, hashes = load_config()
    http = Http(cfg["fetch"]["max_requests_per_s"], cfg=cfg)
    if a.command == "check-sources":
        cmd_check_sources(cfg, hashes, http)
    elif a.command == "freeze":
        cmd_freeze(cfg, hashes, http, a.reason)
    elif a.command == "fetch":
        cmd_fetch(cfg, hashes, http)
    elif a.command == "fetch-div":
        cmd_fetch_div(cfg, hashes, http)
    elif a.command == "quality":
        from src import quality
        protocol.check_frozen(hashes)
        print(quality.run(cfg))
    elif a.command == "run":
        cmd_run(cfg, hashes, http, a.only)
    else:
        protocol.open_holdout()


if __name__ == "__main__":
    main()
