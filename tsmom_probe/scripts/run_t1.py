"""Stage T1 command line. Run from tsmom_probe/: python scripts/run_t1.py <command> [--run PATH]."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import DOCS, RUNS, Http, load_config, log_attempt, now_utc  # noqa: E402


def new_run() -> Path:
    run = RUNS / now_utc().replace(":", "").replace("-", "").replace("+0000", "Z")
    run.mkdir(parents=True, exist_ok=False)
    return run


def latest_run() -> Path:
    return sorted(p for p in RUNS.iterdir() if p.is_dir())[-1]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--run", type=Path, help="existing run folder (default: the latest)")
    args = ap.parse_args()
    cfg, hashes = load_config()
    cmd = args.cmd
    http = Http(cfg["data"]["max_requests_per_s"])

    if cmd == "check-sources":
        from src.sources import as_markdown, check
        res = check(cfg, http)
        run = new_run()
        (run / "source_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        DOCS.mkdir(exist_ok=True)
        (DOCS / "source_check.md").write_text(as_markdown(res), encoding="utf-8")
        print(as_markdown(res))
        log_attempt("check-sources", "availability, depth, delisted symbols", "all", f"{sum(r['ok'] for r in res['rows'])}/{len(res['rows'])} ok -> {run}")
        return
    if cmd == "freeze":
        from src import protocol
        e = protocol.freeze(hashes)
        print(e)
        log_attempt("freeze", "config + code hashes", "-", f"section {e['section_sha256'][:12]} code {e['code_sha256'][:12]} after_pnl={e['after_pnl']}")
        return
    if cmd == "download-daily":
        from src import binance
        syms = binance.symbols(http, cfg)
        a = binance.download(http, cfg, "klines_1d", syms)
        months = {s: {k["month"] for k in binance.listing(http, cfg, "klines_1d", s)} for s in syms}
        b = binance.rest_range(http, cfg, "klines_1d", [s for s in syms if cfg["data"]["last_month"] in months[s]], "tail")
        b = (b, binance.rest_range(http, cfg, "klines_1d", [s for s in syms if "2020-01" in months[s]], "warmup"))
        log_attempt("download-daily", "Binance 1d klines, all USDT perps", "archive + REST tail", f"{a} {b}")
        print(a, b)
        return
    if cmd == "download-hourly":
        from src import binance, clean
        need = clean.download_set(cfg)
        # P&L inputs (klines, funding): every month from the first universe month; mark (robustness only): universe months
        last = cfg["data"]["last_month"]
        live = [s for s in need if any(k["month"] == last for k in binance.listing(http, cfg, "klines_1h", s))]
        res = {}
        for kind in ("klines_1h", "mark_1h", "funding"):
            tail = [s for s, m in need.items() if "2026-10" in m] if kind == "mark_1h" else sorted(set(live) | {s for s, m in need.items() if "2026-10" in m})
            res[kind] = (binance.download(http, cfg, kind, need, from_first=kind != "mark_1h"), binance.rest_range(http, cfg, kind, tail, "tail"))
            print(kind, res[kind])
        log_attempt("download-hourly", f"Binance 1h klines, 1h mark, funding for {len(need)} symbols (universe months only)", "archive + REST tail", str(res))
        return
    if cmd == "download-gaps":                            # archive defects: hours missing inside downloaded months
        from src import binance, clean
        gaps = clean.hourly_gaps(cfg)
        res = {kind: binance.rest_gaps(http, cfg, kind, gaps) for kind in ("klines_1h", "mark_1h")}
        print(sum(len(v) for v in gaps.values()), "gaps in", len(gaps), "symbols:", res)
        log_attempt("download-gaps", "REST 1h klines/mark for archive gaps", "gap hours", str(res))
        return
    if cmd == "instruments":
        from src import bybit_local
        n = bybit_local.instruments(http, cfg)
        log_attempt("instruments", "Bybit instruments-info linear", "current", f"{n} rows")
        return

    from src import pipeline
    run = args.run or latest_run()
    if cmd == "quality":                                  # a new run folder starts with the data checks
        src = run / "source_check.json"
        run = new_run()
        if src.exists():
            (run / "source_check.json").write_bytes(src.read_bytes())
    pipeline.dispatch(cmd, cfg, hashes, run, http)


if __name__ == "__main__":
    main()
