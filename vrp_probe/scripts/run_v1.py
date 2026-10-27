"""Stage V1 command line. Run from vrp_probe/: python scripts/run_v1.py <command> [--run PATH]."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import RUNS, load_config, log_attempt, now_utc  # noqa: E402


def new_run() -> Path:
    run = RUNS / now_utc().replace(":", "").replace("-", "").replace("+0000", "Z")
    run.mkdir(parents=True, exist_ok=False)
    return run


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--run", type=Path, help="existing run folder (report/verdict/backtest-holdout)")
    ap.add_argument("--days", type=int, default=14)
    args = ap.parse_args()
    cfg, hashes = load_config()
    cmd = args.cmd

    if cmd == "check-sources":
        from src.sources import as_markdown, check
        rows = check(cfg)
        run = new_run()
        (run / "source_check.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print(as_markdown(rows))
        log_attempt("check-sources", "endpoint availability and depth", "all", f"{sum(r['ok'] for r in rows)}/{len(rows)} ok -> {run}")
        return
    if cmd == "download":
        from src import bybit_hist, deribit
        bybit_hist.download(cfg)
        deribit.download(cfg)
        log_attempt("download", "deribit trades/dvol/delivery + bybit klines", "all data", "done (see logs/events.jsonl)")
        return
    if cmd == "download-archive":
        from src import bybit_archive
        bybit_archive.download(cfg)
        bybit_archive.compact(cfg)
        log_attempt("download-archive", "bybit option archive ob25/trades/mark", "archive days", "done")
        return
    if cmd == "download-archive-b":
        import yaml
        from src import bybit_archive
        b = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "stageB_archive.yaml").read_text(encoding="utf-8"))["stageB_archive"]
        bybit_archive.download_step_b(cfg, b)
        log_attempt("download-archive-b", "step B raw: selected option books + trades + mark klines", f"{b['first_day']}..{b['last_day']}", "downloaded, not analysed")
        return
    if cmd == "record-bybit":
        raise SystemExit("not needed: the official Bybit archive covers option order books (docs/source_check.md)")

    from src import pipeline
    pipeline.dispatch(cmd, cfg, hashes, args)


if __name__ == "__main__":
    main()
