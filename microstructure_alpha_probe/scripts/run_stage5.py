"""Stage 5 literature hypotheses: archive download, dev run, config freeze, one-time holdout, report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src import stage5_archive as archive  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="fetch + compact archive files of one period")
    p.add_argument("--period", required=True, choices=["dev", "holdout", "pilot_calibration"])
    p.add_argument("--symbols", nargs="*")
    p.add_argument("--days", nargs="*")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("run-dev", help="new runs/stage5/<UTC>/ with H0-H8 on the development period")
    p.add_argument("--smoke", action="store_true", help="BTCUSDT, first 3 dev days, H1-H6 only")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("calibrate", help="archive vs our Stage 2 BTCUSDT recording, 6-12 Oct")
    p.add_argument("--run", required=True)
    sub.add_parser("freeze-config", help="record the config and code hashes as frozen")
    p = sub.add_parser("open-holdout", help="the only command that reads holdout days")
    p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("report-stage5", help="rebuild stage5_report.md and plots from the run tables")
    p.add_argument("--run", required=True)
    args = parser.parse_args(argv)

    section, hashes = archive.load_config(args.config)
    if args.command == "download":
        rows = archive.download(section, args.period, args.symbols, workers=args.workers, days=args.days)
        bad = [r for r in rows if r.get("error") or r.get("missing")]
        print(f"done: {len(rows)} symbol-days, {len(bad)} missing/failed")
        return 0
    from src import stage5_hypotheses as hyp, stage5_protocol as protocol, stage5_report as report  # noqa: E402
    if args.command == "run-dev":
        run = hyp.run_dev(section, hashes, smoke=args.smoke, workers=args.workers)
        report.render(run)
        print(run)
    elif args.command == "calibrate":
        print(hyp.calibrate(section, Path(args.run)))
    elif args.command == "freeze-config":
        print(protocol.freeze(hashes))
    elif args.command == "open-holdout":
        run = Path(args.run)
        protocol.open_holdout(run, hashes)
        hyp.run_holdout(section, hashes, run, workers=args.workers)
        report.render(run)
        print(run)
    elif args.command == "report-stage5":
        print(report.render(Path(args.run)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
