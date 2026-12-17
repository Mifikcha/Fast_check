"""Stage X1 entry point. Run from xarb_probe/.

  python scripts/run_x1.py freeze --reason "..."     record the config hash (before the first calculation, and on any change)
  python scripts/run_x1.py process dev|ceiling|holdout   download + process free days one by one (resumable)
  python scripts/run_x1.py analyze dev                tables, C1/C2 (writes runs/stageX1/<UTC>/)
  python scripts/run_x1.py choose-holdout             the variant for the control period, from dev only (refused once opened)
  python scripts/run_x1.py open-holdout --reason "..." one-time opening of the control period
  python scripts/run_x1.py holdout                    chosen variant on the control period, C3 and C4
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xarb import common as C  # noqa: E402
from xarb.day import fetch_day, process_day  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("segment", nargs="?")
    ap.add_argument("--reason", default="")
    ap.add_argument("--workers", type=int, default=4)   # fewer when RAM is short; results do not depend on it
    a = ap.parse_args()
    if a.cmd == "freeze":
        if not a.reason:
            raise SystemExit("--reason is required")
        print(C.freeze(a.reason))
        return
    cfg, h = C.check_frozen()
    if a.cmd == "process":
        for day in C.days(cfg, a.segment):
            if (C.DERIVED / day / "DONE").exists():
                continue
            C.ensure_space(cfg["disk"]["reserve_gb"], cfg["disk"]["day_gb"])
            t = time.time()
            fetch_day(cfg, day)
            t1 = time.time()
            process_day(cfg, day, workers=a.workers)
            # before the disk rule can delete this day's raw files: the AMM comparison needs its CEX grid
            subprocess.run([sys.executable, str(C.ROOT / "scripts" / "extract_cex1s.py")], check=True)
            print(f"{day}: fetch {t1 - t:.0f} s, process {time.time() - t1:.0f} s, free {C.free_gb():.1f} GB", flush=True)
            C.log_attempt("process", f"day {day}", a.segment, f"done, config {h[:12]}")
    elif a.cmd == "analyze":
        from xarb.analyze import analyze
        analyze(cfg, h, a.segment)
    elif a.cmd == "choose-holdout":
        import pandas as pd
        from xarb import analyze as A
        if C.holdout_open():
            raise SystemExit("holdout already opened: the choice is final")
        ch = A.choose_holdout(cfg, A.cell_summary(cfg, pd.read_csv(C.DERIVED / "cells_dev.csv", low_memory=False)))
        ch.to_csv(C.REPORTS / "holdout_choice.csv", index=False)
        print(ch.to_string())
    elif a.cmd == "holdout":
        import pandas as pd
        from xarb import analyze as A
        days, ch = C.days(cfg, "holdout"), pd.read_csv(C.REPORTS / "holdout_choice.csv")
        cells = ch.drop_duplicates(["coin", "x", "y"])
        sym = pd.read_csv(C.ROOT / cfg["symbols_table"])
        rows = []
        for day in days:
            for coin, g in cells.groupby("coin"):
                vs = set(g.x) | set(g.y)                    # shortcut: only the chosen venues, so the sanity median has fewer members
                for r in sym[(sym.coin == coin) & sym.venue.isin(vs)].itertuples():
                    C.fetch(day, r.venue, "quotes", r.symbol)
            C.fetch(day, cfg["usd_rate"]["venue"], "quotes", cfg["usd_rate"]["symbol"])
            for r in sym[sym.coin.eq("ETH") & sym.venue.isin(["bybit-spot", "okex", "gate-io", "kucoin", "binance", "coinbase"])].itertuples():
                C.fetch(day, r.venue, "quotes", r.symbol)    # H-C2 needs the ETH grid
            process_day(cfg, day, sorted(cells.coin.unique()), workers=a.workers)
            subprocess.run([sys.executable, str(C.ROOT / "scripts" / "extract_cex1s.py")], check=True)
            for r in cells.itertuples():
                o = A.holdout_cell(cfg, day, r.coin, r.x, r.y, r.real_var)
                if o:
                    rows.append(o)
            print(day, flush=True)
        res = pd.DataFrame(rows)
        res.to_csv(C.REPORTS / "holdout_days.csv", index=False)
        out = A.holdout_c3(cfg, res, ch)
        out.to_csv(C.REPORTS / "holdout_c3.csv", index=False)
        print(out.round(3).to_string())
        C.log_attempt("holdout", "chosen variants", "holdout", f"config {h[:12]}")
    elif a.cmd == "open-holdout":
        if C.holdout_open():
            raise SystemExit("holdout already opened")
        if not a.reason:
            raise SystemExit("--reason is required")
        C.HOLDOUT_LOG.write_text(f"{C.now_utc()}\t{h}\t{a.reason}\n", encoding="utf-8")
        C.log_attempt("open-holdout", a.reason, "holdout", "opened")
    else:
        raise SystemExit(a.cmd)


if __name__ == "__main__":
    main()
