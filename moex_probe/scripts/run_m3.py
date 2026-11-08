"""Stage M3 CLI: fetch-moex | fetch-ext | doc-check | quality | freeze | dev | open-holdout | hashes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import m3_data  # noqa: E402
from src.common import Http  # noqa: E402
from src.m3 import load_m3  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    cfg, hashes = load_m3()
    if a.cmd == "fetch-moex":
        m3_data.moex(Http(max_per_s=5), cfg)
    elif a.cmd == "fetch-ext":
        m3_data.external(Http(max_per_s=5), cfg)
    else:
        from src import m3_run
        getattr(m3_run, a.cmd.replace("-", "_"))(cfg, hashes, a)


if __name__ == "__main__":
    main()
