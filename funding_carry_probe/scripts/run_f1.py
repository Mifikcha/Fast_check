"""Stage F1 command line. Run from funding_carry_probe/: python scripts/run_f1.py <command>."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import CONFIG, HOLDOUT_LOG, LOGS, holdout_open, load_config, now_utc, sha256_file  # noqa: E402


def freeze(cfg, digest):
    out = LOGS / "frozen_hash.txt"
    if out.exists():
        print(out.read_text(encoding="utf-8"))
        raise SystemExit("already frozen: a change needs a new config version")
    LOGS.mkdir(parents=True, exist_ok=True)
    out.write_text(f"config: {CONFIG.name}\nfile_sha256: {sha256_file(CONFIG)}\nsection_sha256: {digest}\nfrozen_utc: {now_utc()}\n",
                   encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def check_frozen(digest):
    text = (LOGS / "frozen_hash.txt").read_text(encoding="utf-8")
    if f"section_sha256: {digest}" not in text:
        raise SystemExit("config differs from the frozen one")


def open_holdout(cfg, digest):
    check_frozen(digest)
    if holdout_open():
        raise SystemExit(f"holdout already opened:\n{HOLDOUT_LOG.read_text(encoding='utf-8')}")
    sel = json.loads((LOGS / "rule_c_selected.json").read_text(encoding="utf-8"))  # must be frozen before
    pred = LOGS / "predict_selected.json"
    entry = {"utc": now_utc(), "config_section_sha256": digest, "rule_c": sel,
             "predict_selected": json.loads(pred.read_text(encoding="utf-8")) if pred.exists() else "step 5 skipped or not run",
             "versions": {"reconstruction": cfg["reconstruction"]["main_variant"], "rule_c": sel["name"],
                          "code": {p.name: sha256_file(p) for p in sorted((CONFIG.parents[1] / "src").glob("*.py"))}}}
    HOLDOUT_LOG.write_text(json.dumps(entry, indent=1) + "\n", encoding="utf-8")
    print(HOLDOUT_LOG.read_text(encoding="utf-8"))


def main(cmd):
    sys.stdout.reconfigure(encoding="utf-8")
    cfg, digest = load_config()
    if cmd == "freeze":
        return freeze(cfg, digest)
    check_frozen(digest)
    if cmd == "download":
        from src.download import download_all
        return download_all(cfg)
    if cmd == "clean":
        from src.clean import clean_all
        return clean_all(cfg)
    if cmd == "reconstruct":
        from src.reconstruct import run
        return run(cfg)
    if cmd == "ceiling_dev":
        from src.ceiling import run_dev
        return run_dev(cfg)
    if cmd == "open_holdout":
        return open_holdout(cfg, digest)
    if cmd == "holdout":
        from src.ceiling import run_holdout
        return run_holdout(cfg)
    if cmd == "predict_dev":
        from src.predict import run_dev
        return run_dev(cfg)
    if cmd == "predict_holdout":
        from src.predict import run_holdout
        return run_holdout(cfg)
    if cmd == "verdict":
        from src.verdict import write
        return write(cfg)
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv[1])
