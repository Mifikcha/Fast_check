"""Add closed hourly websocket files (hour < current UTC hour) to the raw manifest, once each."""
import csv, hashlib, time
from datetime import datetime, timezone
from common import MANIFEST, RAW

seen = set()
if MANIFEST.exists():
    seen = {r["path"] for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))}
cur = time.strftime("%Y%m%d/%H", time.gmtime())
with MANIFEST.open("a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    for p in sorted((RAW / "ws").glob("*/*.jsonl.gz")):
        rel = "data/raw/" + p.relative_to(RAW).as_posix()
        if rel in seen or f"{p.parent.name}/{p.name[:2]}" >= cur:
            continue
        b = p.read_bytes()
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), rel, "HL websocket (record_ws.py)",
                    len(b), hashlib.sha256(b).hexdigest()])
