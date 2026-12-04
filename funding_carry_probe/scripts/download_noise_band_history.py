"""Download fixed Binance USD-M 1-minute history for the noise-band check."""

from __future__ import annotations

import csv
import hashlib
import io
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
REPORT = ROOT / "reports/noise_band_binance_download.csv"
FUNDING = ROOT.parent / "tsmom_probe/data/raw/binance/funding"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
           "DOGEUSDT", "LINKUSDT", "AVAXUSDT", "LTCUSDT", "DOTUSDT", "BCHUSDT",
           "UNIUSDT", "AAVEUSDT")
LAST_MONTH = "2026-09"


def fetch(item: tuple[str, str]) -> dict:
    symbol, month = item
    path = RAW / f"binance_um_1m_{symbol}_{month}.zip"
    url = f"https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/1m/{symbol}-1m-{month}.zip"
    if path.exists():
        data = path.read_bytes()
        status = "existing"
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        status = "downloaded"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        name = archive.namelist()[0]
        assert name.endswith(".csv") and archive.testzip() is None
    if status == "downloaded":
        path.write_bytes(data)
    return {"symbol": symbol, "month": month, "status": status, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "path": str(path), "url": url}


if __name__ == "__main__":
    todo = []
    for symbol in SYMBOLS:
        files = sorted((FUNDING / symbol).glob("*-fundingRate-*.zip"))
        assert files, symbol
        first = files[0].stem[-7:]
        for month in pd.period_range(first, LAST_MONTH, freq="M"):
            todo.append((symbol, str(month)))
    print(f"monthly archives: {len(todo)}", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(fetch, item): item for item in todo}
        for future in as_completed(futures):
            item = futures[future]
            try:
                rows.append(future.result())
            except Exception as exc:
                rows.append({"symbol": item[0], "month": item[1], "status": f"ERROR {exc}",
                             "bytes": 0, "sha256": "", "path": "", "url": ""})
            if len(rows) % 100 == 0:
                print(f"completed {len(rows)}/{len(todo)}", flush=True)
    rows.sort(key=lambda row: (row["symbol"], row["month"]))
    with REPORT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    errors = [row for row in rows if row["status"].startswith("ERROR")]
    print(f"downloaded={sum(row['status']=='downloaded' for row in rows)} existing={sum(row['status']=='existing' for row in rows)} errors={len(errors)}", flush=True)
    for row in errors[:20]:
        print(row["symbol"], row["month"], row["status"], flush=True)
    if errors:
        raise SystemExit(1)
