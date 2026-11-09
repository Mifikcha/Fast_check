"""Nasdaq earnings calendar (dates only; historical 'time' is 'time-not-supplied'). Raw JSON per day."""
import json, sys
from datetime import date, timedelta
from common import RAW, http, save_raw

H = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}
d, end = date.fromisoformat(sys.argv[1]), date.fromisoformat(sys.argv[2])
while d <= end:
    rel = f"nasdaq_cal/{d}.json"
    if not (RAW / rel).exists():
        b = http(f"https://api.nasdaq.com/api/calendar/earnings?date={d}", headers=H)
        json.loads(b)
        save_raw(rel, b, f"api.nasdaq.com calendar/earnings date={d}")
    d += timedelta(days=1)
