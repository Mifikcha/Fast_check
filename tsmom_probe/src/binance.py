"""Binance USDT-M archive (data.binance.vision) and the public REST tail for October 2026.

Raw files are immutable: written once (atomically), never overwritten; a re-run only adds what is missing.
Every archive file is checked against the S3 listing (size and MD5 = ETag) and the HTTP Content-Length;
P&L inputs (1h klines, 1h mark klines, funding) are also checked against the `.CHECKSUM` (SHA-256) next to them.
Each file gets a sidecar `.meta.json` with URL, time received and the checks.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import urllib.error
from urllib.parse import quote
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pandas as pd

from .common import RAW, Http, log_event, now_utc

NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
BIN = RAW / "binance"
KINDS = {  # name -> (archive dir under monthly/, interval subdir, verify .CHECKSUM)
    "klines_1d": ("klines", "1d", False),
    "klines_1h": ("klines", "1h", True),
    "mark_1h": ("markPriceKlines", "1h", True),
    "funding": ("fundingRate", None, True),
}


def _write_once(path: Path, data: bytes) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _list(http: Http, cfg: dict[str, Any], prefix: str, delimiter: bool) -> tuple[list[str], list[dict[str, Any]]]:
    """All common prefixes or keys (with Size and ETag) under an S3 prefix, following pagination."""
    prefixes, keys, marker = [], [], ""
    while True:
        url = f"{cfg['data']['binance_listing']}?prefix={quote(prefix)}" + ("&delimiter=/" if delimiter else "") + f"&marker={quote(marker)}"
        body, _ = http.get(url)
        root = ElementTree.fromstring(body)
        prefixes += [p.findtext(f"{NS}Prefix") for p in root.iter(f"{NS}CommonPrefixes")]
        for c in root.iter(f"{NS}Contents"):
            keys.append({"key": c.findtext(f"{NS}Key"), "size": int(c.findtext(f"{NS}Size")),
                         "etag": c.findtext(f"{NS}ETag").strip('"'), "last_modified": c.findtext(f"{NS}LastModified")})
        if root.findtext(f"{NS}IsTruncated") != "true":
            return prefixes, keys
        marker = root.findtext(f"{NS}NextMarker") or (keys[-1]["key"] if keys else prefixes[-1])


def symbols(http: Http, cfg: dict[str, Any]) -> list[str]:
    """All USDT perpetual symbols in the 1d kline archive (current and delisted; dated contracts have '_')."""
    path = BIN / "listing" / "klines_symbols.json"
    if not path.exists():
        prefixes, _ = _list(http, cfg, "data/futures/um/monthly/klines/", True)
        _write_once(path, json.dumps({"received_utc": now_utc(), "prefixes": prefixes}).encode())
    prefixes = json.loads(path.read_text())["prefixes"]
    names = [p.rstrip("/").split("/")[-1] for p in prefixes]
    return sorted(s for s in names if s.endswith(cfg["data"]["quote"]) and "_" not in s)


def listing(http: Http, cfg: dict[str, Any], kind: str, sym: str) -> list[dict[str, Any]]:
    """Monthly zip files of one symbol and kind within [first_month, last_month], from a write-once listing."""
    path = BIN / "listing" / kind / f"{sym}.json"
    if not path.exists():
        d, iv, _ = KINDS[kind]
        prefix = f"data/futures/um/monthly/{d}/{sym}/" + (f"{iv}/" if iv else "")
        _, keys = _list(http, cfg, prefix, False)
        _write_once(path, json.dumps({"received_utc": now_utc(), "prefix": prefix, "keys": keys}).encode())
    keys = json.loads(path.read_text())["keys"]
    lo, hi = cfg["data"]["first_month"], cfg["data"]["last_month"]
    out = []
    for k in keys:
        m = re.search(r"(\d{4}-\d{2})\.zip$", k["key"])
        if m and lo <= m.group(1) <= hi:
            out.append({**k, "month": m.group(1)})
    return out


def _fetch(http: Http, cfg: dict[str, Any], kind: str, sym: str, k: dict[str, Any]) -> str:
    path = BIN / kind / sym / k["key"].split("/")[-1]
    if path.exists():
        return "skip"
    url = f"{cfg['data']['binance_archive']}/{quote(k['key'])}"
    got = http.get(url)
    if got is None:
        log_event("missing", url=url)
        return "missing"
    body, headers = got
    md5 = hashlib.md5(body).hexdigest()
    meta = {"url": url, "received_utc": now_utc(), "bytes": len(body), "content_length": headers.get("content-length"),
            "listing_size": k["size"], "md5": md5, "etag": k["etag"], "sha256": hashlib.sha256(body).hexdigest(),
            "size_ok": len(body) == k["size"], "md5_ok": md5 == k["etag"] or "-" in k["etag"]}
    if KINDS[kind][2]:
        ck = http.get(url + ".CHECKSUM")
        meta["checksum"] = ck[0].decode().split()[0] if ck else None
        meta["checksum_ok"] = (meta["checksum"] == meta["sha256"]) if ck else None
    if not (meta["size_ok"] and meta["md5_ok"] and meta.get("checksum_ok", True) is not False):
        log_event("integrity_fail", **meta)
        raise RuntimeError(f"integrity check failed: {url}")
    _write_once(path.with_name(path.name + ".meta.json"), json.dumps(meta).encode())
    _write_once(path, body)
    return "ok"


def download(http: Http, cfg: dict[str, Any], kind: str, syms: list[str] | dict[str, set[str]], workers: int = 8,
             from_first: bool = False) -> dict[str, int]:
    """All months of each symbol, or only the given months when `syms` maps symbol -> months;
    `from_first`: every month from the first given one on (a small residual position can outlive universe membership)."""
    def wanted(s, m):
        return not isinstance(syms, dict) or (m >= min(syms[s]) if from_first else m in syms[s])
    with ThreadPoolExecutor(workers) as ex:
        lists = dict(zip(syms, ex.map(lambda s: listing(http, cfg, kind, s), syms)))
        jobs = [(s, k) for s in syms for k in lists[s] if wanted(s, k["month"])]
        res = list(ex.map(lambda j: _fetch(http, cfg, kind, *j), jobs))
    counts = {r: res.count(r) for r in set(res)}
    log_event("download", series=kind, symbols=len(syms), files=len(jobs), **counts)
    return counts


# --------------------------------------------------------------------------- REST: October 2026 tail and 2019 warm-up

REST = {"klines_1d": ("/fapi/v1/klines", "1d"), "klines_1h": ("/fapi/v1/klines", "1h"),
        "mark_1h": ("/fapi/v1/markPriceKlines", "1h"), "funding": ("/fapi/v1/fundingRate", None)}


def rest_range(http: Http, cfg: dict[str, Any], kind: str, syms: list[str], part: str, workers: int = 4) -> dict[str, int]:
    """One REST request per symbol (<= 1000 rows): part="tail" = after last_month .. end_utc (no monthly file yet),
    part="warmup" = 2019-09-01 .. 2020-01-01 (the archive starts in 2020-01; only for symbols still served by REST)."""
    if part == "tail":
        start = pd.Timestamp(cfg["data"]["last_month"] + "-01", tz="UTC") + pd.offsets.MonthBegin(1)
        end = pd.Timestamp(cfg["data"]["end_utc"])
    else:
        start, end = pd.Timestamp(cfg["segments"]["warmup"][0], tz="UTC"), pd.Timestamp(cfg["segments"]["dev"][0], tz="UTC") - pd.Timedelta(days=5)
    path_, iv = REST[kind]

    def one(sym: str) -> str:
        path = BIN / f"rest_{part}" / kind / f"{sym}.json.gz"
        if path.exists():
            return "skip"
        q = f"symbol={quote(sym)}&startTime={int(start.timestamp() * 1000)}&endTime={int(end.timestamp() * 1000) - 1}&limit=1000"
        url = f"{cfg['data']['binance_rest']}{path_}?{q}" + (f"&interval={iv}" if iv else "")
        try:
            got = http.get(url)
        except urllib.error.HTTPError as exc:                      # 400 = symbol no longer exists
            log_event("rest_error", url=url, error=repr(exc))
            return "error"
        if got is None:
            return "missing"
        rec = {"url": url, "received_utc": now_utc(), "body": got[0].decode()}
        if len(json.loads(rec["body"])) >= 1000:
            raise RuntimeError(f"REST answer truncated at 1000 rows: {url}")
        _write_once(path, gzip.compress(json.dumps(rec).encode()))
        return "ok"

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, syms))
    counts = {r: res.count(r) for r in set(res)}
    log_event("rest", part=part, series=kind, symbols=len(syms), **counts)
    return counts


def rest_gaps(http: Http, cfg: dict[str, Any], kind: str, gaps: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]) -> dict[str, int]:
    """Hours missing inside archive months (archive defects), one REST request per contiguous gap [a, b)."""
    path_, iv = REST[kind]
    res = []
    for sym, ranges in gaps.items():
        for a, b in ranges:
            path = BIN / "rest_gap" / kind / f"{sym}_{a:%Y%m%d%H}.json.gz"
            if path.exists():
                res.append("skip")
                continue
            url = (f"{cfg['data']['binance_rest']}{path_}?symbol={quote(sym)}&startTime={int(a.timestamp() * 1000)}"
                   f"&endTime={int(b.timestamp() * 1000) - 1}&limit=1000" + (f"&interval={iv}" if iv else ""))
            try:
                got = http.get(url)
            except urllib.error.HTTPError as exc:
                log_event("rest_error", url=url, error=repr(exc))
                res.append("error")
                continue
            rows = json.loads(got[0]) if got else []
            if not rows:
                res.append("empty")
                continue
            _write_once(path, gzip.compress(json.dumps({"url": url, "received_utc": now_utc(), "body": got[0].decode()}).encode()))
            res.append("ok")
    counts = {r: res.count(r) for r in set(res)}
    log_event("rest", part="gap", series=kind, symbols=len(gaps), **counts)
    return counts


# --------------------------------------------------------------------------- parsing

KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
         "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def _csv(data: bytes, names: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        raw = z.read(z.namelist()[0])
    has_header = not raw[:1].isdigit()
    return pd.read_csv(io.BytesIO(raw), header=0 if has_header else None, names=None if has_header else names)


def read_kind(kind: str, sym: str) -> pd.DataFrame:
    """Archive months + REST tail of one symbol, as a frame with `ts` (UTC) and the source of each row."""
    frames = []
    for f in sorted((BIN / kind / sym).glob("*.zip")):
        if kind == "funding":
            df = _csv(f.read_bytes(), ["calc_time", "funding_interval_hours", "last_funding_rate"])
            frames.append(pd.DataFrame({"ts": df["calc_time"], "rate": df["last_funding_rate"].astype(float),
                                        "interval_h": df["funding_interval_hours"], "src": "archive"}))
        else:
            df = _csv(f.read_bytes(), KCOLS)
            df.columns = KCOLS[: len(df.columns)]
            frames.append(df.assign(ts=df["open_time"], src="archive"))
    rests = [(p, BIN / f"rest_{p}" / kind / f"{sym}.json.gz") for p in ("warmup", "tail")]
    rests += [("gap", f) for f in sorted((BIN / "rest_gap" / kind).glob(f"{sym}_*.json.gz"))]
    for part, rest in rests:
        rows = json.loads(json.loads(gzip.decompress(rest.read_bytes()))["body"]) if rest.exists() else []
        if rows and kind == "funding":
            frames.append(pd.DataFrame({"ts": [r["fundingTime"] for r in rows], "rate": [float(r["fundingRate"]) for r in rows],
                                        "interval_h": float("nan"), "src": f"rest_{part}"}))
        elif rows:
            df = pd.DataFrame(rows, columns=KCOLS)
            frames.append(df.assign(ts=df["open_time"], src=f"rest_{part}"))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(pd.to_numeric(df["ts"]), unit="ms", utc=True)
    if kind != "funding":
        for c in ("open", "high", "low", "close", "volume", "quote_volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[["ts", "open", "high", "low", "close", "volume", "quote_volume", "src"]]
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
