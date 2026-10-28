"""check-sources: availability and depth of every input; whether delisted Binance contracts are in the archive."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from . import binance
from .common import REPO, Http, md, now_utc


def check(cfg: dict[str, Any], http: Http) -> dict[str, Any]:
    rows = []
    syms = binance.symbols(http, cfg)
    with ThreadPoolExecutor(8) as ex:
        lists = dict(zip(syms, ex.map(lambda s: binance.listing(http, cfg, "klines_1d", s), syms)))
    span = pd.DataFrame([{"symbol": s, "first": min(k["month"] for k in v), "last": max(k["month"] for k in v), "months": len(v)}
                         for s, v in lists.items() if v])
    last = cfg["data"]["last_month"]
    delisted = span[span["last"] < last]
    rows.append({"source": "Binance archive klines 1d (USDT perps)", "ok": len(span) > 0,
                 "detail": f"{len(span)} symbols with files in {cfg['data']['first_month']}..{last}; first month {span['first'].min()}; "
                           f"delisted (last file before {last}): {len(delisted)}"})
    for kind in ("klines_1h", "mark_1h", "funding"):
        ks = binance.listing(http, cfg, kind, "BTCUSDT")
        rows.append({"source": f"Binance archive {kind} BTCUSDT", "ok": bool(ks),
                     "detail": f"{len(ks)} months {ks[0]['month'] if ks else '-'}..{ks[-1]['month'] if ks else '-'}"})
    for kind in ("klines_1h", "funding"):
        ks = binance.listing(http, cfg, kind, "LUNAUSDT")
        rows.append({"source": f"Binance archive {kind} LUNAUSDT (delisted 2022)", "ok": bool(ks),
                     "detail": f"{len(ks)} months {ks[0]['month'] if ks else '-'}..{ks[-1]['month'] if ks else '-'}"})
    ck = http.get(f"{cfg['data']['binance_archive']}/data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2020-01.zip.CHECKSUM")
    rows.append({"source": "Binance .CHECKSUM files", "ok": ck is not None, "detail": ck[0].decode()[:80] if ck else "absent"})
    for name, path in (("Binance REST fundingRate", "/fapi/v1/fundingRate?symbol=BTCUSDT&limit=2"),
                       ("Binance REST klines", "/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=2"),
                       ("Binance REST markPriceKlines", "/fapi/v1/markPriceKlines?symbol=BTCUSDT&interval=1h&limit=2")):
        got = http.get(cfg["data"]["binance_rest"] + path)
        rows.append({"source": name, "ok": got is not None, "detail": got[0].decode()[:100] if got else "404"})
    got = http.get(cfg["data"]["bybit_rest"] + "/v5/market/instruments-info?category=linear&symbol=BTCUSDT")
    rows.append({"source": "Bybit REST instruments-info", "ok": got is not None and json.loads(got[0])["retCode"] == 0,
                 "detail": "lotSizeFilter present" if got and "lotSizeFilter" in got[0].decode() else "?"})
    f2 = REPO / cfg["data"]["f2_clean"]
    k = pd.read_parquet(f2 / "last_1h.parquet", columns=["ts", "symbol"])
    f = pd.read_parquet(f2 / "funding.parquet", columns=["ts", "symbol"])
    rows.append({"source": "Bybit local F2 hourly klines (last)", "ok": len(k) > 0,
                 "detail": f"{k['symbol'].nunique()} symbols, {k['ts'].min():%Y-%m-%d}..{k['ts'].max():%Y-%m-%d %H:%M}"})
    rows.append({"source": "Bybit local F2 funding", "ok": len(f) > 0,
                 "detail": f"{f['symbol'].nunique()} symbols, {f['ts'].min():%Y-%m-%d}..{f['ts'].max():%Y-%m-%d %H:%M}"})
    sd = pd.read_csv(REPO / cfg["data"]["stage4_spread_depth"])
    rows.append({"source": "Stage 4 spread_depth.csv", "ok": len(sd) > 0, "detail": f"{len(sd)} symbols"})
    return {"utc": now_utc(), "rows": rows, "delisted_examples": delisted.sort_values("last").head(15).to_dict("records"),
            "n_symbols": len(span), "n_delisted": len(delisted),
            "symbols_by_first_year": span["first"].str[:4].value_counts().sort_index().to_dict()}


def as_markdown(res: dict[str, Any]) -> str:
    return f"""# Проверка источников (Stage T1)

Время проверки: {res['utc']}.

{md(pd.DataFrame(res['rows']))}

## Делистингованные контракты в архиве Binance

Символов USDT-перпетуалов с файлами: **{res['n_symbols']}**; из них без файла за последний месяц (сняты с торгов): **{res['n_delisted']}**.
Первые по дате снятия:

{md(pd.DataFrame(res['delisted_examples']))}

Символов по году первого файла: {res['symbols_by_first_year']}.

## Решения

- Основная история — архив `data.binance.vision`, месячные файлы до 2026-09; октябрь 2026 берётся из публичного REST
  (месячного файла ещё нет, дневные файлы фандинга не публикуются).
- Целостность: размер и MD5 из листинга S3 (ETag) и `Content-Length` — для всех файлов; `.CHECKSUM` (SHA-256) —
  для входов P&L (часовые свечи, марк-цена, фандинг). Для дневных свечей (только оборот и сигнал) `.CHECKSUM` не качается:
  это вдвое меньше запросов при лимите 5 в секунду, а MD5 из листинга проверяет те же байты.
"""
