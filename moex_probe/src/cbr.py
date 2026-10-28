"""Rates: CBR official FX rates and key rate, RUSFAR / RUSFARCNY (ISS), SOFR / ESTR (FRED). Raw files immutable."""

from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd

from .common import RAW, Http, read_raw, research_end, write_raw
from . import iss


def _get(http: Http, url: str, name: str) -> str:
    raw = RAW / "rates" / name
    if not raw.exists():
        body = http.get(url)
        write_raw(raw, url, body.decode("cp1251" if "XML_dynamic" in url else "utf-8").encode("utf-8"))
    return read_raw(raw)["body"]


def _span(cfg: dict[str, Any]) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(cfg["periods"]["research"][0]) - pd.Timedelta(days=10), research_end(cfg)


def cbr_fx(http: Http, code: str, cfg: dict[str, Any]) -> pd.Series:
    """Official rate by the date it applies to (set by the CBR on the previous business day)."""
    a, b = _span(cfg)
    url = (f"https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1={a:%d/%m/%Y}&date_req2={b:%d/%m/%Y}"
           f"&VAL_NM_RQ={code}")
    body = _get(http, url, f"cbr_{code}_{a.date()}_{b.date()}.json.gz")
    rows = re.findall(r'Date="(\d\d\.\d\d\.\d{4})".*?<Nominal>(\d+)</Nominal><Value>([\d,]+)</Value>', body)
    s = pd.Series({pd.Timestamp(pd.to_datetime(d, dayfirst=True)): float(v.replace(",", ".")) / int(n) for d, n, v in rows})
    return s.sort_index().rename(code)


def key_rate(http: Http, cfg: dict[str, Any]) -> pd.Series:
    a, b = _span(cfg)
    url = (f"https://www.cbr.ru/hd_base/KeyRate/?UniDbQuery.Posted=True&UniDbQuery.From={a:%d.%m.%Y}"
           f"&UniDbQuery.To={b:%d.%m.%Y}")
    body = _get(http, url, f"cbr_keyrate_{a.date()}_{b.date()}.json.gz")
    rows = re.findall(r"<td>(\d\d\.\d\d\.\d{4})</td>\s*<td>([\d,]+)</td>", body)
    return pd.Series({pd.to_datetime(d, dayfirst=True): float(v.replace(",", ".")) for d, v in rows}).sort_index().rename("key_rate")


def iss_index(http: Http, secid: str, cfg: dict[str, Any]) -> pd.Series:
    """Daily CLOSE of an ISS index (RUSFAR, RUSFARCNY, IMOEX), % p.a. for rates."""
    a, b = _span(cfg)
    h = iss.history(http, secid, str(a.date()), str(b.date()), cfg, path="stock/markets/index", board=None)
    return h.set_index("TRADEDATE")["CLOSE"].astype(float).rename(secid)


def fred(http: Http, series_id: str, cfg: dict[str, Any]) -> pd.Series:
    a, b = _span(cfg)
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={a.date()}&coed={b.date()}"
    df = pd.read_csv(io.StringIO(_get(http, url, f"fred_{series_id}_{a.date()}_{b.date()}.json.gz")))
    return pd.to_numeric(df.set_index(pd.to_datetime(df.iloc[:, 0])).iloc[:, 1], errors="coerce").dropna().rename(series_id)
