"""check-sources: what is free, how deep, how fresh. Live probes where possible; DataShop prices read on 2026-10-28."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from .common import DOCS, Http, md

ISS = "https://iss.moex.com/iss/"


def _probe(http: Http, url: str) -> tuple[str, Any]:
    try:
        body = http.get(url)
    except Exception as exc:  # noqa: BLE001 - recorded as a finding
        return "error", repr(exc)[:200]
    if body is None:
        return "404", None
    try:
        return "json", json.loads(body)
    except ValueError:
        return "not_json", body[:120].decode("utf-8", "replace")


def check_sources(http: Http, cfg: dict[str, Any]) -> dict[str, Any]:
    now_msk = datetime.now(timezone.utc).astimezone(ZoneInfo("Europe/Moscow")).replace(tzinfo=None)
    rows = []

    kind, d = _probe(http, ISS + f"engines/futures/markets/forts/securities/USDRUBF/candles.json?iss.meta=off&interval=1"
                                 f"&from={now_msk.date()}&till={now_msk.date()}&start=0")
    last = None
    if kind == "json" and d["candles"]["data"]:
        # page 0 may not be the last page: walk to the end of today's candles
        pos, last = 0, d["candles"]["data"][-1][6]
        while len(d["candles"]["data"]) == 500:
            pos += 500
            kind, d = _probe(http, ISS + f"engines/futures/markets/forts/securities/USDRUBF/candles.json?iss.meta=off"
                                         f"&interval=1&from={now_msk.date()}&till={now_msk.date()}&start={pos}")
            last = d["candles"]["data"][-1][6] if d["candles"]["data"] else last
    delay = (now_msk - pd.Timestamp(last)).total_seconds() / 60 if last else None
    rows.append({"source": "ISS 1-min candles, live contract (USDRUBF)", "free": kind == "json", "depth": "see borders",
                 "frequency": "1 min (also 10 min, 1 h, 1 d)", "delay": f"{delay:.0f} min" if delay is not None else "n/a",
                 "limits": "500 rows per page; anonymous", "note": f"last candle {last} MSK at {now_msk:%H:%M} MSK"})

    kind, d = _probe(http, ISS + "engines/futures/markets/forts/securities/SiM2/candleborders.json?iss.meta=off")
    b1 = [r for r in d["borders"]["data"] if r[2] == 1] if kind == "json" else []
    rows.append({"source": "ISS 1-min candles, expired contracts (SiM2)", "free": bool(b1),
                 "depth": f"{b1[0][0]} .. {b1[0][1]}" if b1 else "none", "frequency": "1 min", "delay": "history",
                 "limits": "500 rows per page", "note": "expired contracts keep minute candles"})

    kind, d = _probe(http, ISS + "history/engines/futures/markets/forts/securities/USDRUBF.json?iss.meta=off"
                                 "&from=2025-01-09&till=2025-01-10&history.columns=TRADEDATE,SETTLEPRICE,SWAPRATE,OPENPOSITION")
    rows.append({"source": "ISS daily history (settle, OI, volume, SWAPRATE = funding of perpetuals)", "free": kind == "json",
                 "depth": "from contract start", "frequency": "1 day", "delay": "end of day", "limits": "100 rows per page",
                 "note": str(d["history"]["data"][:1]) if kind == "json" else d})

    for name, url in [("ISS order book (orderbook.json)", ISS + "engines/futures/markets/forts/securities/USDRUBF/orderbook.json"),
                      ("AlgoPack FO tradestats via ISS", ISS + "datashop/algopack/fo/tradestats.json?date=2025-06-02"),
                      ("AlgoPack FO obstats via ISS", ISS + "datashop/algopack/fo/obstats.json?date=2025-06-02")]:
        kind, d = _probe(http, url)
        rows.append({"source": name, "free": False, "depth": "n/a", "frequency": "5 min" if "algopack" in url else "live",
                     "delay": "n/a", "limits": "subscription (MOEX passport / APIM token)",
                     "note": f"anonymous answer: {kind}"})

    kind, d = _probe(http, ISS + "engines/futures/markets/forts/securities/USDRUBF/trades.json?iss.meta=off")
    rows.append({"source": "ISS anonymous trades, today only", "free": kind == "json", "depth": "current day",
                 "frequency": "every trade (with BUYSELL)", "delay": "~15 min for anonymous users", "limits": "page 5000",
                 "note": "no quotes: OFI/OBI impossible; usable only for a free live trade recorder"})

    body = http.get("https://ftp.moex.com/pub/info/data/Derivatives%20Market/").decode()
    files = [p.split("</A>")[0].split(">")[-1] for p in body.split("<A HREF=")[2:]]
    rows.append({"source": "Free orderlog samples (ftp.moex.com, 'Реестры заявок и сделок')", "free": True,
                 "depth": "one day: 2024-10-01", "frequency": "every order/quote event, ms",
                 "delay": "history", "limits": "Russian Trusted Root CA needed", "note": ", ".join(files)})

    rows.append({"source": "DataShop orderlog (Тип A full book / B top of book / C trades)", "free": False,
                 "depth": "derivatives A, B from 2016-01; C from 2000-11", "frequency": "every event",
                 "delay": "end of day, month minimum",
                 "limits": "A: 15 000 RUB/month market, 4 500 RUB/month instrument; B: 4 500 / 1 500; C: 3 750 RUB/month",
                 "note": "https://www.moex.com/ru/orders?orderlogs, read 2026-10-28, prices without VAT"})
    rows.append({"source": "Real-time 'Ход торгов' (5x5 book for futures)", "free": False, "depth": "live",
                 "frequency": "live", "delay": "0", "limits": "6 200 RUB/month (1-3 months)",
                 "note": "https://www.moex.com/ru/orders?realtime, read 2026-10-28"})

    for name, url in [("CBR official FX (XML_dynamic)", "https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1=01/03/2022&date_req2=03/03/2022&VAL_NM_RQ=R01235"),
                      ("CBR key rate", "https://www.cbr.ru/hd_base/KeyRate/?UniDbQuery.Posted=True&UniDbQuery.From=01.03.2022&UniDbQuery.To=03.03.2022"),
                      ("RUSFAR (ISS index)", ISS + "history/engines/stock/markets/index/securities/RUSFAR.json?iss.meta=off&from=2022-03-01&till=2022-03-10"),
                      ("RUSFARCNY (ISS index)", ISS + "history/engines/stock/markets/index/securities/RUSFARCNY.json?iss.meta=off&from=2022-03-01&till=2022-03-10"),
                      ("FRED SOFR / ESTR", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR&cosd=2022-03-01&coed=2022-03-10")]:
        kind, d = _probe(http, url)
        rows.append({"source": name, "free": kind in ("json", "not_json"), "depth": "2022-03 .. today", "frequency": "1 day",
                     "delay": "1 day", "limits": "none observed", "note": kind})
    rows.append({"source": "Broker API (T-Invest, ALOR, Finam)", "free": None, "depth": "live", "frequency": "book 20-50 levels",
                 "delay": "0", "limits": "needs a read-only token", "note": "user: no token for now (2026-10-28)"})

    table = pd.DataFrame(rows)
    out = {"utc": datetime.now(timezone.utc).isoformat(), "sources": rows}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "source_check.md").write_text(
        "# Проверка источников (Stage M1)\n\n"
        f"*Проверено {out['utc'][:16]} UTC скриптом `scripts/run_m1.py check-sources`.*\n\n" + md(table) +
        "\n\n**Вывод.** Бесплатно и с историей: минутные свечи (включая истёкшие контракты), дневная история с фандингом, "
        "курсы ЦБ, RUSFAR, SOFR/ESTR. Стакан: история только платно (DataShop, AlgoPack); бесплатно — один день ордерлога "
        "(01.10.2024, тип B: сделки и лучшие котировки). Без токена брокера живого стакана нет.\n", encoding="utf-8")
    return out
