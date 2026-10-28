# Проверка источников (Stage M1)

*Проверено 2026-10-28T07:42 UTC скриптом `scripts/run_m1.py check-sources`.*

| source | free | depth | frequency | delay | limits | note |
|---|---|---|---|---|---|---|
| ISS 1-min candles, live contract (USDRUBF) | True | see borders | 1 min (also 10 min, 1 h, 1 d) | 16 min | 500 rows per page; anonymous | last candle 2026-10-28 10:26:00 MSK at 10:42 MSK |
| ISS 1-min candles, expired contracts (SiM2) | True | 2020-06-16 10:09:00 .. 2022-06-16 13:59:00 | 1 min | history | 500 rows per page | expired contracts keep minute candles |
| ISS daily history (settle, OI, volume, SWAPRATE = funding of perpetuals) | True | from contract start | 1 day | end of day | 100 rows per page | [['2025-01-09', 102.29, 0.10168, 420150]] |
| ISS order book (orderbook.json) | False | n/a | live | n/a | subscription (MOEX passport / APIM token) | anonymous answer: not_json |
| AlgoPack FO tradestats via ISS | False | n/a | 5 min | n/a | subscription (MOEX passport / APIM token) | anonymous answer: not_json |
| AlgoPack FO obstats via ISS | False | n/a | 5 min | n/a | subscription (MOEX passport / APIM token) | anonymous answer: not_json |
| ISS anonymous trades, today only | True | current day | every trade (with BUYSELL) | ~15 min for anonymous users | page 5000 | no quotes: OFI/OBI impossible; usable only for a free live trade recorder |
| Free orderlog samples (ftp.moex.com, 'Реестры заявок и сделок') | True | one day: 2024-10-01 | every order/quote event, ms | history | Russian Trusted Root CA needed | OrderLog20241001_A.7z, OrderLog20241001_B.7z |
| DataShop orderlog (Тип A full book / B top of book / C trades) | False | derivatives A, B from 2016-01; C from 2000-11 | every event | end of day, month minimum | A: 15 000 RUB/month market, 4 500 RUB/month instrument; B: 4 500 / 1 500; C: 3 750 RUB/month | https://www.moex.com/ru/orders?orderlogs, read 2026-10-28, prices without VAT |
| Real-time 'Ход торгов' (5x5 book for futures) | False | live | live | 0 | 6 200 RUB/month (1-3 months) | https://www.moex.com/ru/orders?realtime, read 2026-10-28 |
| CBR official FX (XML_dynamic) | True | 2022-03 .. today | 1 day | 1 day | none observed | not_json |
| CBR key rate | True | 2022-03 .. today | 1 day | 1 day | none observed | not_json |
| RUSFAR (ISS index) | True | 2022-03 .. today | 1 day | 1 day | none observed | json |
| RUSFARCNY (ISS index) | True | 2022-03 .. today | 1 day | 1 day | none observed | json |
| FRED SOFR / ESTR | True | 2022-03 .. today | 1 day | 1 day | none observed | not_json |
| Broker API (T-Invest, ALOR, Finam) | None | live | book 20-50 levels | 0 | needs a read-only token | user: no token for now (2026-10-28) |

**Вывод.** Бесплатно и с историей: минутные свечи (включая истёкшие контракты), дневная история с фандингом, курсы ЦБ, RUSFAR, SOFR/ESTR. Стакан: история только платно (DataShop, AlgoPack); бесплатно — один день ордерлога (01.10.2024, тип B: сделки и лучшие котировки). Без токена брокера живого стакана нет.
