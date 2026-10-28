# Проверка источников (Stage T1)

Время проверки: 2026-10-27T18:48:46+00:00.

| source | ok | detail |
|---|---|---|
| Binance archive klines 1d (USDT perps) | True | 900 symbols with files in 2019-09..2026-09; first month 2020-01; delisted (last file before 2026-09): 31 |
| Binance archive klines_1h BTCUSDT | True | 81 months 2020-01..2026-09 |
| Binance archive mark_1h BTCUSDT | True | 81 months 2020-01..2026-09 |
| Binance archive funding BTCUSDT | True | 81 months 2020-01..2026-09 |
| Binance archive klines_1h LUNAUSDT (delisted 2022) | True | 17 months 2021-01..2022-05 |
| Binance archive funding LUNAUSDT (delisted 2022) | True | 17 months 2021-01..2022-05 |
| Binance .CHECKSUM files | True | 512a1d725c8df97a1bbbee4f118e730e9628500a8f271c9e59d2a7fc5fbfcfcc  BTCUSDT-1h-202 |
| Binance REST fundingRate | True | [{"symbol":"BTCUSDT","fundingTime":1793088000001,"fundingRate":"0.00008696","markPrice":"79770.00000 |
| Binance REST klines | True | [[1792972800000,"80114.30","80819.40","79321.80","80115.90","131321.137",1793059199999,"10510536859. |
| Binance REST markPriceKlines | True | [[1793120400000,"80638.64838406","80800.10000000","80472.60000000","80472.70000000","0",179312399999 |
| Bybit REST instruments-info | True | lotSizeFilter present |
| Bybit local F2 hourly klines (last) | True | 80 symbols, 2021-10-01..2026-10-23 23:00 |
| Bybit local F2 funding | True | 80 symbols, 2021-07-08..2026-10-23 20:00 |
| Stage 4 spread_depth.csv | True | 80 symbols |

## Делистингованные контракты в архиве Binance

Символов USDT-перпетуалов с файлами: **900**; из них без файла за последний месяц (сняты с торгов): **31**.
Первые по дате снятия:

| symbol | first | last | months |
|---|---|---|---|
| LENDUSDT | 2020-07 | 2020-11 | 5 |
| DOTECOUSDT | 2021-01 | 2021-02 | 2 |
| BZRXUSDT | 2020-09 | 2021-12 | 16 |
| BTTUSDT | 2021-04 | 2022-01 | 10 |
| NUUSDT | 2021-10 | 2022-02 | 5 |
| KEEPUSDT | 2021-06 | 2022-02 | 9 |
| 1000BTTCUSDT | 2022-01 | 2022-04 | 4 |
| YFIIUSDT | 2020-09 | 2022-04 | 20 |
| LUNAUSDT | 2021-01 | 2022-05 | 17 |
| AKROUSDT | 2021-01 | 2022-05 | 17 |
| ANCUSDT | 2022-03 | 2022-05 | 3 |
| DODOUSDT | 2021-02 | 2022-05 | 16 |
| HNTUSDT | 2020-09 | 2024-05 | 45 |
| BLUEBIRDUSDT | 2022-11 | 2024-05 | 19 |
| MBLUSDT | 2023-11 | 2024-05 | 7 |

Символов по году первого файла: {'2020': 81, '2021': 59, '2022': 26, '2023': 99, '2024': 131, '2025': 242, '2026': 262}.

## Решения

- Основная история — архив `data.binance.vision`, месячные файлы до 2026-09; октябрь 2026 берётся из публичного REST
  (месячного файла ещё нет, дневные файлы фандинга не публикуются).
- Целостность: размер и MD5 из листинга S3 (ETag) и `Content-Length` — для всех файлов; `.CHECKSUM` (SHA-256) —
  для входов P&L (часовые свечи, марк-цена, фандинг). Для дневных свечей (только оборот и сигнал) `.CHECKSUM` не качается:
  это вдвое меньше запросов при лимите 5 в секунду, а MD5 из листинга проверяет те же байты.
