# Проверка источников (check-sources)

Дата: 2026-10-27, из сети пользователя (Windows, без прокси/VPN). Машинный результат: `runs/stageV1/<UTC>/source_check.json`
(команда `python scripts/run_v1.py check-sources`). Всё — публичные эндпоинты без ключей.

| Ряд | Эндпоинт | Доступен | Глубина истории (отдельный запрос в прошлое) |
|---|---|---|---|
| Сделки опционов Deribit | `history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time` | да | 2021-03-01 07:00 UTC: 335 сделок BTC за час; 2024-06-07: 688; 2026-10-23: 255. Поля `iv`, `mark_price`, `index_price`, `amount`, `direction`, `trade_id`, `block_trade_id` есть |
| То же через `www.deribit.com` | `www.deribit.com/api/v2/public/...` | да, но **без истории** | за 2021-03-01 — 0 сделок: старые сделки отдаёт только `history.` |
| DVOL BTC, ETH | `get_volatility_index_data`, 3600 с | да | ряд начинается 2021-03-24 (первая точка), пагинация `continuation` назад |
| Цены поставки | `get_delivery_prices` (`btc_usd`, `eth_usd`) | да | BTC с 2016-03-18 (2651 дней), ETH с 2019-03-29 (2491) |
| Свечи Bybit index/mark/last 1m | `/v5/market/index-price-kline`, `mark-price-kline`, `kline` | да | index и last BTCUSDT с 2021-03-01; mark ETHUSDT с 2021-03-15 (первые 2 недели марта 2021 нет — до начала разработки 2021-04-02, не мешает) |
| Опционы Bybit (спецификации, котировки сейчас) | `/v5/market/instruments-info`, `/v5/market/tickers` (`category=option`) | да | 624 инструмента BTC, 538 ETH; поля `bid1Price…underlyingPrice` есть |
| **Архив Bybit: стакан опционов** | `quote-saver.bycsi.com/orderbook/option/{BTC,ETH}/{day}_{coin}_USDT.ob25.zip` | да | **с 2026-03-10** (2026-03-09 → 404). Snapshot + delta, 25 уровней, все страйки монеты в одном файле; 1,3–2,5 ГБ ZIP в день |
| Архив Bybit: сделки опционов | `public.bybit.com/trade/option/{coin}/{day}_{coin}_USDT.trades.csv.zip` | да | с 2026-03-10; поля `price, amount, iv, index_price, mark_price` |
| Архив Bybit: марк-свечи опционов | `public.bybit.com/mark_kline/option/{coin}/{day}_{coin}_USDT.OHLC.csv.zip` | да | с 2026-03-10; минутные OHLC марк-цены **и дельта, гамма, вега, тета** каждого инструмента |

## Какой вариант котировок Bybit использован и почему

ТЗ требует сначала официальный архив. На странице [history-data](https://www.bybit.com/en/derivative-activity/history-data)
в разделе Option есть продукты **OrderBook**, **Public Trading History** и **Mark Price Kline** для BTC и ETH. Список файлов
страница получает через `x-api/quote/public/support/download/list-files`; прямой запрос к этому адресу из скрипта Akamai
отклоняет (403), поэтому защиту не обходили: доступность и даты проверены обычным открытием страницы в браузере, а сами
файлы лежат на открытых адресах `quote-saver.bycsi.com` и `public.bybit.com` (как в Stage 5) и скачиваются напрямую,
с маркером `.missing.json` на 404.

**Решение: используется архив, живая запись `record-bybit` не нужна** (команда оставлена заглушкой с объяснением).
- 14 последних доступных дней: 2026-10-13 … 2026-10-26;
- для лесенки ёмкости — первая пятница каждого месяца с начала покрытия: 2026-03-13, 04-03, 05-01, 06-05, 07-03, 08-07, 09-04, 10-02;
- итого 22 дня × 2 монеты ≈ 70 ГБ ZIP; распакованный текст не хранится (потоковое чтение).

Плюс архива против живой записи: он уже есть (не нужно ждать 14 дней), покрывает и сделки Bybit (сравнение IV с Deribit по
настоящим сделкам), и дельты из марк-свечей. Минус: только с 2026-03-10, то есть спреды Bybit измеряются на
резерве/живом периоде, а не на контроле. Это измерение издержки, а не подбор параметра.
