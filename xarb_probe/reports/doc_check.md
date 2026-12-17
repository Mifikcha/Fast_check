# Сверка с документацией (Stage X1, шаг 0)

Дата: 2026-11-02. Базовый уровень (без VIP, без скидок за токен биржи). «Офиц.» — подтверждено страницей биржи;
«вторичн.» — только сторонние обзоры или зеркала, **не подтверждено**; расхождения — в последней колонке.
В расчётах используется **taker** (обе ноги); при расхождении источников берётся **большая** комиссия (консервативно).

## Комиссии за сделку, % от объёма

| площадка | спот maker / taker | перп maker / taker | статус | расхождения |
|---|---|---|---|---|
| Bybit | 0,10 / 0,10 | 0,020 / 0,055 | перп — подтверждено автором; спот — не подтверждено (как в F1) | — |
| Binance | 0,10 / 0,10 | 0,020 / 0,050 | спот вторичн.; перп — офиц. пример Binance (FAQ), см. F2 `F2_doc_check.md` | скидка BNB не учитывается |
| OKX | 0,08 / 0,10 | 0,020 / 0,050 | вторичн. (зеркала справки OKX) | уровни Regular зависят от OKB |
| Bitget | 0,10 / 0,10 | 0,020 / 0,060 | офиц. (support article Bitget) | одна страница даёт 0,01% спот — считаем ошибкой |
| Gate | 0,10 / 0,10 | 0,020 / 0,050 | офиц. гайд Gate (после обновления 09.04.2026) | часть обзоров даёт спот 0,20% → в расчёте **0,20** |
| KuCoin | 0,10 / 0,10 | 0,020 / 0,060 | спот — офиц. (KuCoin EU), перп — офиц. страница кампании | глобальная версия может отличаться |
| MEXC | 0 / 0,05 | 0 / 0,02 | вторичн. + гайды на mexc.com | ставки перпа зависят от пары (0–0,10% taker); 0% maker может быть акцией → в расчёте перп taker **0,10** для T3, 0,02 для BTC/ETH |
| HTX | 0,20 / 0,20 | 0,020 / 0,060 | перп — офиц. support HTX (Prime 0) | обзоры 2026 дают 0,05% taker → берём 0,06 |
| Coinbase (Advanced) | 0,40 / 0,60 | — | вторичн. | после 09.2026 для США 0,50 / 0,90 (один источник) → в расчёте **0,90** |
| Kraken (Pro) | 0,40 / 0,80 | — | офиц. страница kraken.com/pro/fees (Tier 1) | старые обзоры 0,16/0,26 и 0,25/0,40 — устарели |
| Bitfinex | 0,10 / 0,20 | — | **не подтверждено** (по памяти) | — |
| Bitstamp | 0,30 / 0,40 | — | вторичн. (обзоры 2026) | старые страницы 0,50/0,50 |
| Crypto.com Exchange | 0,25 / 0,50 | — | вторичн. (два обзора 2026) | другие источники 0,075 и 0,40 → берём 0,50 |
| Upbit (KRW) | 0,05 / 0,05 | — | вторичн. | одна страница: taker 0,139% → справочно, торговой модели нет |
| Hyperliquid | 0,040 / 0,070 | 0,015 / 0,045 | офиц. docs Hyperliquid (fees, tier 0) | — |
| dYdX v4 | — | 0,010 / 0,050 | офиц. docs dYdX (Tier 1) | часть обзоров: maker 0,02% |
| Lighter (standard) | 0 / 0 | 0 / 0 | офиц. docs Lighter; задержка taker 300 мс | premium: 0,004 / 0,028 |

BingX — нет в Tardis и нет бесплатного архива котировок → отпадает (записано в `data_quality.md`).

## Вывод средств (для перебалансировки запасов)

Публичных (без ключа) таблиц комиссий вывода у большинства бирж нет: Binance, Bybit, OKX, MEXC, Gate отдают их только
через приватные эндпоинты. Принято (не подтверждено, консервативно):
- USDT: 1 USDT за вывод (TRC20), время перевода 5 минут; BEP20 дешевле (≈0,01–0,8), но доступен не везде.
- Монеты: стоимость вывода = 0,02% номинала, не меньше 1 USD; время — 30 минут (BTC — 60 минут).
- KuCoin отдаёт комиссии вывода публично (`/api/v3/currencies/{coin}`) — будут взяты для сверки порядка величин.

## Статус ввода/вывода
Истории открытия и закрытия ввода/вывода по биржам в открытом доступе почти нет (только анонсы). Эпизоды, где разрыв
держится дольше 30 минут подряд, будут помечены как «вероятно закрыт ввод/вывод» и считаться отдельно (консервативное
правило вместо данных). Это ограничение — в отчёте.

## Источники данных (проверено запросами 2026-11-02)
- **Tardis.dev:** первый день месяца бесплатно без ключа — `binance/quotes/2025/06/01/BTCUSDT` → 200 (9,3 МБ),
  `.../2025/06/02/...` → 401. В заголовках ответа размер (`x-dataset-size`) и MD5 (`x-md5`). Список бирж и символов —
  `api.tardis.dev/v1/exchanges/<id>` (70 бирж, ответы сохранены в `data/raw/tardis_meta/`).
- Начало истории в Tardis (поле `availableSince`): Binance, OKX, Coinbase, Bitstamp — 2019; Bybit-спот — 12.2021;
  KuCoin — 08.2022; Bitget — 11.2024; MEXC — 06.2026; Hyperliquid — 10.2024; Lighter — 04.2026; dYdX v4 — 08.2024.

## Ссылки
- [Tardis.dev datasets](https://docs.tardis.dev/downloadable-csv-files)
- [Kraken Pro fees](https://www.kraken.com/pro/fees)
- [Bitget fee article](https://www.bitget.com/support/articles/12560603817155)
- [Gate fees guide](https://www.gate.com/learn/articles/gatecom-fees-explained)
- [KuCoin futures fees](https://www.kucoin.com/announcement/futures-fee), [KuCoin spot](https://www.kucoin.com/en-eu/support/360015207133)
- [HTX USDT-margined fees](https://www.htx.com/support/900000089923)
- [Hyperliquid fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees)
- [dYdX trading fees](https://docs.dydx.exchange/introduction-trading_fees)
- [MEXC fees guide](https://www.mexc.com/crypto-pulse/article/mexc-trading-fees-complete-guide-39643)
- [Coinbase Advanced (Altrady guide)](https://www.altrady.com/blog/crypto-trading-platforms/coinbase-advanced-trade)
- [OKX fee details (mirror)](https://okx-api.aperture.finance/help/fee-details)
- [Upbit fees (CoinGecko)](https://www.coingecko.com/en/exchanges/upbit)
