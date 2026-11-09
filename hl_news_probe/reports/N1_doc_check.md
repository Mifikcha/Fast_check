# N1 — проверка документации: комиссии, growth mode, discovery bounds, доступ

Снимки на 2026-11-09. Таблица по каждому рынку — `data/ref/market_params.csv` (спецификация trade.xyz + мета API).

## Комиссии
| что | значение | источник |
|---|---|---|
| базовая ставка перпов Hyperliquid (tier 0) | taker 0,045%, maker 0,015% | [HL Fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees) |
| HIP-3, стандартный режим | 2 × базовой: taker 0,090%, maker 0,030%; 50% — Hyperliquid, 50% — trade.xyz | [trade.xyz Fees](https://docs.trade.xyz/perpetuals/mechanics/fees) |
| HIP-3, growth mode | комиссии ниже на ≥ 90%: taker 0,0090%, maker 0,0030% (tier 0) | там же; [HL Fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees): «reduced by 90%» |
| deployerFeeScale | 1,0 у всех рынков выборки | API `metaAndAssetCtxs`, dex = xyz |
| growth mode по рынкам | `enabled` у 62 из 68 акций выборки; выключен у MSTR, PURRDAT, BMNR (крипто-обёртки, по правилам не допускаются) и у делистингованных MELI, STX, PANW | API, поле `growthMode` |
| **с какой даты growth mode** | **не подтверждено.** API отдаёт только `lastFeeScaleChangeTime` — время последнего изменения. У первой волны (TSLA, NVDA, AAPL, …, XYZ100) это 2025-11-23 17:37 UTC. У делистингованных — дата делистинга (ACN, SNAP: 2026-10-28), так что это не обязательно момент включения | API |

**Правило для расчёта (в конфиг):** рынок считается в growth mode с даты `lastFeeScaleChangeTime`, если эта дата раньше
события. Иначе, а также для всех событий до 2025-11-23, — стандартный режим. Это консервативно: при неясности берётся
более дорогая ставка. Уровень комиссий частного трейдера — tier 0, без стейкинга и рефералов.

## Discovery bounds
| что | значение | источник |
|---|---|---|
| ширина | ±1/(макс. плечо): ±5% у рынков 20×, ±10% у 10× | [Discovery Bounds](https://docs.trade.xyz/perpetuals/mechanics/discovery-bounds), Specification Index |
| порог переякоривания | пример: 90% (WTIOIL); для акций отдельно не указан — **не подтверждено**, в конфиге 90% | там же |
| число сбросов | 1–2 у акций (сейчас), SPCX — 5; по рынкам — `market_params.csv` | Specification Index |
| v1 → v2 | v2 (со сбросами) с 13.03.2026, «starting with CL»; дата перехода акций — **не подтверждено** | [Changelog: Discovery Bounds v2](https://docs.trade.xyz/perpetuals/changelog) |
| история параметров по рынкам | в документации только текущие значения и записи «Market Parameters» 6/12, 6/24, 10/25 | Changelog |
| ограничение шага релеера | ±50 б.п. на обновление (оракул и марк) | [Mark Price](https://docs.trade.xyz/perpetuals/mechanics/mark-price) |

## Фандинг
* С 19.12.2025 ставка xyz = 0,5 × формула Hyperliquid: `F = 0,5·[P + clamp(r − P, −0,0005, 0,0005)]`, базово ~5,5% годовых.
  [Changelog: Funding Rate Formula Updates](https://docs.trade.xyz/perpetuals/changelog). В расчёте используется
  фактический почасовой фандинг из `fundingHistory`, формула нужна только для объяснения.

## Доступ: ограниченные юрисдикции (только факты, без вывода)
* **trade.xyz, Terms of Use, п. 2.2 «Restricted Persons»** ([trade.xyz/terms](https://trade.xyz/terms), снимок 2026-11-09):
  к ограниченным лицам отнесены (a) резиденты или лица, подпадающие под законы **США, Канады, Великобритании** и других
  юрисдикций, которые trade.xyz может назначить; (b) лица из **Restricted Territories**: страны и регионы под санкциями
  или экспортным контролем, «including the Crimea region, Cuba, Iran, North Korea, Syria, Myanmar (Burma), Donetsk,
  Luhansk, or any other country to which the United States, the United Kingdom, the European Union, U.N., or any similar
  authority embargoes goods or imposes similar sanctions»; (c) граждане Restricted Territories независимо от места нахождения;
  (d) лица под экономическими или торговыми санкциями; (e) лица из юрисдикций, где использование незаконно или требует
  лицензии. Отдельные продукты могут иметь свои ограничения. П. 2.3 запрещает обход ограничений через VPN.
  Россия в этом перечне по названию не указана.
* **Docs trade.xyz, General Disclaimer:** «Access is prohibited where restricted by the Terms of Use, including to United
  States persons, in the United States, or in other restricted jurisdictions.»
* **Hyperliquid, Terms of Use:** официальный текст скачать не удалось. Страница `app.hyperliquid.xyz/terms` собирается
  скриптом, а `hyperliquid.xyz/terms` отдаёт HTTP 403. Вторичные источники
  ([datawallet](https://www.datawallet.com/crypto/hyperliquid-supported-and-restricted-countries),
  [coinperps](https://www.coinperps.com/learn/hyperliquid-restricted-countries)) пишут об ограничении для **США, Онтарио**
  и юрисдикций под санкциями США (разделы 1.5 и 3.1.5 версии от 26.01.2025). **Не подтверждено первоисточником.**
