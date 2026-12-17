"""Render owner-facing Markdown from saved, verified numeric artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import research as r

NOTES=r.VAULT/'Исследования'
PREFIX='2026-11-19 Noise band '
s=pd.read_csv(r.HERE/'all_results.csv')
a=pd.read_csv(r.HERE/'primary_conditional_tests.csv')
c=pd.read_csv(r.HERE/'cross_market_diagnostics_v2.csv')
dec=json.loads((r.HERE/'candidate_decisions.json').read_text(encoding='utf-8'))


def table(df,cols,labels=None):
    df=df[cols]
    head=labels or cols
    rows=['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(cols))+'|']
    for row in df.itertuples(index=False,name=None):
        out=[]
        for v in row:
            if isinstance(v,(float,np.floating)):out.append('—' if not np.isfinite(v) else f'{v:.3f}')
            else:out.append(str(v))
        rows.append('| '+' | '.join(out)+' |')
    return '\n'.join(rows)


def figure():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    v=pd.read_csv(r.HERE/'us_variance_share_by_year.csv')
    for symbol,color in [('BTCUSDT','#2463a0'),('ETHUSDT','#bc5a28')]:
        z=v[(v.venue=='binance')&(v.symbol==symbol)&v.year.ge(2020)]
        ax[0,0].plot(z.year,z.us_variance_share*100,marker='o',label=symbol[:3],color=color)
    ax[0,0].plot(z.year,z.us_time_share*100,'--',color='gray',label='Доля времени')
    ax[0,0].set(title='Доля дисперсии в официальные часы NYSE',ylabel='%',xlabel='Год; 2026 — январь–сентябрь')
    ax[0,0].legend(frameon=False)
    z=a[(a.h==30)].copy();z['label']=z.symbol.str[:3]+' '+z.session
    for i,row in enumerate(z.itertuples()):
        ax[0,1].errorbar(row.mean,i,xerr=[[row.mean-row.lo],[row.hi-row.mean]],fmt='o',color='#2463a0' if row.go_a else '#888888',capsize=3)
    ax[0,1].set_yticks(range(len(z)),z.label)
    ax[0,1].axvline(0,color='black',lw=.7)
    ax[0,1].set(title='Продолжение пробоя за 30 минут, 2022–2024',xlabel='б.п.; 95% block CI; синим прошедшие Holm')
    z=s[(s.venue=='bybit')&(s.session=='US')&(s.variant=='base')&(s.latency==1)&(s.period=='all')&s.cost.isin(['all_cost','zero_fee'])].copy()
    z['label']=z.symbol.str[:3]+' '+z.cost.map({'all_cost':'VIP0','zero_fee':'без комиссии'})
    for i,row in enumerate(z.itertuples()):
        ax[1,0].errorbar(row.mean_daily_bp,i,xerr=[[row.mean_daily_bp-row.ci_lo],[row.ci_hi-row.mean_daily_bp]],fmt='o',capsize=4,color='#bc5a28' if row.cost=='all_cost' else '#2463a0')
    ax[1,0].set_yticks(range(len(z)),z.label)
    ax[1,0].axvline(0,color='black',lw=.7)
    ax[1,0].set(title='Bybit, US base: неопределённость net результата',xlabel='б.п. на календарный день; 95% block CI')
    d=pd.read_csv(r.HERE/'v2_binance_BTCUSDT_US_voltarget_L1_daily.csv')
    d=d[d.date.ge('2022')].copy();d['pnl']=(d.gross_bp+d.funding_bp-1.5*d.turnover)/1e4
    ax[1,1].plot(pd.to_datetime(d.date),np.cumprod(1+d.pnl),color='#2463a0')
    ax[1,1].axvline(pd.Timestamp('2025-01-01'),color='#bc5a28',ls='--',label='Ранее просмотренный confirmation')
    ax[1,1].set(title='BTC US voltarget без комиссии: выбранный вариант',ylabel='Капитал, начало 2022 = 1')
    ax[1,1].legend(frameon=False,fontsize=8)
    fig.suptitle('Noise band: сезонность волатильности ≠ устойчивый net GO',fontsize=16)
    path=NOTES/(PREFIX+'результаты.png')
    fig.savefig(path,dpi=170)
    plt.close(fig)
    return path


def write():
    image=figure()
    base=s[(s.venue=='bybit')&(s.variant=='base')&(s.latency==1)&(s.period=='all')]
    display=base[base.cost.isin(['all_cost','zero_fee'])]
    long=s[(s.venue=='binance')&(s.period=='all')&(s.latency==1)&s.variant.isin(['base','gap','q80','rvol'])&s.cost.isin(['all_cost','zero_fee'])]
    annual=s[(s.venue=='bybit')&(s.session=='US')&(s.variant=='base')&(s.latency==1)&s.period.isin(['2025','2026'])&s.cost.isin(['gross','all_cost','zero_fee'])]
    costs=base[base.cost=='all_cost'].copy()
    for col in ['gross_bp','funding_bp','fee_bp']:costs[col]=costs[col]/costs.trades
    costs['spread_bp']=.5*costs.turnover/costs.trades;costs['slippage_bp']=costs.turnover/costs.trades
    marks=pd.read_csv(r.HERE/'bybit_mark_funding_reconciliation.csv')
    controls=pd.read_csv(r.HERE/'conditional_controls.csv')
    controls=controls[(controls.venue=='binance')&(controls.period=='validation')&(controls.h==60)]
    stress=s[(s.venue=='bybit')&(s.session=='US')&(s.variant=='base')&(s.period=='all')&s.cost.isin(['zero_fee','zero_fee_stress'])]
    hist=s[(s.venue=='binance')&(s.symbol=='BTCUSDT')&(s.session=='US')&(s.variant=='voltarget')&(s.latency==1)&s.period.isin(['validation','seen_confirmation'])&(s.cost=='zero_fee')]
    fund_max=float(marks.difference_mean_bp.abs().max())
    out=f'''# Noise band — FINAL_REPORT

## Вывод для владельца

**Устойчивую экономически пригодную адаптацию подтвердить не удалось. Итог — NO-GO для запуска проверенного класса моделей на Bybit VIP0. Это не доказательство невозможности любой внутридневной стратегии.**

Без комиссии вывод тоньше: ETH в американскую сессию на Bybit дал **+42,31% за доступный тестовый период**, модельный CAGR **26,40%**, max drawdown **18,61%**, Sharpe **1,09**. Но это ранее просмотренная история, положительный эффект ETH не прошёл первоначальный validation, а доверительный интервал среднего net-дня включает ноль. Поэтому это исследовательское наблюдение, **не подтверждённая стратегия для Lighter**. На том же отрезке и правилах с Bybit VIP0 ETH дал **−12,57%**, BTC **−48,50%**. Без комиссии BTC остался отрицательным: **−12,55%**.

Единственный вариант, прошедший формальный выбор на 2022–2024 при нулевой комиссии, — BTC US с volatility sizing cap2 — затем потерял **6,30%** на Binance в 2025–сентябре 2026 и **11,58%** на доступной панели Bybit. По ТЗ после провала не выбиралась новая модель по увиденным ошибкам. Новый независимый контроль не открывался: кандидата, заслуживающего GO-C, не осталось.

![Результаты]({image.as_posix()})

## 1. Цель и гипотезы

Проверялись перенос средней абсолютной внутридневной амплитуды Noise Area на BTC/ETH, экономический смысл US/азиатского якоря, раздельная роль previous-close correction, VWAP, объёма, квантильной полосы и плеча. Приоритет — чистая торговая доходность, а не положительная корреляция. Исследование выполнялось без реальных ордеров, приватных ключей, оплаты данных и изменений старых проектов.

Главное различие: концентрация дисперсии в конкретные часы означает, что цена сильнее движется, но не гарантирует, что после выбранного пробоя она продолжит движение в нужную сторону и покроет расходы.

## 2. Исходные данные и их качество

- Binance USD-M BTCUSDT/ETHUSDT: 81 месячный архив на актив, **3 549 600 минут на актив**, 2020-01-01—2026-09-30, без временных разрывов и дублей; 7395 funding events на актив. Нулевой объём и остальные проверки записаны в quality JSON. Реальный volume, HLC3 VWAP.
- Bybit BTC/ETH: **822 240 минут на актив**, 2025-04-01—2026-10-23, без временных разрывов. Очищенный источник содержит turnover, но не volume: volume восстановлен через turnover/HLC3; это ограничение VWAP и rvol. Доступны отдельные mark OHLC и funding.
- Тест начинается после 14 сессий прогрева. Для US Bybit — 380 сессий, период теста из daily CSV. UTC/TOKYO заканчиваются раньше последнего исходного дня, если отсутствует бар endpoint. Разные warm-up/calendar bounds не скрываются.
- Все эти криптопериоды уже изучались в прежних проектах. 2025–2026 нельзя называть нетронутым holdout. Потенциально свежий ноябрь не загружался и не раскрывался после провала отбора.
- SPY — бесплатный минутный HistoricalData 2022H2; Nasdaq/S&P500 — Dukascopy CFD M5 2020–2025. CFD не выдаются за биржевые NQ futures, а проблемные WRDS OHLC не используются как доказательство точной исполнимой доходности.

Файлы, SHA256, форматы и ограничения: [[2026-11-19 Noise band AUDIT]], `*_manifest.json`, `*_quality.json`, `calendar_sources.md` в модуле.

## 3. Воспроизведение исходной модели

Прежний SPY-контроль запущен заново read-only: **104 сделки**, **+1033,504 б.п. gross**, **+1008,544 б.п. после прежних модельных расходов**; сделки точно совпали с сохранённым CSV. Дневное реинвестирование в старой модели даёт +10,443%. Это воспроизведение локального короткого контроля, а не всей статьи за 2007–2024.

Утверждение исходного ТЗ о полной репликации SPY/Nasdaq не подтверждено доступными материалами. IQFeed полного авторского периода отсутствует; Nasdaq включает CFD и WRDS с почти повсеместным open=close. PDF и публичный Python отличаются sizing, лагами, округлением и расходами. Эти расхождения объяснены, а не скрыты переписыванием исходной модели.

Полная математическая спецификация: [[2026-11-19 Noise band MODEL_SPECIFICATION]]. Литература и точные страницы: [[2026-11-19 Noise band LITERATURE_REVIEW]].

## 4. Причины отрицательного результата на крипте

Старый криптотест уже использовал американские часы, поэтому «перенести начало с UTC на US» само по себе не было бы новым исправлением. В новом тесте уточнены NYSE holidays/early closes, фаза полчасового решения и задержка исполнения, а gap-anchor проверен отдельно.

Разложение основной модели Bybit, б.п. на сделку; gross и funding имеют знак, остальные столбцы — списания. Спред/проскальзывание здесь модельные, не исторически измеренные:

{table(costs,['symbol','session','trades','gross_bp','funding_bp','fee_bp','spread_bp','slippage_bp','mean_trade_bp'],['Актив','Сессия','Сделок','Gross','Funding','Комиссия','Half-spread','Slippage','Net'])}

На BTC US raw price edge около +0,65 б.п./сделку: оно мало даже для нулевой комиссии с сохранением некомиссионных затрат. ETH US gross около +11,99 б.п.: достаточно для условно бесплатного исполнения с 3 б.п./круг, недостаточно для VIP0 с около 14 б.п./круг. UTC порождает больше оборота, а понедельник не стабилен в новом режиме. Поэтому объяснение состоит из двух частей: слабая/неустойчивая предсказательная структура и торговые расходы. Funding в этих вариантах не является основной причиной.

## 5. Сессионная адаптация: результат Bybit

Номинал 100% капитала начала дня, дневное реинвестирование, без плеча в base. `all_cost` — VIP0 + half-spread + slippage + funding; `zero_fee` — комиссия 0, остальные расходы сохраняются. Для US точный тестовый период **2025-04-22—2026-10-23**, 550 календарных дней / 380 сессий. Доходность относится ко всему доступному тестовому периоду после прогрева, CAGR — историческая годовая нормализация, не прогноз.

{table(display,['symbol','session','cost','trades','total_pct','cagr_pct','sharpe','maxdd_pct','mean_trade_bp'],['Актив','Сессия','Расходы','Сделок','Итого %','CAGR %','Sharpe','MaxDD %','б.п./сделку'])}

Годовая устойчивость US base; 2025 начинается после апрельского прогрева, 2026 заканчивается 23 октября — это неполные годы:

{table(annual,['symbol','period','cost','total_pct','mean_trade_bp'],['Актив','Год','Сценарий','Итого %','б.п./сделку'])}

## 6. Математические модификации и длинная история

Всего 38 комбинаций «актив × сессия × вариант × latency» на Binance, затем те же 38 на Bybit. Шесть вариантов: base, gap, no_vwap, voltarget, q80, rvol; последние два допущены только для BTC US/TOKYO_MON. 1/5 минут проверены для base/q80/rvol. Тарифные сценарии не являются новыми сигналами, но учтены при статистической интерпретации.

Ниже полная длинная историческая доходность выбранных простых изменений. Эти результаты уже включают годы development; **по этой таблице кандидат не выбирался**. Invalid/NaN ETH UTC означает нарушение консервативной маржинальной границы, а не нулевую доходность.

{table(long,['symbol','session','variant','cost','total_pct','mean_trade_bp','valid'],['Актив','Сессия','Вариант','Расходы','Итого %','б.п./сделку','Допустим'])}

Gap уменьшает количество сделок и иногда улучшает результат; поэтому автоматически удалять предыдущий close на круглосуточном рынке нельзя. BTC Monday rvol красиво выглядит за всю историю, но статистический отбор на validation с коррекцией множества тестов не проходит. Квантиль не создаёт устойчивой новой альфы. Voltarget изменяет распределение риска: улучшение Sharpe не интерпретируется как доказательство более точного направления.

## 7. Прогнозная сила и контроли

Первичные 30-минутные conditional tests на validation 2022–2024. Единицы — б.п. направленной log-доходности; доверительные интервалы сохраняют зависимость перекрывающихся сигналов. Holm исправляет 18 тестов (2 актива × 3 сессии × 3 горизонта):

{table(a[a.h==30],['symbol','session','breakouts','mean','lo','hi','p_holm','go_a'],['Актив','Сессия','Сигналов','Среднее','CI low','CI high','Holm p','GO-A'])}

BTC US и TOKYO_MON показывают первичный условный моментум на 30 минутах. На 60 минутах BTC US среднее +5,012 б.п., CI [0,882; 9,168], но Holm p≈0,120. На 120 минутах +8,294 б.п., CI [1,177;15,500], Holm p≈0,189. Это слабее утверждения «эффект надёжно сохраняется на всех горизонтах».

Разница breakout vs направление движения **без** пробоя за 60 минут (разные условные множества, совместное ресэмплирование дней):

{table(controls,['symbol','session','breakout_minus_nonbreak_bp','lo','hi'],['Актив','Сессия','Разница б.п.','CI low','CI high'])}

Random control переставляет знаки между датами внутри того же session slot; наблюдения без позиции не размывают знаменатель. Противоположное направление даёт отрицание исходного среднего по определению. Распределения q05/median/q95, executable return и все горизонты сохранены в diagnostics CSV и event parquet. Временные разрезы — `signal_time_groups.csv`; RV/relative volume/последний известный funding — `descriptive_regimes.csv`. Эти описательные разрезы не превращены задним числом в новые правила.

## 8. Экономика исполнения, нулевая комиссия и задержка

Исполнение через 1 минуту после появления сигнала; stress через 5 минут. Лимитные заявки не считаются исполненными от касания. Комиссия proportional actual turnover, funding по времени удержания. Исторического стакана нет: 0,5 б.п. half-spread и 1 б.п. slippage за сторону — предположения. При stress они удваиваются.

Чувствительность бесплатного исполнения на Bybit US base:

{table(stress,['symbol','latency','cost','total_pct','maxdd_pct','ci_lo','ci_hi'],['Актив','Задержка мин','Сценарий','Итого %','MaxDD %','CI net-дня low б.п.','CI net-дня high б.п.'])}

Нулевая комиссия не означает нулевую стоимость торговли. ETH остаётся исторически положительным при этих грубых задержках, но его interval всё ещё пересекает ноль. Минутные свечи не разрешают оценить 140/300 мс, очередь, другую ликвидность и funding Lighter. Официальные страницы Lighter не удалось прочитать через web tool; точный текущий тариф/latency не заявляется как проверенный. Проверен абстрактный fee=0 сценарий по просьбе владельца.

Сверка с локальными mark candles Bybit: максимальная абсолютная разница **среднего** funding на сделку между trade-proxy и mark-proxy по всем прогонам {fund_max:.9f} б.п.; одиночных breach по mark-envelope не выявлено. Это снимает существенность конкретного funding proxy в этой выборке, но не заменяет биржевую risk tier/ликвидационную модель.

## 9. Статистическая устойчивость и процедура выбора

Пререгистрация сохранена до нового бэктеста. Параметры не перебирались тысячами комбинаций. Причинный rolling N14 и ежегодные 2022/2023/2024 проверки составляют walk-forward фиксированной политики; модель не переобучалась под каждый год.

GO-A: положительный conditional эффект с Holm. GO-B: gross+funding на единицу turnover >1,25 all-in side cost. Далее — положительный net block CI, Holm p<0,05 по 38 стратегиям внутри cost environment и минимум два положительных validation года. Более строгая общая семья 76 cost/signal tests также сохранена; она снимает даже единственное первичное прохождение zero-fee кандидата.

Для платного исполнения кандидатов нет. Для zero_fee внутри своей семьи выбран BTC US voltarget; его validation и следующий ранее просмотренный отрезок:

{table(hist,['period','trades','total_pct','cagr_pct','sharpe','maxdd_pct','mean_daily_bp','ci_lo','ci_hi','p'],['Период','Сделок','Итого %','CAGR %','Sharpe','MaxDD %','б.п./день','CI low','CI high','p'])}

Confirmation провален; повторного отбора после этого не было. Bootstrap 7/14/28 дней не меняет вывод: validation положителен, последующий net mean отрицателен и interval пересекает ноль. Исключение пяти лучших дней ухудшает confirmation ещё сильнее. Точные значения — `robustness_blocks_and_tail.csv`.

Важная честная граница: весь 2020–2026 архив уже исследовался раньше. Кроме того, новый движок вычислил historical summaries до записи формального candidate file; отбор был детерминирован заранее, но это не запертый blind holdout. GO-C на независимом контроле **не доказан и не заявляется**. Открывать короткий ноябрь ради спасения провалившегося кандидата не стали. Отрицательный результат предыдущей ступени достаточен для отказа от GO-D/paper deployment сейчас.

## 10. Сопоставление SPY/Nasdaq и крипты

На одинаковом SPY 2022H2 отрезке и одинаковой минутной сетке видны различия до комиссий. Таблица — continuation за 60 минут; false breakout означает signed return≤0 на этом горизонте, не срабатывание стопа. Для SPY gap учтены ex-dividend. CFD показаны отдельным длинным описательным контролем и не смешиваются с одинаковым минутным отрезком:

{table(c[(c.h==60)&(c.anchor=='gap')],['symbol','bar_minutes','breakout_rate','false_breakout_share','mean','lo','hi'],['Рынок','Бар мин','Доля пробоев','Ложные пробои','Среднее б.п.','CI low','CI high'])}

Таким образом, различаются не только комиссии: у SPY на доступном фрагменте ниже частота ложных направленных пробоев и более определённое продолжение; BTC/ETH дают гораздо более широкие интервалы. NQ CFD поддерживает наличие эффекта на индексном прокси, но не доказывает экономику биржевого NQ. Сравнение одного полугодия не устанавливает универсальную причинную структуру рынков.

Собственная проверка Binance показывает: доля minute realized variance BTC в официальные часы NYSE выросла с **20,26% в 2020** до **36,57% в 2025** и **37,23% в неполном 2026**, при доле времени около 18,5%. У ETH 19,41%→29,82%→34,17%. Это согласуется с направлением гипотезы Aldhahi, но окна и рынок отличаются: у неё Kraken hourly и основное 9-часовое UTC окно. Наш расчёт не воспроизводит её causal design и не доказывает причину роста.

## 11. Научная интерпретация

Результат разделяет три утверждения: (1) активность концентрируется вокруг US cash hours; (2) у BTC в некоторых сессиях есть историческое условное продолжение пробоя; (3) прибыльная после издержек устойчивая стратегия. Первые два частично поддержаны, третье не подтверждено.

Возможные механизмы — институциональные потоки, различие открывающих/закрывающих аукционов, overnight inventory, funding и распределения участника — остаются гипотезами. Корреляция с календарём и различие средних не устанавливают причинность этих механизмов. Gap-anchor на крипте действует как фильтр большей амплитуды/оборота; его преимущество нельзя автоматически приписать тому же overnight механизму, что у SPY.

Научная статья возможна как воспроизводимый отрицательный/условный результат: «сессионная концентрация дисперсии не гарантирует перенос экономического intraday momentum». Новизну относительно всей литературы и пригодность для кандидатской диссертации этим исследованием нельзя сертифицировать; нужны согласование исследовательского вопроса, дополнительные независимые рынки/периоды и более качественное исполнение. Торговая применимость сейчас не подтверждена.

## 12. Вердикты GO/NO-GO

| Ступень | Вердикт |
|---|---|
| GO-A | Частично: BTC US/Monday на 30m validation; ETH и UTC не прошли первичную коррекцию |
| GO-B / net validation с CEX fee | Нет кандидата, удовлетворяющего всем фиксированным условиям |
| Zero-fee research candidate | BTC US voltarget проходит только внутри cost-family, затем проваливает следующий период; строгая семья76 уже не проходит |
| GO-C независимый контроль | Не достигнут; свежий контроль не открывался после отказа предыдущей ступени |
| GO-D / paper deployment | NO-GO для текущей выбранной политики |

**Работает ли?** Надёжная прибыльная адаптация в заданных условиях не найдена. **Сколько приносит?** Основные Bybit VIP0 варианты убыточны; бесплатный ETH US +42,31% исторически, но без достаточной статистической/независимой верификации. **Стоит ли продолжать?** Как научное исследование условного момента и исполнения — да; как готовую стратегию запускать — нет. Следующий эксперимент должен иметь новый заранее закрытый период и собственные котировки/исполнение выбранной zero-fee площадки, а не оптимизацию по нынешним провалам.

## 13. Воспроизводимость, ошибки и ограничения

- Код и машинные артефакты: `E:/All/Acheba/Hope_2/Fast_test/noise_band_research`. Документы — только vault. Ветка `stageN1-hl-news`, исходный HEAD `42dbb79d4445640c82af520ccec3e9a519948810`; новые файлы не закоммичены.
- v1 сохранился, но исключён из вывода: pandas index alignment давал NaN в conditional bootstrap, fractional settlement использовал незавершённую свечу, random-control denominator был неверен. v2 исправляет технические ошибки без изменения гипотез. Все 6 независимых synthetic checks проходят.
- 1x/cap2 risk proxy не заменяет точный маржинальный симулятор; invalid full-history ETH UTC не выдаётся за исполнимый результат. Historical fee schedule заменён текущим стандартным тарифным сценарием для доступного исполнения; скидки/VIP не предполагаются.
- Часть наблюдений исключена по полноте сессии; endpoint/early-close policy влияет на набор торговых решений. Результат не переносится автоматически на другую частоту/семантику timestamps.
- Funding, spread и slippage различаются по площадке; чужая история не подтверждает Lighter. OI и надёжный historical order book отсутствуют. Стакан/очередь не синтезировались.
- Полная репликация авторского IQFeed 2007–2024 отсутствует; это ограничение источника, а не замена заявленного результата совпадением короткого знака.

Артефакты и точные команды: [[2026-11-19 Noise band EXPERIMENTS]]. Продолжение без повторного использования контроля: [[2026-11-19 Noise band NEXT_STEPS]].

## Источники

- [[2026-11-19 Noise band LITERATURE_REVIEW]] — обе приложенные статьи и дополнительные первичные источники.
- [[2026-11-19 Noise band AUDIT]] — реестр прежних материалов.
- [Публичный код Concretum](https://concretumgroup.com/python-backtesting-beat-the-market-an-effective-intraday-momentum-strategy-for-the-sp500-etf-spy/)
- [Bybit fees](https://www.bybit.com/en/help-center/article/Bybit-Fees-You-Need-to-Know)
- [Binance fees](https://www.binance.com/en/support/faq/detail/360033544231)
- [Binance data format](https://github.com/binance/binance-public-data)
- [NYSE calendar](https://www.nyse.com/trade/hours-calendars)
'''
    with (NOTES/(PREFIX+'FINAL_REPORT.md')).open('x',encoding='utf-8') as f:f.write(out)
    nextsteps='''# Noise band — NEXT_STEPS

## Решение

Текущий класс проверенных правил не допускается к paper deployment по зафиксированным GO-критериям. Реальные ордера не размещались. Полный ответ: [[2026-11-19 Noise band FINAL_REPORT]].

## Какие гипотезы не прошли

1. Ежедневный UTC anchor с исходной средней абсолютной полосой обеспечивает достаточный устойчивый net edge BTC/ETH: не подтверждено, оборот велик, современный BTC не покрывает даже некомиссионные издержки.
2. Официальные часы NYSE автоматически превращают перенос SPY в прибыльную CEX-стратегию: не подтверждено. BTC conditional momentum есть в validation, но это не net GO; ETH с VIP0 отрицателен на Bybit.
3. Monday Asia Open даёт устойчивый послеиздержечный результат: красивые полные исторические суммы не переживают современный период/множественные проверки.
4. Отдельные q80, rvol или volatility sizing исправляют перенос: нет прошедшего весь фиксированный маршрут кандидата. Это вывод о проверенных порогах/правилах, а не обо всех возможных квантилях, объёмных моделях или momentums.
5. Нулевая комиссия достаточна для верифицированного GO: не подтверждено. ETH US остаётся положительным описательным кандидатом, но не прошёл ранний подтверждающий этап и не имеет независимого контроля. BTC US voltarget провалил следующий период.

## Что остаётся открытым

- ETH US на площадке с реально бесплатным retail исполнением может иметь экономический смысл. Нынешний +42,31% Bybit fee=0 — основание для новой строго пререгистрированной проверки, не для утверждения о Lighter.
- Миллисекундное исполнение, spread/adverse selection, basis и funding другой площадки по минутным чужим данным не определяются.
- Полный авторский SPY/Nasdaq replication требует надёжной длинной licensed или доступной открытой истории. Покупка данных не авторизована и не выполнялась.
- Условные OI/regime модели не исследованы из-за отсутствия пригодной непрерывной истории. Их нельзя добавлять по известным провалам без учёта новых тестов.

## Если исследование будет продолжено

1. Новый контракт фиксирует **один** кандидат/рынок/порог до будущего периода; текущий confirmation не используется для отбора. Ноябрьский короткий архив не объявляется чистым без аудита других проектов.
2. Для zero-fee venue сначала read-only сбор собственных bid/ask, trade/mark, funding, правил account type и исполнения. Никаких приватных ключей для отправки ордеров. Текущий вопрос о Lighter нельзя решить изменением fee в Bybit CSV.
3. Минимум длительности и требуемое число независимых торговых дней определяются заранее power analysis; фиксированный будущий период, без остановки на красивом Sharpe. CI net edge должен превышать ноль после заранее заданной коррекции и стрессов.
4. Paper engine, только после GO: те же timestamps и state transitions, фактическая задержка, отвергнутые/частично исполненные заявки, комиссии, mark-margin, funding reconciliation и kill switch. Никаких live orders без отдельного разрешения.
5. При провале — сохранить NO-GO, не выбрать замену из просмотренного holdout. Новая гипотеза требует нового независимого эксперимента.

## Возможная научная линия

Разделить изменение концентрации дисперсии, условное продолжение пробоя и отношение gross edge/turnover к расходам. Сопоставление на одинаковых периодах/частотах и календарные естественные эксперименты сильнее простого сравнения Sharpe. Возможна статья с отрицательным результатом переноса; утверждение о диссертационной новизне требует отдельного обзора и научного руководителя.

## Источники

- [[2026-11-19 Noise band FINAL_REPORT]]
- [[2026-11-19 Noise band MODEL_SPECIFICATION]]
- [[2026-11-19 Noise band LITERATURE_REVIEW]]
'''
    with (NOTES/(PREFIX+'NEXT_STEPS.md')).open('x',encoding='utf-8') as f:f.write(nextsteps)
    prompt=Path('C:/Users/Ethan Kerr/.codex/attachments/cae0c839-9926-45c8-952a-d40336f75a11/Вставленный текст.txt').read_text(encoding='utf-8')
    with (NOTES/(PREFIX+'EXPERIMENTS.md')).open('a',encoding='utf-8') as f:
        f.write('''\n\n## Итоговый реестр и точные команды

Все команды из `E:\\All\\Acheba\\Hope_2\\Fast_test`, Python `.venv/Scripts/python.exe`. Старые проекты read-only. Повтор завершённого primary run блокируется COMPLETE marker; для нового технического повторения нужен новый revision prefix и сохранение прежних артефактов. Удалять COMPLETE для подмены результатов нельзя.

```powershell
.\\.venv\\Scripts\\python.exe noise_band_research\\research.py --self-check
.\\.venv\\Scripts\\python.exe noise_band_research\\independent_check.py
.\\.venv\\Scripts\\python.exe noise_band_research\\research.py --venue binance --symbol BTCUSDT
.\\.venv\\Scripts\\python.exe noise_band_research\\research.py --venue binance --symbol ETHUSDT
.\\.venv\\Scripts\\python.exe noise_band_research\\research.py --venue bybit --symbol BTCUSDT
.\\.venv\\Scripts\\python.exe noise_band_research\\research.py --venue bybit --symbol ETHUSDT
.\\.venv\\Scripts\\python.exe noise_band_research\\compare_markets.py
.\\.venv\\Scripts\\python.exe noise_band_research\\analyze_results.py
.\\.venv\\Scripts\\python.exe noise_band_research\\robustness.py
.\\.venv\\Scripts\\python.exe noise_band_research\\write_reports.py
.\\.venv\\Scripts\\python.exe noise_band_research\\verify_outputs.py
```

| Артефакт | Содержание / статус |
|---|---|
| `preregister.json` | Неизменённые гипотезы/пороги/периоды/критерии, до новых рыночных расчётов |
| `research_v1.py`, файлы без `v2_` | Сохранённый технически ошибочный первый прогон, не используется для GO/NO-GO |
| `research.py`, `v2_*_COMPLETE.json` | Исправленный engine, 4 завершённые панели, config/source hashes |
| `v2_*_trades.csv`, `v2_*_daily.csv` | 76 комбинаций исполнения с отдельными сделками и всеми тестовыми сессиями |
| `v2_*_events.parquet`, `v2_*_diagnostics.csv` | Все conditional observations, горизонты, распределения, контроли |
| `all_results.csv` | Все 6 cost scenarios и периоды, gross/fee/net, CAGR/Sharpe/DD, turnover, win/loss, hold time |
| `primary_conditional_tests.csv` | Holm family18, GO-A |
| `strategy_gate_tests.csv`, `candidate_decisions.json` | Детерминированный отбор, Holm38 и sensitivity76, NO-GO после confirmation |
| `conditional_controls.csv`, `signal_time_groups.csv`, `descriptive_regimes.csv` | Сравнения прогнозов, время от открытия, RV/rvol/funding; не новые стратегии |
| `robustness_blocks_and_tail.csv` | 7/14/28-дневные блоки, исключение top5, лучшие/худшие дни |
| `bybit_mark_funding_reconciliation.csv` | Проверка funding proxy и mark margin envelope |
| `legacy_spy_reproduction.json` | 104 сделки, точное совпадение со старым CSV |
| `cross_market_diagnostics_v2.csv` | Сопоставление SPY/BTC/ETH и CFD, dividend correction; v1 сохранён |
| `us_variance_share_by_year.csv` | Доля RV в официальные NYSE часы, отдельно от доли времени |
| `verification.json`, `artifact_manifest.json` | Итоговая проверка согласованности и provenance; создаются последней командой |

В первой реализации independent synthetic check воспроизвёл 2 ошибки (3/5 passed); bootstrap index alignment выявлен дополнительно. После технических исправлений 6/6 passed. Первичный полный ETH UTC 1x marked invalid по risk envelope; он не используется как экономически допустимая прибыль/убыток полного портфеля. Числа после исправлений приведены в FINAL_REPORT, а ранние записи выше оставлены как история.

Нет кандидата на GO-C: новый независимый контроль **не открывался**. Это завершённый отрицательный маршрут исследования по последовательным gates, а не выполненная и пройденная independent holdout проверка. Нет оснований запускать ML/D5 или новые модификации ради положительного результата.

## Полное прикреплённое ТЗ (дословно)

''')
        f.write('```text\n'+prompt+'\n```\n')
    r.checkpoint('Подготовлены итоговые FINAL_REPORT, MODEL_SPECIFICATION, NEXT_STEPS и развёрнутый EXPERIMENTS с полным исходным ТЗ. Общий вывод NO-GO для текущего класса при Bybit VIP0; zero-fee ETH US положителен описательно, независимого GO нет. Финальная проверка артефактов ещё выполняется.', [str(NOTES/(PREFIX+n)) for n in ['FINAL_REPORT.md','MODEL_SPECIFICATION.md','NEXT_STEPS.md','EXPERIMENTS.md','результаты.png']])


if __name__=='__main__':write()
