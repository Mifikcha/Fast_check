"""Render V2 Markdown only from saved result tables and evaluated decisions."""
import io,json,zipfile
from urllib.parse import quote
import numpy as np
import pandas as pd
import futures_curve_v2 as c
from futures_curve_v2_decide import read

def tab(df,cols=None):
 if cols:df=df[cols]
 def fmt(v):
  if pd.isna(v):return '—'
  if isinstance(v,(float,np.floating)):return f'{v:,.3f}'
  return str(v).replace('|','/').replace('\n',' ')
 return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))
def img(n):return f'![{n}]({quote(n)})'
def run():
 decisions=json.loads((c.ROOT/'futures_curve_v2_decisions.json').read_text(encoding='utf-8'));ver={x['experiment']:x for x in decisions['decisions']}
 sources=json.loads((c.ROOT/'futures_curve_v2_sources.json').read_text(encoding='utf-8'))
 audit=read('futures_curve_v2_audit_results.zip','audit.csv');changes=read('futures_curve_v2_audit_results.zip','v1_fixed_changes.csv');llchange=read('futures_curve_v2_audit_results.zip','v1_leadlag_changes.csv')
 roll=read('futures_curve_v2_audit_results.zip','roll_distributions.csv')
 e1=read('futures_curve_v2_e1_results.zip','strategy_metrics.csv');study=read('futures_curve_v2_e1_results.zip','event_study.csv');cases=read('futures_curve_v2_e1_results.zip','raw_path_audit_cases.csv')
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_e1_results.zip') as z:e1meta=json.loads(z.read('metadata.json'))
 e2=read('futures_curve_v2_e2_results.zip','economics.csv');ll=read('futures_curve_v2_e2_results.zip','statistics.csv');cm=read('futures_curve_v2_e2_results.zip','constant_maturity_statistics.csv')
 e2meta=json.loads((c.ROOT/'futures_curve_v2_e2_summary.json').read_text())
 dec=read('futures_curve_v2_e34_results.zip','decomposition_summary.csv');prediction=read('futures_curve_v2_e34_results.zip','deformation_predictions.csv');s34=read('futures_curve_v2_e34_results.zip','strategies.csv');risk=read('futures_curve_v2_e34_results.zip','risk_comparison.csv')
 e5=read('futures_curve_v2_e5_results.zip','stats.csv')
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_e5_results.zip') as z:q5=json.loads(z.read('quality.json'));p5=json.loads(z.read('parameters.json'))
 costs=read('futures_curve_v2_final_checks.zip','e34_cost_sensitivity.csv');delay=read('futures_curve_v2_final_checks.zip','e34_extra_delay.csv')
 review=json.loads((c.ROOT/'futures_curve_v2_review.json').read_text())
 ep=e1[(e1.strategy=='shock')&(e1.exit_rule=='fixed5')&(e1.hedge=='ordinary')&(e1.delay==1)&(e1.cost==15)].set_index('segment')
 frac=e2[e2.portfolio=='residual_fractional_diagnostic'].copy();frac['net_at_15_linear']=frac.gross_usd-15*frac.fractional_contract_sides
 continuation=[x['experiment'] for x in decisions['decisions'] if x['verdict']=='CONDITIONAL GO']
 headline='Основание для **ограниченного продолжения**: '+', '.join(continuation)+'.' if continuation else 'По заданным критериям оснований для продолжения проверенных правил не осталось.'
 overall='Полного GO всему направлению нет.' if not any(x['verdict']=='GO' for x in decisions['decisions']) else 'GO относится только к перечисленным экспериментам, а не всему направлению.'
 summary=pd.DataFrame([dict(experiment=x['experiment'],verdict=x['verdict'],confirmation=x.get('confirmation',x.get('original_US',x.get('original_replication','—')))) for x in decisions['decisions']])
 note=c.VAULT/'2026-12-08 Futures Curve Alpha Probe V2.md';old=note.read_text(encoding='utf-8-sig')
 if '\n## Журнал промежуточных этапов\n' in old:old=old.split('\n## Журнал промежуточных этапов\n',1)[1].split('\n## Промпты (дословно)',1)[0].strip()
 report=f'''# Futures Curve Alpha Probe V2

2026-12-08 · VIX и отдельная товарная проверка SHFE · V1 сохранён.

## Краткий вывод

{headline} У primary shock/fixed5 ordinary в новом2026 net **${ep.loc['new','net_usd']:,.2f}**, запас на расходы **${ep.loc['new','breakeven_usd_side']:,.2f}/контракт/сторону**, минимум после исключения любого одного кризиса **${ep.loc['new','loeo_min_net']:,.2f}**. Однако новых кластеров всего **{int(ep.loc['new','independent_episodes'])}** при заранее установленном минимуме **{c.CFG['verdict']['minimum_new_independent_episodes']}**; beta-хедж заметно меняет результат. Ресурсное решение **{ver['E1']['verdict']}**, подтверждение нового периода — **{ver['E1']['confirmation']}**.

Lead-lag сохраняется в части координат, но соответствующий факторный портфель не имеет достаточного экономического запаса. Проверенная надстройка carry по деформации и дневные литературные адаптации не дали устойчивого подтверждения. BM12 на12 рынках SHFE — отдельный отрицательный результат, не опровержение оригинальной американской стратегии.

{tab(summary)}

Пока нет основания выделять несколько лет под обещание прибыли от «динамики кривой вообще». Есть конкретная короткая проверка E1, которую следует выполнить до расширения математического аппарата.

## Данные, капитал и статус исполнения

`dev` = {c.SEGMENTS['dev']}, `seen` = {c.SEGMENTS['seen']}, `new` = {c.SEGMENTS['new']}. Seen уже изучен и не является независимым контролем. 2026 — новый для нашего анализа исторический период, не проспективный live-тест. Параметры записаны до расчётов в config; исправления и ранние результаты сохранены. Пороги по максимальной прибыли не оптимизировались.

VIX: капитал **${c.CAPITAL:,.0f}**, target gross **${c.GROSS:,.0f}**, целые лоты, $1000/пункт, расходы **{c.CFG['costs_usd_contract_side']} USD на каждую сторону каждой ноги**, основная таблица при$15. Margin stress **${c.CFG['margin_stress_usd_contract']:,.0f}/VX-контракт** без зачёта спредов проверяется против marked equity. Это сценарий, не история брокерских требований. Доход на свободный капитал не добавлен; капитал не уменьшался до маржи ради красивых процентов.

Settlement следующего дня — **ценовой proxy**, не подтверждённое исполнение TAS. Вход по уже известному settlement недостижим и отдельно помечен. Open ног — несинхронные первые сделки. Spot VIX CLOSE позже VX settlement: соответствующие сигналы помечены15:15 Chicago против settlement15:00, вход следующим днём. UTC/DST сохранены в таблицах. SHFE имеет отдельные CNY-капитал и комиссии; результаты валют не суммируются.

## 1. Какие ошибки V1 подтвердились

{tab(audit,['issue','status','count','impact'])}

В lead-lag shift до ограничения train пропускал будущий исход за границу. Count относится к source/target/lag парам, не независимым дням. В fixed-contract тестах ограничивался сигнал, но не выход. В H1 исходный purge уже работал: это подозрение не подтвердилось. Ledger V1 считал реальные ID; rank-скачки признаков **не означают искусственной прибыли на переносе**.

Фактических внутренних пропусков V1 относительно source-сессий не было, но дефект предыдущей строки проявляется на тестовом пропуске. V2 держит полную source-сетку; отсутствие цены не превращается в «предыдущий доступный день» с другой длиной периода. Аналитические **{c.CFG['constant_maturity_days']} дней** получены линейной интерполяцией без экстраполяции: нехватка края = NaN. Исполняемых синтетических контрактов из них не создано.

## 2. Какие результаты V1 изменились

Одна только правка границы не уничтожила F2→F3:

{tab(llchange[(llchange.source==2)&(llchange.target==3)])}

Исправленные fixed-contract сравнения:

{tab(changes[(changes.segment=='dev')&(changes.rule=='momentum')])}

Более существенна фаза сетки: прежний lag2 брал каждое второе наблюдение, lag1 — каждое. V2 сравнивает1/2/3/5 на одинаковых source-днях и отделяет доходность отдельного будущего дня от накопленной. Сильное прежнее отрицательное число lag2 нельзя приписывать только экономическому обратному ходу.

Описательный режимный срез V1 заменён самостоятельной MR-стратегией, включаемой только в бэквордации с теми же z60/порогом1 и собственными расходами:

{tab(e1[(e1.strategy=='mr_backwardation')&(e1.hedge=='ordinary')&(e1.delay==1)&(e1.cost==15)],['segment','net_usd','independent_episodes','loeo_min_net','breakeven_usd_side'])}

## 3. E1 — восстановление кривой после шоков

Триггеры: переход s15 ниже0; z(log F1/F5)>2; либо сумма r1−r5 за5 дней выше предыдущего60-дневного среднего на2 SD. Триггеры с промежутком<=21 сессии объединяются. Инверсия одна входит в event study, но strong-shock торговля ждёт первый действительно сильный z/relative-шок кластера. Это разделение событий и входов сохранено в метаданных.

Short ближний/long дальний: ID и целые размеры по signal, entry следующий settlement. Сравнения fixed5/нормализация с cap20; подтверждение первым сокращением того же спреда; ordinary/beta по предыдущим60 дням; delay2. Перед экспирацией закрытие; траектория цензурируется. Не наблюдавшееся восстановление не считается успешным.

{img(e1meta['plots'][0])}

{tab(study.groupby('segment').agg(events=('event_id','count'),recovered=('recovered_20','sum'),censored=('censored','sum'),median_extra_widening=('max_further_widening','median'),max_extra_widening=('max_further_widening','max'),median_observed_recovery=('recovery_sessions','median')).reset_index())}

Recovery = возврат конкретного спреда к уровню за5 сессий до anchor. Медиана времени — **только среди наблюдавшихся восстановлений**, не survival-медиана всей совокупности. В ZIP все горизонты до20, отдельные цены ног и максимальное дальнейшее расширение. Атлас включает все шоки, не только удачные:

{chr(10).join(img(n) for n in e1meta['plots'][1:4])}

Основные результаты при$15, delay1; LOEO удаляет кризисный кластер, не изменение лотов:

{tab(e1[(e1.cost==15)&(e1.delay==1)],['strategy','exit_rule','hedge','segment','net_usd','return_capital_pct','return_target_gross_pct','sharpe','max_dd_pct','independent_episodes','loeo_min_net','breakeven_usd_side'])}

{img(e1meta['plots'][4])}

Ordinary spread хеджирует одинаковый сдвиг в пунктах, но не всю market beta. Его положительный запас ещё не доказан как независимая shape alpha. Подтверждение восстановления и сложный выход не улучшают результат стабильно; добавлять фильтры по просмотренным кризисам не следует.

{tab(e1[(e1.strategy=='shock')&(e1.exit_rule=='fixed5')&(e1.hedge=='ordinary')&e1.segment.isin(['seen','new'])],['segment','delay','cost','net_usd','loeo_min_net','breakeven_usd_side'])}

Непосредственных roll-day сигналов primary shock не обнаружено. Исключения ±1/±5 roll сохранены в review JSON: положительный остаток после±5 в new имеет слишком мало эпизодов. Это диагностика, **не выбранный торговый фильтр**.

Независимые реальные пути от raw-котировок через исторические признаки, сигнал, ID, размер, цены и расходы до P&L:

{tab(cases,['segment','signal_date','near','far','raw_signal_z_spread','raw_signal_relative_z','q_near','q_far','gross_usd','cost_usd','net_usd','all_checks'])}

Есть и убыточный новый случай; он не исключён. Полные времена/окна/цены в raw_path_audit_cases и shock_trades. Главные препятствия — исполнение, beta и количество независимых кризисов.
'''
 report+=f'''
## 4. E2 — сохранившаяся связь и артефакты

Текущая и будущая доходности fixed-ID относятся к набору, выбранному на signal t. Для постоянных60/90 дней цены аналитические. Beta/PCA обучены только на dev; LOO исключает изучаемый контракт, pair-excluded исключает сразу F2 и F3.

{tab(ll[(ll.method=='regression_mean')&(ll['filter']=='all')&(ll.outcome=='future_day')&ll.segment.isin(c.SEGMENTS)],['segment','lag','n','corr','rank_corr'])}

{img(e2meta['images'][0])}

Методы, ликвидность и выбросы:

{tab(ll[(ll.lag==1)&(ll.outcome=='future_day')&ll.segment.isin(['seen','new'])&((ll.method=='regression_mean')|((ll['filter']=='all')&ll.method.isin(['raw','pair_excluded','pca','external_spx'])))],['segment','method','filter','n','corr','rank_corr'])}

Пороги экстремумов взяты из dev только для диагностики, не торгового отбора. Исключения roll/±1/±5 и dte20 меняют n; сравнивать одни коэффициенты нельзя. Постоянные сроки:

{tab(cm[(cm.lag==1)&(cm.outcome=='future_day')&cm.segment.isin(['seen','new'])],['segment','method','n','corr','rank_corr'])}

{img(e2meta['images'][1])}

Включение target в фактор не объясняет **весь** fixed-ID эффект: pair-excluded тоже может сохранять связь. Но постоянные сроки и другие факторы существенно меняют величину. Особый результат F3 не является универсальной закономерностью всей кривой.

Изменение Cboe с **{sources['cboe_settlement_change']['effective_trade_date']}** подтверждено уведомлением и CFTC filing: расширено окно VWAP, повышен порог объёма, изменены fallback. Правило не выделяет именно F3, причинность не установлена. Сравнение до/после описательное; состав режимов разный:

{tab(ll[(ll.method=='regression_mean')&(ll['filter']=='all')&(ll.outcome=='future_day')&(ll.lag==1)&ll.segment.str.startswith('method_change')],['segment','n','corr','rank_corr'])}

Экономика должна соответствовать остатку: F3 против beta×среднего четырёх других доходностей, долларовые веса переводятся в реальные контракты. При небольшом gross целые лоты оставляют заметную market exposure. Обычный1:−1 — только comparator, не подмена beta-neutral.

Fractional matched-factor — аналитический потолок без целочисленного ограничения. diag_settle0 использует уже известный settlement и **недостижим**. net_at_15_linear = gross−$15×полностью неттированные дробные стороны; это не фактические fills:

{tab(frac[frac.segment.isin(['seen','new'])],['scenario','segment','gross_usd','fractional_contract_sides','net_at_15_linear','breakeven_usd_side'])}

{img(e2meta['images'][3])}

Результат целочисленной версии при$15 и оставшийся факторный риск:

{tab(e2[(e2.portfolio=='residual_integer')&(e2.cost==15)&e2.segment.isin(['seen','new'])],['scenario','segment','net_usd','mean_abs_factor_exposure_usd','mean_hedge_error_fraction','sharpe','max_dd_pct','breakeven_usd_side'])}

{img(e2meta['images'][2])}

Корреляция относится к маленькому компоненту, на который приходится часть gross, зато хедж требует оплачиваемых ног. Поэтому высокая корреляция совместима с отсутствием прибыли. Даже недостижимый потолок не имеет нужного запаса: покупать intraday ради этого ежедневного сигнала не оправдано. Итог **{ver['E2']['verdict']}**.

## 5. E3 — roll-down и деформация

Для удерживаемого ID с τ на предыдущей дате и календарным Δt:

$$RD=F(t,\\tau-\\Delta t)-F(t,\\tau),\\quad DEF=F(t+\\Delta t,\\tau-\\Delta t)-F(t,\\tau-\\Delta t).$$

Проверено RD+DEF=изменению цены того же ID, затем обе части умножены на реальные количества и$1000. Сумма gross по компонентам сверена с фактически исполненным short_front по каждому сегменту.

Для самого ближнего контракта τ−Δt часто левее всех существующих фьючерсов. Без экстраполяции futures-only разложение тогда отсутствует. Полная иллюстрация добавляет **наблюдаемый spot VIX приτ=0** как аналитический якорь. Это модель границы, не исполняемый фьючерс, и CLOSE spot несинхронен settlement. Тождество с остатком по построению не доказывает уникальность или экономическую правильность атрибуции:

{tab(dec)}

{img('2026-12-08 futures_curve_v2_e3_decomposition.png')}

roll_share_gross может быть больше1 или отрицательной, если компоненты компенсируются или итог отрицателен. Это алгебраическая доля **по принятому представлению**, не универсальная доля прибыли от carry. Futures-only coverage показывает предел идентификации без spot-якоря.

Прогноз следующей доступной деформации: fixed ridge10; baseline явно рассчитанный текущий roll-down/CM-carry/уровень VIX/моментум, затем CM-кривизна и изменение наклона. Все target windows ограничены сегментами:

{tab(prediction)}

Risk_gate продаёт VX только при неположительном прогнозе деформации; порог0 не подбирался. Результат и benchmark ниже. Улучшение MSE не считается прибылью. В поздней сверке добавлен явно требуемый roll-down-признак вместо одного proxy наклона; предыдущий прогон сохранён в e34_before_roll_feature.zip. Это исправление полноты baseline, не независимое повторное подтверждение на2026. Сокращение убытка само по себе не означает положительную торговую прибыль. Ресурсный итог для этой надстройки — **{ver['E3']['verdict']}**; разложение остаётся диагностикой.

## 6. E4 — литературные стратегии, hedge и Ridge

Первоисточники изучались дальше аннотаций, где доступен текст; точные страницы и ограничения доступа сохранены в sources JSON:

'''
 for paper in sources['papers']:
  report+=f"- **{paper['authors']} — {paper['title']}**. [{paper['journal_year']}]({paper['url']}). Прочитано: {paper['full_text_read']}. Ограничение: {paper.get('replication_limit',paper.get('rules',{}).get('adaptation_limits','см. sources JSON'))}.\n"
 report+=f'''
Реализована дневная адаптация Simon–Campasano версии2012: ближайший контракт с>=10 биржевыми сессиями; D=(F−spot VIX)/business-TTS; short D>0,10, long D<−0,10; fixed5 и ранний выход при возврате за±0,05. Авторские синхронные котировки после15:00CT здесь заменены следующим settlement. Разные версии бумаги не смешивались; точная репликация **не заявляется**.

Hedge функциональной формы автора: ежегодное expanding обучение ΔVX на процентное изменение фондового рынка и его взаимодействие с business-TTS, коэффициенты прежних лет. Здесь **SPY вместоES**, целые акции/VX, общий gross и фиксированный входной hedge. SPY raw prices и дивиденды учтены; short borrow30bp/год, комиссия$0,005/акция+1bp/сторону — сценарии, не исторические тарифы. Yahoo дал данные; первоначальный Stooq вернул HTML-проверку, она не принята за цены. Без достаточной истории сделка не называется хеджированной. TTS относится к фактически удерживаемому ID; ошибка обрезания TTS концом данных исправлена, предыдущий ZIP сохранён.

Johnson использует структуру **опционных дисперсий**, не пять ценVX. Его leave-one-out с будущими непересекающимися наблюдениями не является real-time walk-forward. Cheng прогнозирует физический VIX, поэтому generic F−VIX не равен premium. Полные веса Asensio не доступны; их не выдумывали. Short-Term VIX Futures использует также недельные сроки и latent-модель. Эти оригиналы не опровергнуты нашими простыми правилами.

Ridge price и price+curve теперь непосредственно формируют торговые позиции, устраняя пробелV1. Фиксированная dev-модель, bounded labels и прежний набор признаков, без refit по2026. Generic carry_sign = short contango /long backwardation; это не экономически противоположный dir_s15 V1.

{tab(s34,['strategy','segment','gross_usd','net_usd','return_capital_pct','sharpe','max_dd_pct','breakeven_usd_side'])}

Оборот и удаление лучшего блока/сделки:

{tab(s34[s34.segment=='new'],['strategy','episode_unit','independent_episodes','avg_episode_usd','loeo_min_net','turnover_x','max_margin_stress'])}

`month_block` у непрерывных правил — **не независимый кризис**. Поле mechanical_screen в сырых таблицах — предварительный механический фильтр, **не итоговый вердикт**; итог формирует отдельный decisions JSON. Прибыльный год Ridge после отрицательного seen не назван устойчивостью. SC-сделки также могут относиться к одному кризису.

{img('2026-12-08 futures_curve_v2_e4_pnl.png')}

Риск-сопоставимый benchmark: scale только по dev-vol, capped исходнымgross; количества short VX округлены вниз, расходы пересчитаны ledger. Фактическая vol показана — целые лоты не гарантируют точного равенства риска:

{tab(risk[risk.segment=='new'],['strategy','dev_risk_match_short_scale','strategy_net','risk_matched_short_net','incremental_net','strategy_realized_vol','benchmark_realized_vol'])}

Net при разных VX-издержках, ETF-расходы сохранены отдельно:

{tab(costs[costs.segment=='new'].pivot(index='strategy',columns='cost',values='net_usd').reset_index())}

Дополнительная source-сессия задержки без изменения размеров по будущей цене:

{tab(delay[delay.segment=='new'],['strategy','net_usd','sharpe','breakeven_usd_side'])}

SPY-hedge не включён в упрощённый delay-срез: иначе потерялись бы его дивиденды/borrow; для него эта чувствительность остаётся непроверенной. Итог **{ver['E4']['verdict']} для выполненных адаптаций**, полные оригинальные стратегии **{ver['E4']['original_replication']}**.

## 7. E5 — товарный BM за12 месяцев

Официальная SHFE: **{q5['markets_n']} рынков, {q5['contracts']} индивидуальных ID, {q5['raw_rows']} строк, {q5['snapshots']} снимков**, {q5['first']}—{q5['last']}. Медь/алюминий/цинк/свинец/никель/олово/золото/серебро, арматура/прокат/каучук/битум. Множители проверены по официальным текущим и историческим источникам. US нефть/газ/пшеница/кукуруза не подменены этими рынками.

Оригинальные формулы: месячные same-ID R1/R2; на конце t допустим delivery-month **строго позжеt+2**; перенос в ближайший допустимый ID; BM12=prod12(1+R1)−prod12(1+R2). Momentum и basis F2/F1−1 сравниваются с BM12. Межрынок **High4−Low4**, равные веса, nearby и spreading(R1−R2). Это не VIX BM60.

Original endpoint-ориентир сохранён отдельно. Основной денежный тест: сигнал законченного месяца, вход на первом следующем торговом Open, выход на первом Open следующего месячного ребаланса, целые лоты/все ноги/расходы. **SHFE-адаптация**, не оригинальная американская выборка/календарь/валюта. Капитал **{p5['capital']:,.0f}CNY**, targetgross **{p5['gross']:,.0f}CNY** — для дорогих целых товарных лотов, не фиктивный FX-пересчёт.

{tab(e5[(e5.cost_bp_side==4.4)&(e5.segment=='new')],['strategy','basket','months','gross_cny','net_cny','capital_return_pct','gross_return_pct','monthly_sharpe','monthly_max_dd_pct','breakeven_bp_side'])}

{img('2026-12-08 futures_curve_v2_E5.png')}

{tab(e5[(e5.cost_bp_side==4.4)&(e5.segment=='new')],['strategy','basket','avg_trade_cny','independent_episodes','contract_sides','turnover_capital_x','worst_after_excluding_one_month_cny','required_full_notional_collateral_cny'])}

{tab(e5[(e5.strategy=='bm12')&(e5.segment=='new')],['basket','cost_bp_side','gross_cny','net_cny','breakeven_bp_side'])}

Monthly maxDD — только по endpoints, **не внутримесячная просадка**. Полный gross покрывается collateral-stress, но история variation margin/intramonth не восстановлена. Месячные исходы неперекрывающиеся, не гарантированно независимые.

Seen содержит **{len(q5['missing_execution_outcomes'])}** неполных случаев вокруг отсутствующего Open hc2504. Полная исполнимая доходность этого периода **не установлена**; complete-case нельзя выдавать за подтверждение. Пропуски явно сохранены; новый период execution_complete этим не затронут. Капитал не уменьшен до маржи. Отрицательные результаты сохранены.

Оригинальная US BM — **{ver['E5']['original_US']}**, а не NO GO. Доступ/стоимость проверены без покупки и регистрации:

'''
 for source in sources['E5']['data_candidates']:
  report+=f"- [{source['source']}]({source['url']}): {source['status']}. Доступ/цена: {source.get('price','см. описание')}.\n"
 report+=f'''
Цена подписки/кредита провайдера не является сметой конкретного исторического датасета. Будущий US-тест требует сначала coverage, стоимости и пробных индивидуальных контрактов, не continuous.

## 8. Экономический механизм и математическая задача

**E1:** временный шок сильнее меняет близкий срок; после ухода паники спред может нормализоваться. Это интерпретация, не причинное доказательство. Часть ordinary прибыли может быть условной short-volatility премией. Следующая задача — прогноз неблагоприятного дополнительного расширения и целые веса, сохраняющие прибыль **после** beta-хеджа, задержки и всех ног. Оптимизировать нужно ожидаемый исполняемый P&L минус стоимость изменений при ограничении хвостового риска, не красоту восстановления.

**E2:** очищенная связь может отражать последовательность обновления settlement/срочный дисбаланс и частично зависеть от фактора. Но малый остаток требует многоногого хеджа. Недостаточный ceiling — причина закрыть ежедневную монетизацию, не строить более сложную нейросеть.

**E3:** carry и неожиданные деформации компенсируются. Spot-граница не идентифицирует уникальный roll-down. Атрибуцию можно сохранить для диагностики; проверенная риск-надстройка недостаточно полезна на новых данных.

**E4/E5:** опционная variance-структура, прогноз физического VIX, относительные товарные позиции и дневной VX rank имеют разные цели. Отрицательная упрощённая адаптация не опровергает источник, но и не обосновывает годы разработки.

## 9. Что исследовать дальше

У E1 есть конкретное основание для **{ver['E1']['verdict']}**: денежный масштаб и запас расходов приведены выше; LOEO primary на новом периоде положителен. Препятствия — мало новых эпизодов, beta и отсутствие синхронного исполнения. Следующий тест: зафиксировать ровно тот же strong-shock/fixed5 протокол, время публикации сигнала, синхронные bid/ask двух ног и отдельный beta-hedge; не менять порог/окно по изученным2023–2026. Подтверждение — заранее заданное число **новых** независимых кластеров, положительный net при измеренных расходах, положительный LOEO и запас на сторону. Если запас исчезнет при реальном hedge/исполнении, E1 закрывается.

Это ограниченная следующая проверка, не немедленная торговая рекомендация и не выделение нескольких лет. Уже изученные годы повторно не станут независимым подтверждением. Оригинальная US BM — отдельный возможный зафиксированный тест после согласования конкретной стоимости данных; SHFE не считается его независимой репликацией.

## 10. Что необходимо закрыть

{tab(pd.DataFrame([{'experiment':x['experiment'],'verdict':x['verdict'],'next_action':x['next_test']} for x in decisions['decisions']]))}

Не проверены синхронные fills, intraday-затухание, точная история broker margin/TAS-заявок, проспективный live-период и intramonth SHFE. Не получены полные методы всех работ; точные репликации помечены отдельно. E4 SPY неES; у E1 траектории после экспирации цензурируются, данные не дорисованы.

## Проверки и воспроизводимость

V1 проверяется по `futures_curve_v2_v1_snapshot.json`, исходный коммит `aae26b295e9b70b070d641387484c11105b72d44`. V2 выводы не вшиты в report generator: `futures_curve_v2_decide.py` читает результаты/критерии и создаёт decisions.json; Markdown только отображает их. Resource-решение CONDITIONAL означает наличие денежного основания для **ограниченного** следующего теста; не отменяет INSUFFICIENT подтверждения при малом новом n.

Проверки: signal/entry/exit границы; future-mutation признаков/факторов; перенос неподвижных контрактов; source-панель с пропуском; частичная позиция/разворот; NaN/нулевая ликвидность; недопустимое время исполнения; целые размеры/gross; marked equity против margin-stress; независимые raw-реконструкции реальных E1-сделок. Открытых замечаний review: **{len(review.get('open_findings',[]))}**. Результаты/хеши в verification JSON. Это не проверка фактического биржевого исполнения.

```powershell
.\\.venv\\Scripts\\python.exe -B -W ignore::DeprecationWarning futures_curve_v2.py fetch
.\\.venv\\Scripts\\python.exe -B -W ignore::DeprecationWarning futures_curve_v2_tests.py
.\\.venv\\Scripts\\python.exe -B -W ignore::DeprecationWarning futures_curve_v2_audit.py
.\\.venv\\Scripts\\python.exe -B -W ignore::DeprecationWarning futures_curve_v2_e1.py
.\\.venv\\Scripts\\python.exe -B -W ignore::DeprecationWarning futures_curve_v2_e2.py
.\\.venv\\Scripts\\python.exe -B -W ignore::DeprecationWarning futures_curve_v2_e34.py
.\\.venv\\Scripts\\python.exe -B futures_curve_v2_e5.py selfcheck
.\\.venv\\Scripts\\python.exe -B futures_curve_v2_e5.py run
.\\.venv\\Scripts\\python.exe -B -W ignore::DeprecationWarning futures_curve_v2_final_checks.py
.\\.venv\\Scripts\\python.exe -B futures_curve_v2_decide.py
.\\.venv\\Scripts\\python.exe -B futures_curve_v2_report.py
.\\.venv\\Scripts\\python.exe -B futures_curve_v2_verify.py
```

Корень `E:/All/Acheba/Hope_2/Fast_test`; данные V2 дополняют V1 raw. E5 fetch отдельной командой восстанавливает месячные snapshots. Ответы сохранены extra.zip/e5_raw.zip и raw Yahoo JSON; первоисточники/параметры/множители в sources.json. Численные таблицы, ID, метки времени, отрицательные и промежуточные результаты — `futures_curve_v2_*_results.zip`. Графики рядом с Markdown. Папок/зависимостей не добавляли.

Полная выгрузка чата не получена: использован видимый запрос и фактические артефакты. Подробные исправления в review JSON. После готового отчёта код/данные/расчёты коммитятся в stageN1-hl-news; vault и локальные PDF не публикуются.

## Источники

'''
 entries=[('Cboe individual VX catalog','https://www-api.cboe.com/us/futures/market_statistics/historical_data/product/list/VX/'),('Cboe settlement update',sources['cboe_settlement_change']['url']),('CFTC implementation confirmation',sources['cboe_settlement_change']['implementation_confirmation']['url']),('Cboe spot history','https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv'),('Boons & Prado author paper',sources['E5']['original_source']),('SHFE daily data',sources['E5']['data_candidates'][0]['url']),('SPY Yahoo raw prices','https://query1.finance.yahoo.com/v8/finance/chart/SPY?period1=1483228800&period2=1796774400&interval=1d&events=div%2Csplits')]
 entries += [(p['title'],p.get('author_pdf',p['url'])) for p in sources['papers']]
 for title,url in entries:report+=f'- [{title}]({url})\n'
 report+='\n## Журнал промежуточных этапов\n\n'+old+'\n\n## Промпты (дословно)\n\n'
 req=c.ROOT/'futures_curve_v2_request.txt'
 report+='```text\n'+(req.read_text(encoding='utf-8-sig') if req.exists() else 'Видимый запрос V2 в текущем чате; экспорт не получен.')+'\n\nПродолжай\n```\n'
 report+='\n## Итоговое решение\n\n'+'; '.join(x['experiment']+' — **'+x['verdict']+'**' for x in decisions['decisions'])+'. Оригинальная US basis-momentum — **'+ver['E5']['original_US']+'**. Полного GO всему направлению нет.\n'
 note.write_text(report,encoding='utf-8');print(note);return note
if __name__=='__main__':run()
