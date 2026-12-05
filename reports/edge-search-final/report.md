# Поиск edge: swing-v1

## Итог

**Edge не найден.** Ни одна из пяти гипотез не прошла все четыре условия на confirmation-периоде (n_trials = 10).

## Гипотезы

| Гипотеза | Стенд | Период | IC | Sharpe | CAGR | MaxDD | Оборот | DSR | Вердикт |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| H1 · Trend following (MA200 | A | exploration | +0.032 | 0.44 | +5.0% | -30.8% | 0.02 | 0.000 | — |
| H1 · Trend following (MA200 | A | confirmation | +0.001 | -0.02 | -0.6% | -22.9% | 0.03 | 0.001 | FAIL |
| H2 · Cross-sectional moment | A | exploration | +0.094 | 0.33 | +4.2% | -41.5% | 0.03 | 0.000 | — |
| H2 · Cross-sectional moment | A | confirmation | +0.025 | -0.18 | -4.0% | -33.6% | 0.04 | 0.000 | FAIL |
| H3 · Low volatility | A | exploration | -0.055 | -0.25 | -5.6% | -51.1% | 0.02 | 0.000 | — |
| H3 · Low volatility | A | confirmation | -0.015 | 0.26 | +2.5% | -21.1% | 0.02 | 0.006 | FAIL |
| H4 · Short-term reversal | A | exploration | -0.014 | 0.09 | -0.1% | -41.9% | 0.35 | 0.000 | — |
| H4 · Short-term reversal | A | confirmation | +0.014 | 0.05 | -0.8% | -33.2% | 0.35 | 0.002 | FAIL |
| H5 · Combo H1+H2+H3 | A | exploration | +0.018 | 0.30 | +3.7% | -37.5% | 0.04 | 0.000 | — |
| H5 · Combo H1+H2+H3 | A | confirmation | +0.011 | -1.42 | -16.6% | -51.2% | 0.05 | 0.000 | FAIL |
| H1 · Trend following (MA200 | B | confirmation | +0.028 | 0.42 | +6.7% | -41.7% | 0.02 | 0.000 | FAIL |
| H2 · Cross-sectional moment | B | confirmation | +0.041 | 0.84 | +22.1% | -41.3% | 0.04 | 0.015 | FAIL |
| H3 · Low volatility | B | confirmation | +0.087 | 0.29 | +4.4% | -58.1% | 0.03 | 0.000 | FAIL |
| H4 · Short-term reversal | B | confirmation | +0.014 | 0.57 | +13.7% | -39.8% | 0.37 | 0.001 | FAIL |
| H5 · Combo H1+H2+H3 | B | confirmation | +0.073 | 0.28 | +4.0% | -61.2% | 0.04 | 0.000 | FAIL |

## Испытанные конфигурации

n_trials = **10** (5 гипотез × стенды × периоды). DSR посчитан именно с этим числом — занижать его значило бы производить ложный edge.

| Гипотеза | Ребаланс | Параметры |
| --- | ---: | --- |
| H1 | 20 дн | MA200, равные веса, кэш при отсутствии трендов |
| H2 | 20 дн | momentum 252→21, top-5/bottom-5, inverse-vol |
| H3 | 20 дн | inverse vol-60, top-5/bottom-5 |
| H4 | 5 дн | reversal-5, top-5/bottom-5 (контроль издержек) |
| H5 | 20 дн | среднее сигналов H1, H2, H3 |

## Почему не прошло

- **H1** (A): Sharpe -0.02 ≤ 0.5; DSR 0.001 < 0.95
- **H2** (A): Sharpe -0.18 ≤ 0.5; DSR 0.000 < 0.95; доля фолдов 33% < 60%
- **H3** (A): Sharpe 0.26 ≤ 0.5; DSR 0.006 < 0.95
- **H4** (A): Sharpe 0.05 ≤ 0.5; DSR 0.002 < 0.95; доля фолдов 0% < 60%
- **H5** (A): Sharpe -1.42 ≤ 0.5; DSR 0.000 < 0.95; доля фолдов 0% < 60%
- **H1** (B): Sharpe -0.02 ≤ 0.5; DSR 0.001 < 0.95
- **H2** (B): Sharpe -0.18 ≤ 0.5; DSR 0.000 < 0.95; доля фолдов 33% < 60%
- **H3** (B): Sharpe 0.26 ≤ 0.5; DSR 0.006 < 0.95
- **H4** (B): Sharpe 0.05 ≤ 0.5; DSR 0.002 < 0.95; доля фолдов 0% < 60%
- **H5** (B): Sharpe -1.42 ≤ 0.5; DSR 0.000 < 0.95; доля фолдов 0% < 60%

## Equity curves (cumulative log-return, net)

- `B:H2:confirmation`: +213.0% накопленным итогом
- `B:H4:confirmation`: +154.8% накопленным итогом
- `B:H5:confirmation`: +76.5% накопленным итогом
- `B:H1:confirmation`: +75.4% накопленным итогом
- `B:H3:confirmation`: +73.0% накопленным итогом
- `A:H1:exploration`: +nan% накопленным итогом
- `A:H1:confirmation`: +nan% накопленным итогом
- `A:H2:exploration`: +nan% накопленным итогом
- `A:H2:confirmation`: +nan% накопленным итогом
- `A:H3:exploration`: +nan% накопленным итогом
- `A:H3:confirmation`: +nan% накопленным итогом
- `A:H4:exploration`: +nan% накопленным итогом
- `A:H4:confirmation`: +nan% накопленным итогом
- `A:H5:exploration`: +nan% накопленным итогом
- `A:H5:confirmation`: +nan% накопленным итогом

## Ограничения

- Стенд A (ETF 2004–2017) не содержит survivorship bias, но не покрывает последние годы; стенд B (акции 2018–2026) — только выжившие компании.
- 20 дней — горизонт IC; реальная торговля по сигналу H1/H2/H3 может давать другой оборот и проскальзывание.
- Издержки 10 б.п. — консервативная оценка для ETF, но для мелких бумаг стенда B может быть оптимистичной.
- DSR — не гарантия, а поправка на множественные испытания при заявленном числе конфигураций.

## Конфигурация прогона

```yaml
cost_bps: 10.0
stands: A,B
basis: close-to-close, cost_bps=10, k=5
```
