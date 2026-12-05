# Поиск edge: swing-v1

## Итог

**Edge не найден.** Ни одна из пяти гипотез не прошла все четыре условия на confirmation-периоде (n_trials = 14).

## Гипотезы

| Гипотеза | Стенд | Период | IC | Sharpe | CAGR | MaxDD | Оборот | DSR | Вердикт |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| H1 · Trend following (MA200 | C | exploration | +0.008 | -0.19 | -4.6% | -53.0% | 0.02 | 0.000 | — |
| H2 · Cross-sectional moment | C | exploration | -0.013 | -0.74 | -20.9% | -83.1% | 0.04 | 0.000 | — |
| H3 · Low volatility | C | exploration | +0.019 | -0.20 | -8.0% | -65.6% | 0.02 | 0.000 | — |
| H4 · Short-term reversal | C | exploration | +0.015 | 0.50 | +9.3% | -29.6% | 0.37 | 0.000 | — |
| H5 · Combo H1+H2+H3 | C | exploration | -0.007 | -0.46 | -15.8% | -71.6% | 0.05 | 0.000 | — |
| H6 ·  | C | exploration | -0.143 | -0.29 | -2.8% | -28.6% | 0.01 | 0.000 | — |
| H7 ·  | C | exploration | -0.242 | -0.76 | -5.4% | -33.6% | 0.01 | 0.000 | — |
| H1 · Trend following (MA200 | C | confirmation | -0.018 | 0.45 | +7.0% | -19.8% | 0.03 | 0.018 | FAIL |
| H2 · Cross-sectional moment | C | confirmation | +0.015 | -0.25 | -3.9% | -30.4% | 0.04 | 0.001 | FAIL |
| H3 · Low volatility | C | confirmation | +0.008 | 0.21 | +2.1% | -21.6% | 0.04 | 0.006 | FAIL |
| H4 · Short-term reversal | C | confirmation | +0.010 | -0.97 | -12.3% | -43.8% | 0.39 | 0.000 | FAIL |
| H5 · Combo H1+H2+H3 | C | confirmation | +0.013 | -0.28 | -6.0% | -26.0% | 0.05 | 0.000 | FAIL |
| H6 ·  | C | confirmation | -0.006 | 0.18 | +1.4% | -23.9% | 0.06 | 0.005 | FAIL |
| H7 ·  | C | confirmation | +0.018 | 0.24 | +2.4% | -18.1% | 0.07 | 0.007 | FAIL |
| H1 · Trend following (MA200 | D | exploration | -0.050 | 0.62 | +12.0% | -25.5% | 0.03 | 0.058 | — |
| H2 · Cross-sectional moment | D | exploration | -0.052 | -0.94 | -28.1% | -66.7% | 0.04 | 0.000 | — |
| H3 · Low volatility | D | exploration | -0.084 | -1.03 | -34.8% | -72.8% | 0.04 | 0.000 | — |
| H4 · Short-term reversal | D | exploration | +0.024 | -0.87 | -22.8% | -40.7% | 0.38 | 0.000 | — |
| H5 · Combo H1+H2+H3 | D | exploration | -0.082 | -1.22 | -36.0% | -70.1% | 0.06 | 0.000 | — |
| H6 ·  | D | exploration | -0.050 | -0.93 | -17.2% | -38.3% | 0.05 | 0.000 | — |
| H7 ·  | D | exploration | -0.118 | -1.66 | -28.7% | -49.6% | 0.07 | 0.000 | — |
| H1 · Trend following (MA200 | D | confirmation | -0.011 | 0.16 | +1.3% | -20.5% | 0.03 | 0.020 | FAIL |
| H2 · Cross-sectional moment | D | confirmation | +0.018 | -0.82 | -10.3% | -21.6% | 0.04 | 0.001 | FAIL |
| H3 · Low volatility | D | confirmation | +0.053 | 0.43 | +6.3% | -21.6% | 0.05 | 0.044 | FAIL |
| H4 · Short-term reversal | D | confirmation | +0.007 | -0.30 | -4.7% | -19.7% | 0.39 | 0.004 | FAIL |
| H5 · Combo H1+H2+H3 | D | confirmation | +0.041 | -0.10 | -3.5% | -17.8% | 0.05 | 0.008 | FAIL |
| H6 ·  | D | confirmation | -0.014 | -0.70 | -7.8% | -16.5% | 0.06 | 0.001 | FAIL |
| H7 ·  | D | confirmation | +0.039 | -0.23 | -4.8% | -22.5% | 0.07 | 0.005 | FAIL |

## Испытанные конфигурации

n_trials = **14** (5 гипотез × стенды × периоды). DSR посчитан именно с этим числом — занижать его значило бы производить ложный edge.

| Гипотеза | Ребаланс | Параметры |
| --- | ---: | --- |
| H1 | 20 дн | MA200, равные веса, кэш при отсутствии трендов |
| H2 | 20 дн | momentum 252→21, top-5/bottom-5, inverse-vol |
| H3 | 20 дн | inverse vol-60, top-5/bottom-5 |
| H4 | 5 дн | reversal-5, top-5/bottom-5 (контроль издержек) |
| H5 | 20 дн | среднее сигналов H1, H2, H3 |

## Почему не прошло

- **H1** (C): Sharpe 0.45 ≤ 0.5; DSR 0.018 < 0.95; доля фолдов 50% < 60%
- **H2** (C): Sharpe -0.25 ≤ 0.5; DSR 0.001 < 0.95; доля фолдов 50% < 60%
- **H3** (C): Sharpe 0.21 ≤ 0.5; DSR 0.006 < 0.95
- **H4** (C): Sharpe -0.97 ≤ 0.5; DSR 0.000 < 0.95; доля фолдов 0% < 60%
- **H5** (C): Sharpe -0.28 ≤ 0.5; DSR 0.000 < 0.95; доля фолдов 50% < 60%
- **H6** (C): Sharpe 0.18 ≤ 0.5; DSR 0.005 < 0.95
- **H7** (C): Sharpe 0.24 ≤ 0.5; DSR 0.007 < 0.95
- **H1** (D): Sharpe 0.45 ≤ 0.5; DSR 0.018 < 0.95; доля фолдов 50% < 60%
- **H2** (D): Sharpe -0.25 ≤ 0.5; DSR 0.001 < 0.95; доля фолдов 50% < 60%
- **H3** (D): Sharpe 0.21 ≤ 0.5; DSR 0.006 < 0.95
- **H4** (D): Sharpe -0.97 ≤ 0.5; DSR 0.000 < 0.95; доля фолдов 0% < 60%
- **H5** (D): Sharpe -0.28 ≤ 0.5; DSR 0.000 < 0.95; доля фолдов 50% < 60%
- **H6** (D): Sharpe 0.18 ≤ 0.5; DSR 0.005 < 0.95
- **H7** (D): Sharpe 0.24 ≤ 0.5; DSR 0.007 < 0.95

## Equity curves (cumulative log-return, net)

- `C:H1:confirmation`: +23.4% накопленным итогом
- `D:H3:confirmation`: +13.0% накопленным итогом
- `C:H3:confirmation`: +9.4% накопленным итогом
- `C:H7:confirmation`: +9.4% накопленным итогом
- `C:H6:confirmation`: +5.4% накопленным итогом
- `D:H1:confirmation`: +5.2% накопленным итогом
- `D:H5:confirmation`: -3.2% накопленным итогом
- `D:H7:confirmation`: -6.2% накопленным итогом
- `D:H4:confirmation`: -6.7% накопленным итогом
- `C:H2:confirmation`: -8.6% накопленным итогом
- `C:H5:confirmation`: -12.8% накопленным итогом
- `D:H6:confirmation`: -12.8% накопленным итогом
- `D:H2:confirmation`: -17.2% накопленным итогом
- `C:H4:confirmation`: -33.4% накопленным итогом
- `C:H1:exploration`: +nan% накопленным итогом
- `C:H2:exploration`: +nan% накопленным итогом
- `C:H3:exploration`: +nan% накопленным итогом
- `C:H4:exploration`: +nan% накопленным итогом
- `C:H5:exploration`: +nan% накопленным итогом
- `C:H6:exploration`: +nan% накопленным итогом
- `C:H7:exploration`: +nan% накопленным итогом
- `D:H1:exploration`: +nan% накопленным итогом
- `D:H2:exploration`: +nan% накопленным итогом
- `D:H3:exploration`: +nan% накопленным итогом
- `D:H4:exploration`: +nan% накопленным итогом
- `D:H5:exploration`: +nan% накопленным итогом
- `D:H6:exploration`: +nan% накопленным итогом
- `D:H7:exploration`: +nan% накопленным итогом

## Ограничения

- Стенд A (ETF 2004–2017) не содержит survivorship bias, но не покрывает последние годы; стенд B (акции 2018–2026) — только выжившие компании.
- 20 дней — горизонт IC; реальная торговля по сигналу H1/H2/H3 может давать другой оборот и проскальзывание.
- Издержки 10 б.п. — консервативная оценка для ETF, но для мелких бумаг стенда B может быть оптимистичной.
- DSR — не гарантия, а поправка на множественные испытания при заявленном числе конфигураций.

## Конфигурация прогона

```yaml
panel: 993 бумаг
pit_snapshots: 2720
macro: GSPC,IXIC,RUT,TNX,TYX,VIX
```
