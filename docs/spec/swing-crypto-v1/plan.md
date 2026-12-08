# План реализации swing-crypto-v1

Ссылка на спеку: [`spec.md`](spec.md)

## Статус

| # | Шаг | Статус |
| --- | --- | --- |
| 1 | Параметр `periods_per_year` в метриках | ✅ |
| 2 | Загрузчик BTC + валидация | ✅ |
| 3 | Тесты (сначала красные) | ✅ 26 новых |
| 4 | 6 гипотез + бэктест | ✅ |
| 5 | 3 стенда + buy & hold | ✅ |
| 6 | Отчёт | ✅ |

## Детали

### 1. `periods_per_year`

`swingbot/metrics.py`: все функции получают `periods_per_year: int = 252`.
`swingbot/features.py`: `_ANNUAL` — параметризовать, `build_signals(prices, periods_per_year=252)`.
`swingbot/evaluate.py:64` — то же.

Обратная совместимость: дефолт 252, 167 тестов должны остаться зелёными без правок.

### 2. Загрузчик

`swingbot/crypto_data.py`:
- `load_btc_daily(path)` → `DataFrame[open, high, low, close]` с DatetimeIndex
- валидация: сортировка, дубликаты, разрывы, `high < low`, `close <= 0`
- `annotate_quality(df)` → dict с метриками качества

### 3. Тесты

Сначала красные:
- `test_metrics_periods_per_year`: Sharpe на одном ряду с 252 и 365 отличается в `sqrt(365/252)`;
- `test_load_btc_daily` на синтетике: сортирует, отбрасывает дубликаты;
- `test_btc_quality_rejects_bad_rows`;
- `test_but_hold_benchmark`: на монотонном росте доходность = рост.

### 4. Гипотезы

`swingbot/crypto_hypotheses.py`, каждая — функция `positions(prices, **params) -> Series[-1..1]`:
C1 SMA(200), C2 двойное SMA, C3 momentum 90→7, C4 Дончиан 20/55,
C5 z-score от SMA(20), C6 волатильностный режим.

### 5. Стенды и отчёт

`swingbot/crypto_search.py` — прогон, `reports/edge-search-crypto/`.

## Риски

- **Слишком мало данных для 3 стендов.** 2010–2016 обучение это всего
  ~2 400 дней, но для трендовых гипотез достаточно.
- **365 vs 252.** Если забыть, Sharpe занизится на 17% — и мы можем
  отбросить работающую гипотезу. Тест это ловит.
- **Выживший актив.** Дисклеймер обязателен; подпериодный разбор обязателен.

## Базги, найденные в процессе

| # | Баг | Симптом | Фикс |
| --- | --- | --- | --- |
| 1 | Двойной сдвиг позиции в `backtest_positions` | C1 Sharpe +1.81, C5 −6.97 | сдвигать только доходность |
| 2 | P&L на `open[t-1]→open[t]` (до сигнала) | C5 всё ещё −6.3, «прогноз прошлого» | `open[t+1]→open[t+2]` |

Оба закрыты тестами: `test_pnl_starts_after_signal`,
`test_always_long_equals_buy_and_hold`.

## Итог

0/18 PASS. 193 теста зелёные.
