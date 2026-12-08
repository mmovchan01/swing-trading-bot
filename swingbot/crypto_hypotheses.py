"""Шесть тайминг-гипотез для одного актива (BTC).

Каждая функция принимает OHLC-панель с DatetimeIndex, возвращает
``pd.Series`` позиций в диапазоне [-1, +1]:

    +1 — лонг на весь капитал
     0 — кэш
    -1 — шорт на весь капитал (без плеча)

**Правило отсутствия look-ahead:** позиция на баре ``t`` считается только
по данным до ``t`` включительно. Все окна сдвигаются через ``shift(1)``
там, где сигнал строится на закрытии, потому что исполнение происходит по
открытию следующего бара (см. ``crypto_search.py``).

Гипотезы C5 и C6 — контрольные (контр-тренд и риск-режим). Если они бьют
трендовые, значит трендовый эдж — иллюзия.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["HYPOTHESES", "HYPOTHESIS_LABELS"]


def _positions(signal: pd.Series, index: pd.Index) -> pd.Series:
    """Привести сигнал к позициям [-1, 1] без NaN."""
    return signal.reindex(index).fillna(0.0).clip(-1.0, 1.0)


def h1_sma200(prices: pd.DataFrame, window: int = 200) -> pd.Series:
    """C1: close > SMA(window) -> лонг, иначе кэш.

    Самая простая time-series momentum гипотеза. Служит базой: если она не
    работает, более сложные трендовые варианты почти наверняка тоже.
    """
    close = prices["close"]
    sma = close.rolling(window, min_periods=window).mean()
    sig = (close > sma).astype(float)
    return _positions(sig, prices.index)


def h2_sma_cross(
    prices: pd.DataFrame, fast: int = 50, slow: int = 200
) -> pd.Series:
    """C2: SMA(fast) > SMA(slow) -> лонг, иначе шорт (golden/death cross)."""
    close = prices["close"]
    f = close.rolling(fast, min_periods=fast).mean()
    s = close.rolling(slow, min_periods=slow).mean()
    valid = f.notna() & s.notna()
    sig = pd.Series(np.nan, index=prices.index)
    sig[valid] = np.where(f[valid] > s[valid], 1.0, -1.0)
    return _positions(sig, prices.index)


def h3_momentum(
    prices: pd.DataFrame, lookback: int = 90, skip: int = 7
) -> pd.Series:
    """C3: знак доходности за lookback дней, пропуская последние skip.

    Пропуск последних дней убирает краткосрочный возврат к среднему, который
    хорошо документирован. Без skip momentum и mean-reversion смешиваются.
    """
    close = prices["close"]
    past = close.shift(skip)
    ret = past / past.shift(lookback) - 1.0
    return _positions(np.sign(ret), prices.index)


def h4_donchian(
    prices: pd.DataFrame, entry: int = 55, exit_: int = 20
) -> pd.Series:
    """C4: пробой канала Дончиана с выходом по короткому каналу.

    Лонг при пробое верхней границы ``entry``-дневного канала, выход при
    пробое нижней границы ``exit_``-дневного. Зеркально для шорта.
    Использует high/low, а не только close — это единственная гипотеза,
    где внутридневной диапазон несёт информацию.
    """
    high = prices["high"]
    low = prices["low"]
    close = prices["close"]

    upper = high.rolling(entry, min_periods=entry).max().shift(1)
    lower = low.rolling(entry, min_periods=entry).min().shift(1)
    exit_upper = high.rolling(exit_, min_periods=exit_).max().shift(1)
    exit_lower = low.rolling(exit_, min_periods=exit_).min().shift(1)

    pos = np.zeros(len(prices))
    state = 0.0
    c = close.to_numpy()
    u, lo = upper.to_numpy(), lower.to_numpy()
    xu, xl = exit_upper.to_numpy(), exit_lower.to_numpy()

    for i in range(len(prices)):
        if not np.isnan(u[i]) and not np.isnan(xl[i]):
            if state == 0.0:
                if c[i] > u[i]:
                    state = 1.0
                elif c[i] < lo[i]:
                    state = -1.0
            elif state > 0.0 and c[i] < xl[i]:
                state = 0.0
            elif state < 0.0 and c[i] > xu[i]:
                state = 0.0
        pos[i] = state
    return pd.Series(pos, index=prices.index)


def h5_zscore(
    prices: pd.DataFrame, window: int = 20, threshold: float = 1.0
) -> pd.Series:
    """C5 (контроль): z-score цены от SMA(window) — возврат к среднему.

    Цена выше SMA на threshold сигм -> шорт, ниже -> лонг. Если эта
    гипотеза выигрывает у C1/C2/C4, трендовый эдж отсутствует.
    """
    close = prices["close"]
    sma = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std(ddof=1)
    z = (close - sma) / std.replace(0.0, np.nan)

    sig = pd.Series(0.0, index=prices.index)
    sig[z > threshold] = -1.0
    sig[z < -threshold] = 1.0
    return _positions(sig, prices.index)


def h6_vol_regime(
    prices: pd.DataFrame, window: int = 30, lookback: int = 365
) -> pd.Series:
    """C6 (контроль): low-vol -> лонг, high-vol -> кэш.

    Волатильность на окне ``window`` сравнивается с её медианой за
    ``lookback``. Это не альфа, а risk-management: гипотеза проверяет,
    можно ли улучшить buy & hold просто фильтром по волатильности.
    """
    close = prices["close"]
    ret = close.pct_change()
    vol = ret.rolling(window, min_periods=window).std(ddof=1)
    med = vol.rolling(lookback, min_periods=window).median()
    sig = (vol < med).astype(float)
    sig[vol.isna() | med.isna()] = np.nan
    return _positions(sig, prices.index)


HYPOTHESES = {
    "C1": h1_sma200,
    "C2": h2_sma_cross,
    "C3": h3_momentum,
    "C4": h4_donchian,
    "C5": h5_zscore,
    "C6": h6_vol_regime,
}

HYPOTHESIS_LABELS = {
    "C1": "SMA200: close > SMA200 → лонг, иначе кэш",
    "C2": "SMA cross: SMA50 > SMA200 → лонг, иначе шорт",
    "C3": "Momentum 90→7: знак доходности",
    "C4": "Дончиан 55/20: пробой канала",
    "C5": "Z-score от SMA20 (контр-тренд, контроль)",
    "C6": "Волатильностный режим (риск-контроль)",
}
