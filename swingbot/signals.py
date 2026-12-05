"""Сигналы H1–H5. Все — только из прошлых данных (no look-ahead)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

MIN_XS_ASSETS = 3


def xs_rank(s: pd.Series) -> pd.Series:
    """Кросс-секционный перцентильный ранг в [-1, 1]."""
    n = int(s.notna().sum())
    if n <= 1:
        return s.where(s.isna(), 0.0)
    ranked = s.rank(method="average")
    return 2.0 * (ranked - 1.0) / (n - 1.0) - 1.0


def _xs_apply(frame: pd.DataFrame, min_assets: int = MIN_XS_ASSETS) -> pd.DataFrame:
    enough = frame.notna().sum(axis=1) >= min_assets
    ranked = frame.apply(xs_rank, axis=1)
    return ranked.where(enough, np.nan)


def h1_trend_gate(panel: pd.DataFrame, window: int = 200) -> pd.DataFrame:
    """1, если close > MA(window) на предыдущем баре; иначе 0. NaN в прогреве."""
    ma = panel.rolling(window, min_periods=window).mean().shift(1)
    gate = (panel > ma).astype(float)
    return gate.where(ma.notna())


def h2_xs_momentum(panel: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """12-1 momentum: доходность от t-lookback до t-skip, кросс-секционный ранг."""
    mom = panel.shift(skip) / panel.shift(lookback) - 1.0
    return _xs_apply(mom)


def h3_low_vol(panel: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Обратная волатильность: высокий скор = низкая волатильность."""
    rets = panel.pct_change()
    vol = rets.rolling(window, min_periods=window).std(ddof=1)
    inv = -vol
    return _xs_apply(inv)


def h4_reversal(panel: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Краткосрочный возврат: высокий скор у сильнее упавших за window дней."""
    ret = -(panel / panel.shift(window) - 1.0)
    return _xs_apply(ret)


def h5_combo(signals: list[pd.DataFrame]) -> pd.DataFrame:
    """Среднее по гипотезам с NaN-устойчивостью (nanmean по оси стратегий)."""
    stack = np.stack([s.to_numpy(dtype=float) for s in signals])
    all_nan = np.all(np.isnan(stack), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        combined = np.nanmean(stack, axis=0)
    combined[all_nan] = np.nan
    return pd.DataFrame(combined, index=signals[0].index, columns=signals[0].columns)
