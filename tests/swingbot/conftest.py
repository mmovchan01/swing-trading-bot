"""Общие фикстуры тестов. Ожидания заданы спецификацией, не реализацией."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


UNIVERSE = ["SPY", "QQQ", "IWM", "TLT", "GLD", "EEM", "EFA", "XLF"]


@pytest.fixture(scope="session")
def business_days() -> pd.DatetimeIndex:
    return pd.bdate_range("2021-01-04", "2022-12-30")


@pytest.fixture()
def synthetic_prices(business_days) -> pd.DataFrame:
    """Фиксированная псевдослучайная OHLCV-панель, seed=7."""
    rng = np.random.default_rng(7)
    frames = []
    for i, ticker in enumerate(UNIVERSE):
        n = len(business_days)
        rets = rng.normal(0.0003 * (i % 3), 0.01 + 0.002 * i, n)
        close = 100 * np.cumprod(1 + rets)
        open_ = close * (1 + rng.normal(0, 0.001, n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
        volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
        frames.append(
            pd.DataFrame(
                {
                    "date": business_days,
                    "ticker": ticker,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
