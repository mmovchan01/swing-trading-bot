"""Point-in-time признаки по контракту спеки.

Ни один признак не использует данные после даты наблюдения: исполнение
происходит на следующем баре, поэтому look-ahead отсутствует.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1d",
    "mom_5",
    "mom_10",
    "mom_20",
    "mom_60",
    "rev_1d",
    "vol_20",
    "atr_pct",
    "rsi_14",
    "ma_gap_20",
    "trend_200",
    "volume_z_20",
    "xrank_mom_20",
    "xrank_mom_60",
]

_ANNUAL = np.sqrt(252)


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0)).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    rsi = rsi.mask(both_zero, 50.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    return rsi / 100.0


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def _rank_pct(s: pd.Series) -> pd.Series:
    n = int(s.notna().sum())
    if n <= 1:
        return s.where(s.isna(), 0.5)
    return (s.rank(method="average") - 1.0) / (n - 1.0)


def _ticker_features(group: pd.DataFrame) -> pd.DataFrame:
    close, high, low, volume = group["close"], group["high"], group["low"], group["volume"]
    out = group.copy()

    out["ret_1d"] = close.pct_change()
    for n in (5, 10, 20, 60):
        out[f"mom_{n}"] = close / close.shift(n) - 1.0
    out["rev_1d"] = -out["ret_1d"]

    ret = out["ret_1d"]
    out["vol_20"] = ret.rolling(20, min_periods=20).std(ddof=1) * _ANNUAL

    atr_14 = atr(high, low, close)
    out["atr_pct"] = atr_14 / close
    out["atr"] = atr_14

    out["rsi_14"] = _rsi(close)

    ma20 = close.rolling(20, min_periods=20).mean()
    out["ma_gap_20"] = close / ma20 - 1.0

    ma200 = close.rolling(200, min_periods=200).mean().shift(1)
    trend = (close > ma200).astype(float)
    out["trend_200"] = trend.where(ma200.notna())

    vma = volume.rolling(20, min_periods=20).mean()
    vstd = volume.rolling(20, min_periods=20).std(ddof=1)
    z = (volume - vma) / vstd.replace(0.0, np.nan)
    out["volume_z_20"] = z.fillna(0.0)

    return out


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Признаки по тикерам + кросс-секционные ранги по датам."""
    required = {"date", "ticker", "open", "high", "low", "close", "volume"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"Нет колонок: {sorted(missing)}")

    panel = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    parts = [_ticker_features(group) for _, group in panel.groupby("ticker", sort=True)]
    panel = pd.concat(parts, ignore_index=True)

    for base in ("mom_20", "mom_60"):
        target = f"xrank_{base}"
        panel[target] = panel.groupby("date", sort=False)[base].transform(_rank_pct)

    return panel.sort_values(["ticker", "date"]).reset_index(drop=True)
