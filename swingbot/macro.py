"""Макро-контекст: VIX и ставки, режимы без look-ahead."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MACRO_FILES = {"VIX": "VIX.csv", "TNX": "TNX.csv", "TYX": "TYX.csv",
               "GSPC": "GSPC.csv", "RUT": "RUT.csv", "IXIC": "IXIC.csv"}


def _read_close(path: Path) -> pd.Series | None:
    try:
        raw = pd.read_csv(path)
    except Exception:
        return None
    lower = {str(c).strip().lower(): c for c in raw.columns}
    if "date" not in lower or "close" not in lower:
        return None
    s = pd.Series(
        pd.to_numeric(raw[lower["close"]], errors="coerce").to_numpy(),
        index=pd.to_datetime(raw[lower["date"]], errors="coerce"),
    ).dropna()
    return s.sort_index()


def load_macro(directory: str | Path) -> dict[str, pd.Series]:
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Нет папки с макро-данными: {directory}")
    out: dict[str, pd.Series] = {}
    for name, filename in MACRO_FILES.items():
        path = directory / filename
        if path.exists():
            series = _read_close(path)
            if series is not None and len(series):
                out[name] = series
    return out


def shift_safe(series: pd.Series, lag: int = 1) -> pd.Series:
    """Сдвинуть на lag дней: значение на t — это факт из прошлого."""
    return series.shift(lag)


def risk_on_regime(vix: pd.Series, window: int = 60) -> pd.Series:
    """1 — VIX ниже своей скользящей медианы (risk-on), 0 — выше. NaN в прогреве."""
    past = shift_safe(vix, 1)
    median = past.rolling(window, min_periods=window).median()
    regime = (past < median).astype(float)
    return regime.where(median.notna())


def rate_regime(tyx: pd.Series, window: int = 20) -> pd.Series:
    """1 — доходность снижается за window дней (благоприятно), 0 — растёт."""
    past = shift_safe(tyx, 1)
    change = past - past.shift(window)
    regime = (change < 0).astype(float)
    return regime.where(change.notna())


def align_to(series: pd.Series | None, index: pd.DatetimeIndex) -> pd.Series:
    """Выровнять режим по датам панели, без forward-fill из будущего."""
    if series is None or series.empty:
        return pd.Series(np.nan, index=index)
    return series.reindex(index).ffill()
