"""Загрузка стендов исследования: wide-панели цен и фильтр выбросов."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_OUTLIER_LIMIT = 0.5


def _read_one(path: Path) -> pd.Series | None:
    try:
        raw = pd.read_csv(path)
    except Exception:
        return None
    lower = {str(c).strip().lower(): c for c in raw.columns}
    if "date" in lower and "close" in lower:
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(raw[lower["date"]], errors="coerce"),
                "close": pd.to_numeric(raw[lower["close"]], errors="coerce"),
            }
        )
    else:
        # формат без заголовка: YYYY-MM-DD,O,H,L,C,V
        df = pd.read_csv(path, header=None, usecols=[0, 4], names=["date", "close"])
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    df = df.drop_duplicates(subset=["date"], keep="last")
    # ВАЖНО: часть датасетов (QSTK) хранит строки в обратном порядке.
    # Приводим к хронологическому порядку до любых расчётов доходностей.
    df = df.sort_values("date").set_index("date")["close"]
    df = df[df > 0]
    # Защита от сплит-скачков внутри серии: |r| > 50% -> NaN (desplit).
    return df if len(df) > 1 else None


def desplit_panel(panel: pd.DataFrame, limit: float = 0.5) -> pd.DataFrame:
    """Заменить цены на сплит-событиях NaN (|r| > limit).

    Реверс-сплит 1:1000 выглядит как +3778% «доходности» и ломает и сигналы,
    и P&L. Такие переходы — не доходность, а корпоративное действие.
    """
    out = panel.copy()
    rets = panel.pct_change()
    bad = rets.abs() > limit
    if bad.any().any():
        mask = bad.to_numpy()
        arr = out.to_numpy(copy=True)
        arr[mask] = np.nan
        out = pd.DataFrame(arr, index=out.index, columns=out.columns)
    return out


def load_wide(directory: str | Path, min_days: int = 200) -> pd.DataFrame:
    """Собрать панель close по всем CSV в папке.

    Тикеры короче min_days отбрасываются. NaN остаются там, где бумага ещё не
    торговалась / уже ликвидирована (важно для стенда с делистингами).
    """
    directory = Path(directory)
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise ValueError(f"Нет CSV в {directory}")

    series = {}
    for path in files:
        s = _read_one(path)
        if s is None or len(s) < min_days:
            continue
        series[path.stem.upper()] = s
    if not series:
        raise ValueError(f"Нет валидных рядов в {directory} (min_days={min_days})")

    panel = pd.DataFrame(series).sort_index()
    return desplit_panel(panel)


def clip_returns(returns: pd.Series, limit: float = _OUTLIER_LIMIT) -> pd.Series:
    """Пометить выбросы NaN: |r| > limit (обратные сплиты, битые котировки)."""
    return returns.where(returns.abs() <= limit)


def log_returns(panel: pd.DataFrame) -> pd.DataFrame:
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(panel / panel.shift(1))
    return clip_returns(r)


def forward_returns(panel: pd.DataFrame, horizon: int = 20) -> pd.DataFrame:
    """Доходность вперёд на horizon торговых дней (цель для IC)."""
    fwd = panel.shift(-horizon) / panel - 1.0
    return fwd.where(fwd.abs() <= _OUTLIER_LIMIT)
