"""Загрузка и валидация крипто-данных.

Крипта торгуется 365 дней в году, поэтому в метриках нужен
``periods_per_year=365``. Здесь — только данные и их качество.
"""

from __future__ import annotations

import pathlib

import pandas as pd

CRYPTO_PERIODS_PER_YEAR = 365

_COLMAP = {
    "date": "date",
    "open_usd": "open",
    "high_usd": "high",
    "low_usd": "low",
    "close_usd": "close",
}


def load_btc_daily(path: str | pathlib.Path) -> pd.DataFrame:
    """Прочитать CSV с BTC-дневками и вернуть чистый OHLC с DatetimeIndex.

    Делает:
      - переименование ``*_usd`` -> голые имена;
      - сортировку по дате (источник может отдавать в любом порядке);
      - отбрасывание дублей дат (оставляем первое вхождение после сортировки);
      - отбрасывание строк с ``close <= 0`` и ``high < low`` и NaN в OHLC.

    Ничего не интерполирует: пропуски остаются пропусками, их видно
    в :func:`annotate_quality`. Скрывать дыры в данных нельзя — это тот же
    класс ошибки, что survivorship bias.
    """
    df = pd.read_csv(path)
    df = df.rename(columns=_COLMAP)
    missing = {"date", "open", "high", "low", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"в файле нет колонок: {sorted(missing)}")

    df = df[["date", "open", "high", "low", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])

    df = df.sort_values("date")
    df = df.drop_duplicates(subset="date", keep="first")

    df = df[df["close"] > 0]
    df = df[df["high"] >= df["low"]]
    df = df[df["low"] > 0]

    return df.set_index("date")[["open", "high", "low", "close"]].astype(float)


def annotate_quality(df: pd.DataFrame) -> dict:
    """Сводка качества ряда: пропуски, разрывы, экстремумы.

    ``max_gap_days`` — самый длинный календарный разрыв между соседними
    наблюдениями. ``missing_days`` — сколько календарных дней отсутствует
    внутри диапазона.
    """
    if df.empty:
        return {"rows": 0, "max_gap_days": 0, "missing_days": 0}

    idx = pd.DatetimeIndex(df.index)
    gaps = idx.to_series().diff().dt.days
    span_days = int((idx.max() - idx.min()).days)
    expected = span_days + 1
    r = df["close"].pct_change()

    return {
        "rows": int(len(df)),
        "start": idx.min().date().isoformat(),
        "end": idx.max().date().isoformat(),
        "span_days": span_days,
        "missing_days": int(expected - len(df)),
        "max_gap_days": int(gaps.max()) if gaps.notna().any() else 0,
        "n_extreme_moves": int((r.abs() > 0.30).sum()),
        "max_gain": float(r.max()) if r.notna().any() else 0.0,
        "max_loss": float(r.min()) if r.notna().any() else 0.0,
        "duplicate_dates": int(idx.duplicated().sum()),
        "non_positive_close": int((df["close"] <= 0).sum()),
        "high_below_low": int((df["high"] < df["low"]).sum()),
    }
