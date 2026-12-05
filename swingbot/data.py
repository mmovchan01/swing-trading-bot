"""Загрузка и валидация OHLCV по контракту спеки (раздел «Данные»)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]
MIN_HISTORY_DAYS = 250
_DATE_KEYS = ("date", "datetime", "timestamp", "time")


class DataQualityError(ValueError):
    """Данные не проходят контракт: понятное сообщение обязательно."""


def _normalize(raw: pd.DataFrame, ticker: str, source: str,
               on_invalid: str = "raise", stats: dict | None = None) -> pd.DataFrame:
    df = raw.copy()
    lower = {str(c).strip().lower(): c for c in df.columns}

    date_col = next((lower[k] for k in _DATE_KEYS if k in lower), None)
    if date_col is None:
        raise DataQualityError(f"{source}: нет колонки date")
    df = df.rename(columns={date_col: "date"})

    for column in REQUIRED_COLUMNS:
        if column not in lower:
            raise DataQualityError(f"{source}: нет обязательной колонки {column}")
        df = df.rename(columns={lower[column]: column})

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    if df["date"].isna().any():
        raise DataQualityError(f"{source}: есть строки с некорректной датой")

    df[REQUIRED_COLUMNS] = df[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    df.insert(0, "ticker", ticker)

    if df[REQUIRED_COLUMNS].isna().any().any():
        raise DataQualityError(f"{source}: есть пропуски или нечисла в OHLCV")
    if (df["close"] <= 0).any():
        raise DataQualityError(f"{source}: close должен быть > 0")
    bad_high = df["high"] < df[["open", "close"]].max(axis=1) - 1e-9
    bad_low = df["low"] > df[["open", "close"]].min(axis=1) + 1e-9
    bad = bad_high | bad_low
    if bad.any():
        if on_invalid != "drop":
            raise DataQualityError(f"{source}: high < max(open, close) или low > min(open, close)")
        df = df[~bad].reset_index(drop=True)
        if stats is not None:
            stats.setdefault("dropped_rows", []).append((source, int(bad.sum()), len(bad)))
    if (df["volume"] < 0).any():
        raise DataQualityError(f"{source}: volume не может быть отрицательным")
    return df


def _load_file(path: Path, on_invalid: str, stats: dict) -> pd.DataFrame:
    raw = pd.read_csv(path)
    lower = {str(c).strip().lower(): c for c in raw.columns}
    if "ticker" in lower:
        frames = []
        for ticker, chunk in raw.groupby(lower["ticker"]):
            frames.append(_normalize(chunk.drop(columns=[lower["ticker"]]),
                                     str(ticker).upper(), path.name, on_invalid, stats))
        return pd.concat(frames, ignore_index=True)
    # широкий формат: тикер из имени файла
    return _normalize(raw, path.stem.upper(), path.name, on_invalid, stats)


def load_prices(
    path: str | Path,
    on_invalid: str = "raise",
    max_bad_fraction: float = 0.005,
) -> pd.DataFrame:
    """Прочитать панель из папки с CSV (long или широкий формат).

    on_invalid="raise" — строго по контракту (по умолчанию).
    on_invalid="drop" — выбросить строки, ломающие OHLC-инварианты, но только
    если их доля у тикера не больше max_bad_fraction (иначе ошибка).
    Возвращает длинную таблицу, отсортированную по (ticker, date).
    """
    directory = Path(path)
    if not directory.exists() or not directory.is_dir():
        raise DataQualityError(f"Нет папки с данными: {directory}")
    files = sorted(directory.rglob("*.csv"))
    if not files:
        raise DataQualityError(f"В папке нет CSV: {directory}")

    if on_invalid not in ("raise", "drop"):
        raise ValueError("on_invalid должен быть 'raise' или 'drop'")
    stats: dict = {}
    panel = pd.concat([_load_file(f, on_invalid, stats) for f in files], ignore_index=True)

    for source, dropped, total in stats.get("dropped_rows", []):
        if dropped / max(total, 1) > max_bad_fraction:
            raise DataQualityError(
                f"{source}: битых OHLC-строк {dropped} из {total} — больше допустимой "
                f"доли {max_bad_fraction:.1%}"
            )
        print(f"{source}: пропущено {dropped} битых OHLC-строк из {total}")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

    dup_mask = panel.duplicated(subset=["date", "ticker"])
    if dup_mask.any():
        raise DataQualityError(
            f"Есть дубликаты (date, ticker): строк {int(dup_mask.sum())}"
        )

    for ticker, chunk in panel.groupby("ticker"):
        if chunk["date"].nunique() < MIN_HISTORY_DAYS:
            raise DataQualityError(
                f"{ticker}: история короче {MIN_HISTORY_DAYS} торговых дней "
                f"({chunk['date'].nunique()}), недостаточно для прогрева"
            )
    return panel
