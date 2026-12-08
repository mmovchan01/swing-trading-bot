"""Источники данных: stooq (без ключа), синтетика и локальный кэш.

Финальный прогон пользователь делает локально:
    python -m swingbot.cli run --provider stooq --tickers SPY,QQQ,... --out reports/etf
Песочница Arena не имеет доступа к stooq/yahoo, поэтому кэш и синтетика
позволяют проверить весь пайплайн офлайн.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

STOOQ_URL = "https://stooq.com/q/d/l/?s={ticker}.us&i=d"

DEFAULT_TICKERS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "EEM", "EFA", "XLF"]


def make_synthetic(
    tickers: list[str] | None = None,
    start: str = "2015-01-02",
    years: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Детерминированная OHLCV-панель для офлайн-проверки пайплайна."""
    tickers = tickers or DEFAULT_TICKERS
    dates = pd.bdate_range(start, periods=years * 252)
    rng = np.random.default_rng(seed)
    frames = []
    for i, ticker in enumerate(tickers):
        n = len(dates)
        drift = rng.normal(0.0002, 0.0001)
        vol = 0.008 + 0.003 * (i % 4)
        rets = rng.normal(drift, vol, n)
        close = 100.0 * np.cumprod(1.0 + rets)
        open_ = close * (1.0 + rng.normal(0, 0.0015, n))
        high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.004, n)))
        low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.004, n)))
        volume = rng.integers(2_000_000, 12_000_000, n).astype(float)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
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


def parse_stooq_csv(text: str, ticker: str) -> pd.DataFrame:
    """Разобрать CSV stooq в контрактный long-формат."""
    if not text or "Date" not in text.splitlines()[0]:
        raise ValueError(f"{ticker}: stooq вернул не CSV (нет заголовка Date)")
    raw = pd.read_csv(io.StringIO(text))
    expected = {"Date", "Open", "High", "Low", "Close", "Volume"}
    if not expected <= set(raw.columns):
        raise ValueError(f"{ticker}: неожиданные колонки stooq: {list(raw.columns)}")
    df = raw.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    df.insert(1, "ticker", ticker.upper())
    return df[["date", "ticker", "open", "high", "low", "close", "volume"]]


def load_cached(cache_dir: Path, ticker: str) -> pd.DataFrame | None:
    path = Path(cache_dir) / f"{ticker.upper()}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "ticker" not in df.columns:
        df.insert(1, "ticker", ticker.upper())
    df["date"] = pd.to_datetime(df["date"])
    return df


def _fetch_one(ticker: str, timeout: float = 15.0) -> pd.DataFrame:
    from urllib.request import Request, urlopen

    url = STOOQ_URL.format(ticker=ticker.lower())
    req = Request(url, headers={"User-Agent": "swingbot/0.1"})
    with urlopen(req, timeout=timeout) as response:  # noqa: S310
        text = response.read().decode("utf-8", errors="replace")
    return parse_stooq_csv(text, ticker)


def fetch_stooq(
    tickers: list[str] | None = None,
    cache_dir: Path = Path("data/raw"),
    refresh: bool = False,
) -> pd.DataFrame:
    tickers = tickers or DEFAULT_TICKERS
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames, skipped = [], []
    for ticker in tickers:
        if not refresh:
            cached = load_cached(cache_dir, ticker)
            if cached is not None and not cached.empty:
                frames.append(cached)
                continue
        try:
            df = _fetch_one(ticker)
            df.to_csv(cache_dir / f"{ticker.upper()}.csv", index=False)
            frames.append(df)
        except Exception as exc:  # noqa: BLE001 - источник недоступен — это ожидаемо
            skipped.append(f"{ticker}: {exc}")
    if not frames:
        raise RuntimeError(
            "Не удалось загрузить ни один тикер. Проверьте сеть/прокси. "
            "Ошибки: " + "; ".join(skipped)
        )
    if skipped:
        print("Пропущены тикеры:", "; ".join(skipped))
    return pd.concat(frames, ignore_index=True)
