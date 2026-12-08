#!/usr/bin/env python3
"""Скачать BTC-дневки для крипто-исследования.

Источник: ``Maketocom/bitcoin-historical-returns`` (MIT). Реальные OHLC,
не Git LFS: файл отдаётся через contents API с ``Accept: application/vnd.github.raw``.

Песочница Arena выпускает трафик только на github.com / api.github.com /
PyPI / npm, поэтому криптобиржи (Binance, Bybit, CoinGecko) недоступны.
Этот источник выбран именно потому, что он живёт на GitHub.

Запуск::

    .venv/bin/python scripts/fetch_crypto.py
"""
from __future__ import annotations

import pathlib
from urllib.request import Request, urlopen

REPO = "Maketocom/bitcoin-historical-returns"
PATH = "bitcoin_daily_prices.csv"
OUT = pathlib.Path("data/crypto/bitcoin_daily_prices.csv")
MIN_ROWS = 5000  # меньше — значит скачали LFS-указатель или ошибку


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size > 100_000:
        rows = sum(1 for _ in OUT.open(encoding="utf-8"))
        print(f"уже есть: {OUT} ({rows} строк)")
        return 0

    url = f"https://api.github.com/repos/{REPO}/contents/{PATH}"
    req = Request(url, headers={"Accept": "application/vnd.github.raw", "User-Agent": "swingbot"})
    with urlopen(req, timeout=60) as r:
        data = r.read()

    text = data.decode("utf-8", "replace")
    if "git-lfs.github.com" in text[:200]:
        raise SystemExit("источник перешёл на Git LFS — нужен другой источник или LFS-клиент")

    OUT.write_bytes(data)
    rows = sum(1 for _ in OUT.open(encoding="utf-8"))
    if rows < MIN_ROWS:
        raise SystemExit(f"подозрительно мало строк: {rows} (ожидалось >{MIN_ROWS})")
    print(f"скачано: {OUT} ({rows} строк, {len(data) / 1e3:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
