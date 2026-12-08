"""Классификация ETF: обычные vs плечевые/инверсные.

Плечевые ETF (2x, 3x, inverse) ежедневно ребалансируются, поэтому их
долгосрочный путь — это ставка на волатильность, а не на актив. Шорт 3x-ETF
в трендовом рынке даёт огромный «edge» математически, но это не свинг-трейдинг,
и в реальности такие позиции требуют маржи и переживают непредсказуемые
гэпы. Поэтому они исключаются из основного стенда и проверяются отдельно.
"""

from __future__ import annotations

import re
from pathlib import Path

# Явный список: плечевые (2x/3x) и инверсные (1x/2x/3x) фонды,
# присутствующие в публичном ETF-датасете 2000–2017.
LEVERED_OR_INVERSE = frozenset(
    """
    BCD BIB CURE DRIP DWT EUO FAS JNUG MIDU NUGT QLD RETL RXL SH SOXL SPXL
    SVXY TAPR TECL TMF TQQQ UCC UCO UDOW UPRO URTY USLV UVXY XIV XIVH YCL ZIV
    """.split()
)

# характерные суффиксы имени в метаданных не всегда доступны, поэтому
# дополнительно отсекаем по известным семействам префиксов
_FAMILY_PREFIXES = (
    "SPX", "SQQ", "TQQ", "SOX", "TEC", "FAS", "FAZ", "LAB", "TNA", "TZA",
    "UPRO", "UDOW", "TMF", "TMV", "UGL", "TMF", "JNU", "NUG", "DUS", "USL",
)


def is_levered(ticker: str) -> bool:
    t = ticker.upper().strip()
    if t in LEVERED_OR_INVERSE:
        return True
    return any(t.startswith(pref) and len(t) <= 6 for pref in _FAMILY_PREFIXES)


def split_universe(tickers: list[str]) -> tuple[list[str], list[str]]:
    """Разделить тикеры на (обычные, плечевые/инверсные)."""
    plain, levered = [], []
    for t in tickers:
        (levered if is_levered(t) else plain).append(t)
    return sorted(plain), sorted(levered)


def filter_panel(panel, keep_levered: bool = False):
    """Оставить в панели только нужный класс ETF."""
    import pandas as pd

    plain, levered = split_universe(list(panel.columns))
    return panel[plain if not keep_levered else (plain + levered)]


def classify_frame(directory: str | Path) -> pd.DataFrame:
    """Короткая таблица: тикер → класс (для отчёта)."""
    import pandas as pd

    names = [p.stem.upper() for p in Path(directory).glob("*.csv")]
    rows = [{"ticker": t, "class": "levered/inverse" if is_levered(t) else "plain"}
            for t in sorted(names)]
    return pd.DataFrame(rows)
