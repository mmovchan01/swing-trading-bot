"""Point-in-time универсум: состав S&P 500 на каждую дату без survivorship.

Ключевое правило: на дату t торгуем только теми тикерами, которые:
1) были в индексе по PIT-составу на t (или в последний известный день до t);
2) имеют цену на t (иначе бумага выпадает из кросс-секции).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_components(path: str | Path) -> pd.DataFrame:
    """Загрузить PIT-состав: колонки date, tickers (строка через запятую)."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"], keep="last")
    return df.sort_values("date").reset_index(drop=True)


def _snapshot_index(comp: pd.DataFrame) -> tuple[pd.DatetimeIndex, list[set[str]]]:
    dates = pd.DatetimeIndex(comp["date"])
    members = [set(t for t in str(row).split(",") if t.strip()) for row in comp["tickers"]]
    return dates, members


def members_on(comp: pd.DataFrame, date: str | pd.Timestamp) -> set[str]:
    """Состав индекса на дату (последний известный снимок ≤ date)."""
    dates, members = _snapshot_index(comp)
    ts = pd.Timestamp(date)
    pos = dates.searchsorted(ts, side="right") - 1
    if pos < 0:
        return set()
    return set(members[pos])


def masked_panel(panel: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """Оставить только PIT-членов индекса на каждую дату; NaN — вне индекса."""
    dates, members = _snapshot_index(comp)
    if len(dates) == 0:
        return panel.iloc[0:0]

    tickers = list(panel.columns)
    ticker_idx = {t: i for i, t in enumerate(tickers)}
    mask = np.zeros(panel.shape, dtype=bool)
    panel_dates = panel.index

    for i, day in enumerate(panel_dates):
        pos = dates.searchsorted(day, side="right") - 1
        if pos < 0:
            continue
        for ticker in members[pos]:
            j = ticker_idx.get(ticker)
            if j is not None:
                mask[i, j] = True

    out = panel.where(mask)
    keep = [t for t in tickers if mask[:, ticker_idx[t]].any()]
    return out[keep]


def pit_coverage(panel: pd.DataFrame, comp: pd.DataFrame) -> float:
    """Доля членов индекса, для которых есть цена (0..1)."""
    dates, members = _snapshot_index(comp)
    if len(dates) == 0 or panel.empty:
        return 0.0
    have = set(panel.columns)
    hits, total = 0, 0
    for day in panel.index:
        pos = dates.searchsorted(day, side="right") - 1
        if pos < 0:
            continue
        snap = members[pos]
        total += len(snap)
        hits += len(snap & have)
    return hits / total if total else 0.0
