"""Разметка triple-barrier по спеке.

Вход — close_t. Барьеры — ±k·ATR14(t), вертикальный — horizon торговых дней.
Если оба барьера задеты в один день — консервативно считаем убыток.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_PT = 1.0
LABEL_SL = -1.0
LABEL_HOLD = 0.0


def _label_one(close, high, low, atr_vals, i, horizon, pt_mult, sl_mult):
    n = len(close)
    upper = close[i] + pt_mult * atr_vals[i]
    lower = close[i] - sl_mult * atr_vals[i]
    for j in range(i + 1, min(i + horizon, n - 1) + 1):
        hit_up = high[j] >= upper
        hit_down = low[j] <= lower
        if hit_down:
            return LABEL_SL
        if hit_up:
            return LABEL_PT
    return LABEL_HOLD


def make_labels(
    df: pd.DataFrame,
    pt_mult: float = 2.0,
    sl_mult: float = 2.0,
    horizon: int = 10,
) -> pd.DataFrame:
    """Добавить label, fwd_ret, label_upper, label_lower."""
    out = df.sort_values(["ticker", "date"]).copy()
    if "atr" not in out.columns:
        from swingbot.features import atr

        parts = []
        for _, group in out.groupby("ticker", sort=False):
            part = group.copy()
            part["atr"] = atr(part["high"], part["low"], part["close"])
            parts.append(part)
        out = pd.concat(parts, ignore_index=True)

    labels = np.full(len(out), np.nan)
    fwd = np.full(len(out), np.nan)

    for _, idx in out.groupby("ticker", sort=False).indices.items():
        idx = np.asarray(idx)
        close = out["close"].to_numpy()[idx]
        high = out["high"].to_numpy()[idx]
        low = out["low"].to_numpy()[idx]
        atr_vals = out["atr"].to_numpy()[idx]
        n = len(idx)
        for i in range(n):
            if i + horizon >= n:
                continue
            if not np.isfinite(atr_vals[i]) or atr_vals[i] <= 0:
                continue
            labels[idx[i]] = _label_one(
                close, high, low, atr_vals, i, horizon, pt_mult, sl_mult
            )
            fwd[idx[i]] = close[i + horizon] / close[i] - 1.0

    out["label"] = labels
    out["fwd_ret"] = fwd
    out["label_upper"] = out["close"] + pt_mult * out["atr"]
    out["label_lower"] = out["close"] - sl_mult * out["atr"]
    return out
