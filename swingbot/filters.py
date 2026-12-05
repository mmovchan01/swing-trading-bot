"""Гейты H6/H7: включают сигнал только в благоприятном режиме."""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_gate(signals: pd.DataFrame, gate: pd.Series) -> pd.DataFrame:
    """Умножить сигналы на гейт: 1 — торгуем, 0 — кэш, NaN — нет данных."""
    aligned = gate.reindex(signals.index)
    out = signals.mul(aligned, axis=0)
    return out


def momentum_with_vix(momentum: pd.DataFrame, risk_on: pd.Series) -> pd.DataFrame:
    """H6: momentum работает только в risk-on (VIX ниже медианы)."""
    return apply_gate(momentum, risk_on)


def lowvol_with_rates(lowvol: pd.DataFrame, falling_rates: pd.Series) -> pd.DataFrame:
    """H7: low-vol работает только при снижающихся ставках."""
    return apply_gate(lowvol, falling_rates)


def gate_to_string(gate: pd.Series) -> str:
    """Диагностика: доля дней в режиме (для отчёта)."""
    valid = gate.dropna()
    if valid.empty:
        return "нет данных"
    return f"{valid.mean():.0%} дней в режиме"
