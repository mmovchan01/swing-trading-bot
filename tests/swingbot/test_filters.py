"""Тесты H6/H7: гейты по макро-режиму."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.filters import apply_gate, momentum_with_vix, lowvol_with_rates


@pytest.fixture()
def signals():
    dates = pd.bdate_range("2010-01-04", periods=10)
    return pd.DataFrame(
        np.tile([0.5, -0.2, 0.1], (10, 1)), index=dates, columns=["AAA", "BBB", "CCC"]
    )


def test_apply_gate_zeroes_when_gate_zero(signals):
    dates = signals.index
    gate = pd.Series(1.0, index=dates)
    gate.iloc[5:] = 0.0
    gated = apply_gate(signals, gate)
    assert (gated.iloc[:5] == signals.iloc[:5]).all().all()
    assert (gated.iloc[5:] == 0.0).all().all()


def test_apply_gate_nan_gate_produces_nan(signals):
    dates = signals.index
    gate = pd.Series(1.0, index=dates)
    gate.iloc[:3] = np.nan
    gated = apply_gate(signals, gate)
    assert gated.iloc[:3].isna().all().all()


def test_apply_gate_aligns_on_signal_dates(signals):
    gate = pd.Series([0.0], index=[signals.index[0]])
    gated = apply_gate(signals, gate)
    assert isinstance(gated, pd.DataFrame)
    assert gated.shape == signals.shape


def test_momentum_with_vix_compose(signals):
    gate = pd.Series(1.0, index=signals.index)
    gate.iloc[-2:] = 0.0
    out = momentum_with_vix(signals, gate)
    assert (out.iloc[-2:] == 0.0).all().all()


def test_lowvol_with_rates_compose(signals):
    gate = pd.Series(1.0, index=signals.index)
    gate.iloc[::2] = 0.0
    out = lowvol_with_rates(signals, gate)
    assert (out.iloc[::2] == 0.0).all().all()


def test_gate_preserves_nan_rows(signals):
    gate = pd.Series(np.nan, index=signals.index)
    out = momentum_with_vix(signals, gate)
    assert out.isna().all().all()
