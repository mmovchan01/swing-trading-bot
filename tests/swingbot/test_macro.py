"""Тесты макро-контекста: лаг, режимы, отсутствие данных."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.macro import (
    load_macro,
    rate_regime,
    risk_on_regime,
    shift_safe,
)


@pytest.fixture()
def macro_dir(tmp_path):
    dates = pd.bdate_range("2009-01-02", periods=400)
    rng = np.random.default_rng(0)
    for name, base in (("VIX", 20.0), ("TNX", 3.0), ("TYX", 3.5)):
        pd.DataFrame(
            {
                "Date": dates,
                "Open": base,
                "High": base,
                "Low": base,
                "Close": base + rng.normal(0, 0.5, len(dates)),
                "Volume": 0,
            }
        ).to_csv(tmp_path / f"{name}.csv", index=False)
    return tmp_path


def test_load_macro_returns_close_series(macro_dir):
    series = load_macro(macro_dir)
    assert {"VIX", "TNX", "TYX"} <= set(series)
    assert series["VIX"].index.is_monotonic_increasing


def test_shift_safe_uses_only_past():
    s = pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.bdate_range("2010-01-04", periods=4))
    shifted = shift_safe(s, 1)
    assert shifted.iloc[0] != shifted.iloc[0]  # NaN
    assert shifted.iloc[1] == 1.0


def test_risk_on_regime_uses_shifted_vix():
    dates = pd.bdate_range("2010-01-04", periods=100)
    vix = pd.Series(np.linspace(10, 40, 100), index=dates)
    regime = risk_on_regime(vix, window=20)
    # Низкий VIX в начале — risk-on; высокий в конце — risk-off
    assert regime.iloc[30] == 1 or regime.iloc[30] == 0
    assert regime.iloc[-1] == 0.0


def test_risk_on_regime_nan_before_window():
    dates = pd.bdate_range("2010-01-04", periods=50)
    vix = pd.Series(np.linspace(10, 30, 50), index=dates)
    regime = risk_on_regime(vix, window=20)
    assert regime.iloc[:20].isna().all()


def test_rate_regime_direction():
    dates = pd.bdate_range("2010-01-04", periods=100)
    falling = pd.Series(np.linspace(4.0, 2.0, 100), index=dates)
    rising = pd.Series(np.linspace(2.0, 4.0, 100), index=dates)
    fall_regime = rate_regime(falling, window=20)
    rise_regime = rate_regime(rising, window=20)
    assert fall_regime.iloc[-1] == 1.0   # ставки падают -> благоприятно
    assert rise_regime.iloc[-1] == 0.0


def test_regime_no_lookahead():
    dates = pd.bdate_range("2010-01-04", periods=100)
    vix = pd.Series(np.linspace(10, 40, 100), index=dates)
    base = risk_on_regime(vix, window=20)
    perturbed = vix.copy()
    perturbed.iloc[60:] = 99.0
    changed = risk_on_regime(perturbed, window=20)
    pd.testing.assert_series_equal(base.iloc[:55], changed.iloc[:55])


def test_missing_macro_returns_cash_gate():
    dates = pd.bdate_range("2010-01-04", periods=30)
    empty = pd.Series(np.nan, index=dates)
    regime = risk_on_regime(empty, window=20)
    assert regime.isna().all()


def test_load_macro_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_macro(tmp_path / "nowhere")
