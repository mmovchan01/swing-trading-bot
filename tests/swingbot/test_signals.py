"""Тесты сигналов H1–H5: значения на известных данных, деградация, без look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.signals import (
    h1_trend_gate,
    h2_xs_momentum,
    h3_low_vol,
    h4_reversal,
    h5_combo,
    xs_rank,
)


def _panel(n=300, n_assets=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.01, (n, n_assets)), axis=0),
        index=dates,
        columns=[f"T{i}" for i in range(n_assets)],
    )
    return prices


def test_xs_rank_bounds_and_monotone():
    s = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0})
    r = xs_rank(s)
    assert r["a"] < r["b"] < r["c"]
    assert r.min() == pytest.approx(-1.0)
    assert r.max() == pytest.approx(1.0)


def test_h1_trend_gate_is_binary_and_uses_past_only():
    prices = _panel()
    gate = h1_trend_gate(prices, window=200)
    assert set(np.unique(gate.values[~np.isnan(gate.values)])) <= {0.0, 1.0}
    # без look-ahead: изменение будущего не меняет прошлое
    perturbed = prices.copy()
    perturbed.iloc[250:] *= 2
    gate2 = h1_trend_gate(perturbed, window=200)
    pd.testing.assert_frame_equal(gate.iloc[:245], gate2.iloc[:245])


def test_h1_cash_when_no_trend():
    dates = pd.bdate_range("2010-01-04", periods=260)
    falling = pd.DataFrame(
        np.linspace(200, 100, 260)[:, None], index=dates, columns=["AAA"]
    )
    gate = h1_trend_gate(falling, window=200)
    assert gate.iloc[-1, 0] == 0.0
    rising = pd.DataFrame(
        np.linspace(100, 200, 260)[:, None], index=dates, columns=["AAA"]
    )
    gate_r = h1_trend_gate(rising, window=200)
    assert gate_r.iloc[-1, 0] == 1.0


def test_h2_momentum_uses_252_to_21_window():
    prices = _panel(n=300)
    sig = h2_xs_momentum(prices, lookback=252, skip=21)
    # первые 252 строки — NaN (нет истории)
    assert sig.iloc[:252].isna().all().all()
    # значение = доходность с лагом 21 день
    i = 260
    expected = (prices.iloc[i - 21] / prices.iloc[i - 252] - 1).rank(pct=True)
    got = sig.iloc[i]
    assert got.notna().all()
    np.testing.assert_allclose(got.rank(), expected.rank(), atol=1e-9)


def test_h3_low_vol_prefers_low_volatility():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2010-01-04", periods=200)
    prices = pd.DataFrame(
        {
            "CALM": 100 * np.cumprod(1 + rng.normal(0, 0.005, 200)),
            "CALM2": 100 * np.cumprod(1 + rng.normal(0, 0.006, 200)),
            "WILD": 100 * np.cumprod(1 + rng.normal(0, 0.03, 200)),
            "WILD2": 100 * np.cumprod(1 + rng.normal(0, 0.035, 200)),
        },
        index=dates,
    )
    sig = h3_low_vol(prices, window=60)
    last = sig.iloc[-1]
    assert last["CALM"] > last["WILD"]  # низкая волатильность = высокий скор


def test_h4_reversal_sign_flips():
    dates = pd.bdate_range("2010-01-04", periods=30)
    prices = pd.DataFrame(
        {
            "UP": 100 * (1.01 ** np.arange(30)),
            "DOWN": 100 * (0.99 ** np.arange(30)),
            "FLAT": 100 * np.ones(30),
        },
        index=dates,
    )
    sig = h4_reversal(prices, window=5)
    last = sig.iloc[-1]
    assert last["DOWN"] > last["FLAT"] > last["UP"]


def test_degenerate_cross_section_is_nan():
    dates = pd.bdate_range("2010-01-04", periods=300)
    one = pd.DataFrame(np.linspace(10, 20, 300)[:, None], index=dates, columns=["ONLY"])
    sig = h2_xs_momentum(one, lookback=252, skip=21)
    assert sig.iloc[260].isna().all()  # один актив — кросс-секция вырождена


def test_h5_combo_is_average_of_parts():
    prices = _panel()
    parts = {
        "H2": h2_xs_momentum(prices),
        "H3": h3_low_vol(prices),
        "H1": h1_trend_gate(prices).replace(0.0, -1.0),
    }
    combo = h5_combo([parts["H1"], parts["H2"], parts["H3"]])
    i = 280
    expected = np.nanmean([parts[k].iloc[i].to_numpy() for k in parts], axis=0)
    np.testing.assert_allclose(combo.iloc[i].to_numpy(), expected, equal_nan=True)


def test_signals_have_no_lookahead_general():
    prices = _panel(seed=5)
    for fn in (
        lambda p: h2_xs_momentum(p),
        lambda p: h3_low_vol(p),
        lambda p: h4_reversal(p),
    ):
        base = fn(prices)
        perturbed = prices.copy()
        perturbed.iloc[250:] *= 1.3
        pd.testing.assert_frame_equal(
            base.iloc[:245], fn(perturbed).iloc[:245]
        )


def test_short_panel_returns_all_nan():
    prices = _panel(n=50)
    sig = h2_xs_momentum(prices, lookback=252, skip=21)
    assert sig.isna().all().all()
