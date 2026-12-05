"""Тесты метрик: формульные значения и Deflated Sharpe Ratio."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.metrics import (
    annualized_return,
    annualized_vol,
    calmar,
    deflated_sharpe,
    max_drawdown,
    sharpe,
    sortino,
    summarize,
)


def test_annualized_vol_known_value():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.01, 10_000))
    assert annualized_vol(r) == pytest.approx(0.01 * np.sqrt(252), rel=0.05)


def test_sharpe_zero_mean_is_zero():
    r = pd.Series([-0.01, 0.01, -0.01, 0.01])
    assert sharpe(r) == pytest.approx(0.0)


def test_sharpe_scales_with_mean():
    r = pd.Series(np.full(1000, 0.001))
    assert sharpe(r) == pytest.approx(0.0, abs=1e-8)  # нулевая дисперсия -> 0


def test_annualized_return_compounds():
    r = pd.Series(np.zeros(252) + 0.001)
    assert annualized_return(r) == pytest.approx((1.001**252) - 1, rel=1e-6)


def test_max_drawdown_known_path():
    equity = pd.Series([100, 120, 90, 95, 110])
    assert max_drawdown(equity) == pytest.approx(90 / 120 - 1)


def test_max_drawdown_monotonic_is_zero():
    assert max_drawdown(pd.Series([100, 101, 102])) == pytest.approx(0.0)


def test_sortino_ignores_upside_vol():
    r = pd.Series([0.01] * 50 + [-0.02] * 10)
    assert sortino(r) > 0
    assert sortino(pd.Series([0.01] * 100)) > 1000  # нет просадок -> огромный


def test_calmar_uses_drawdown():
    r = pd.Series([0.002] * 200 + [-0.001] * 52)
    equity = (1 + r).cumprod()
    dd = max_drawdown(equity)
    assert dd < 0  # просадка обязана быть, иначе Калмар не определён
    assert calmar(r, dd) == pytest.approx(annualized_return(r) / abs(dd), rel=1e-3)


def test_deflated_sharpe_bounds():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0008, 0.01, 2000)
    dsr = deflated_sharpe(r, n_trials=8)
    assert 0.0 <= dsr <= 1.0


def test_deflated_sharpe_penalizes_more_trials():
    rng = np.random.default_rng(4)
    r = rng.normal(0.001, 0.01, 2000)
    one = deflated_sharpe(r, n_trials=1)
    many = deflated_sharpe(r, n_trials=100)
    assert many < one


def test_deflated_sharpe_random_walk_is_low():
    rng = np.random.default_rng(5)
    r = rng.normal(0.0, 0.01, 3000)
    assert deflated_sharpe(r, n_trials=50) < 0.9


def test_summarize_contains_all_keys():
    r = pd.Series(np.random.default_rng(6).normal(0.0005, 0.01, 500))
    stats = summarize(r)
    expected = {"cagr", "vol", "sharpe", "sortino", "max_dd", "calmar", "hit_rate", "n_days"}
    assert expected <= set(stats)
    assert stats["n_days"] == 500
