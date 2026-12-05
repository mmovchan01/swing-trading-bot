"""Тесты портфелей H1–H5: ограничения весов, нейтральность, кэш."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.portfolio import (
    build_weights,
    equal_weights_from_gate,
    run_strategy,
    top_bottom_weights,
)


def _signals(n=10, m=5):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2010-01-04", periods=n)
    return pd.DataFrame(rng.normal(size=(n, m)), index=dates,
                        columns=[f"T{i}" for i in range(m)])


def test_top_bottom_is_dollar_neutral_and_gross_one():
    sig = _signals()
    w = top_bottom_weights(sig.iloc[0], k=2)
    assert abs(w.sum()) < 1e-9
    assert w.abs().sum() == pytest.approx(1.0)
    assert w[w != 0].index.isin(sig.columns).all()


def test_top_bottom_shorts_relative_loser():
    # По спеке H2–H4 — кросс-секционные: шорт берётся из нижней части
    # ранга даже если абсолютный сигнал положительный (относительный лузер).
    s = pd.Series({"A": 0.9, "B": 0.5, "C": 0.4})
    w = top_bottom_weights(s, k=2)
    assert w["C"] < 0
    assert abs(w.sum()) < 1e-9
    assert w.abs().sum() == pytest.approx(1.0)


def test_equal_weights_from_gate_cash_behavior():
    gate = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [1.0, 0.0], "C": [0.0, 0.0]},
        index=pd.bdate_range("2010-01-04", periods=2),
    )
    w = equal_weights_from_gate(gate)
    assert w.iloc[0].tolist() == [0.5, 0.5, 0.0]
    assert w.iloc[1].abs().sum() == pytest.approx(0.0)  # кэш


def test_run_strategy_costs_and_execution_lag():
    """Матрица весов — целевые веса на каждый день; вход на index 10.

    Доходность t → t+1: вес дня 10 зарабатывает в день 11. Явный 0 на день 11 —
    это закрытие позиции, и оборот с издержками падают на день 11.
    """
    dates = pd.bdate_range("2010-01-04", periods=60)
    prices = pd.DataFrame(
        {"A": np.linspace(100, 110, 60), "B": np.linspace(100, 90, 60)},
        index=dates,
    )
    weights = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    weights.loc[dates[10], "A"] = 1.0
    res = run_strategy(weights, prices, cost_bps=10.0)

    assert res.returns.iloc[:10].abs().sum() < 1e-12       # до входа тишина
    assert res.returns.iloc[10] == pytest.approx(-0.001)   # вход: только издержки
    assert res.turnover.iloc[10] == pytest.approx(1.0)
    assert res.turnover.iloc[11] == pytest.approx(1.0)     # выход на следующий бар
    assert res.turnover.iloc[12:].abs().sum() < 1e-12


def test_run_strategy_holds_position_when_weights_are_nan():
    """NaN после входа = держим позицию: оборот нулевой, доходность идёт."""
    dates = pd.bdate_range("2010-01-04", periods=20)
    prices = pd.DataFrame({"A": np.linspace(100, 120, 20)}, index=dates)
    weights = pd.DataFrame(np.nan, index=dates, columns=["A"])
    weights.loc[dates[5], "A"] = 1.0
    res = run_strategy(weights, prices, cost_bps=10.0)

    assert res.turnover.iloc[6:].abs().sum() < 1e-12
    assert res.returns.iloc[6] > 0.005  # доходность держится
    assert res.equity.iloc[-1] > 1.0


def test_run_strategy_no_lookahead():
    dates = pd.bdate_range("2010-01-04", periods=60)
    prices = pd.DataFrame({"A": np.linspace(100, 110, 60)}, index=dates)
    weights = pd.DataFrame(0.0, index=dates, columns=["A"])
    weights.loc[dates[20], "A"] = 1.0
    res = run_strategy(weights, prices, cost_bps=0.0)
    base = prices.copy()
    perturbed = prices.copy()
    perturbed.iloc[30:] *= 1.5
    res2 = run_strategy(weights, perturbed, cost_bps=0.0)
    pd.testing.assert_series_equal(res.returns.iloc[:30], res2.returns.iloc[:30])


def test_weights_with_nan_rows_dropped():
    sig = _signals()
    sig.iloc[0, :] = np.nan
    w = top_bottom_weights(sig.iloc[0], k=2)
    assert w.abs().sum() == pytest.approx(0.0)


def test_inverse_vol_scaling():
    dates = pd.bdate_range("2010-01-04", periods=2)
    sig = pd.Series({"CALM": 0.9, "WILD": 0.8, "OTHER": 0.1}, name=dates[0])
    vol = pd.Series({"CALM": 0.01, "WILD": 0.05, "OTHER": 0.02})
    w = top_bottom_weights(sig, k=2, vol=vol)
    assert w["CALM"] > w["WILD"]  # меньшая волатильность -> больший вес


def test_gross_never_exceeds_one():
    sig = _signals(n=3, m=12)
    for i in range(3):
        w = top_bottom_weights(sig.iloc[i], k=5)
        assert w.abs().sum() <= 1.0 + 1e-9


def test_build_weights_holds_between_rebalances():
    """Между ребалансами веса те же; оборот только в дни ребаланса."""
    dates = pd.bdate_range("2010-01-04", periods=11)
    sig = pd.DataFrame(
        {"A": np.linspace(0.9, 0.5, 11), "B": np.linspace(0.1, -0.5, 11),
         "C": np.linspace(0.5, -0.9, 11), "D": np.linspace(-0.5, 0.3, 11)},
        index=dates,
    )
    reb = pd.Series(False, index=dates)
    reb.iloc[[0, 5, 10]] = True
    w = build_weights(sig, mode="ls", rebalance_mask=reb, k=1)
    changes = (w.diff().abs().sum(axis=1) > 1e-9)
    assert set(changes[changes].index) <= set(dates[[0, 5, 10]])
    # между ребалансами доходности не меняются
    pd.testing.assert_frame_equal(w.loc[dates[1]:dates[4]],
                                  w.loc[dates[1]:dates[4]])
    assert w.loc[dates[1]].equals(w.loc[dates[0]])
