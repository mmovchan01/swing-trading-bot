"""Тесты портфеля и издержек по контракту спеки."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.backtest import backtest, build_weights


def _wide(weights):
    """Long-формат (date, ticker, weight) → wide по датам."""
    if weights.empty:
        return weights
    return weights.pivot_table(index="date", columns="ticker", values="weight", aggfunc="sum")


def _scores(dates, tickers, fill):
    rows = []
    for d in dates:
        for t in tickers:
            rows.append({"date": d, "ticker": t, "score": fill[t]})
    return pd.DataFrame(rows)


def test_long_only_weights_capped_and_fully_invested():
    dates = pd.bdate_range("2021-01-01", periods=3)
    tickers = ["A", "B", "C"]
    scores = _scores(dates, tickers, {"A": 0.9, "B": 0.5, "C": 0.1})
    weights = build_weights(scores, n_long=2, n_short=0, max_weight=0.75)
    row = _wide(weights).iloc[0]
    assert row["A"] > 0 and row["B"] > 0
    assert "C" not in row.index  # нулевых позиций в long-формате нет
    assert np.isclose(row.abs().sum(), 1.0)
    assert row.max() <= 0.75 + 1e-9


def test_long_short_is_dollar_neutral():
    dates = pd.bdate_range("2021-01-01", periods=3)
    tickers = ["A", "B", "C", "D"]
    scores = _scores(dates, tickers, {"A": 0.9, "B": 0.6, "C": -0.5, "D": -0.8})
    weights = build_weights(scores, n_long=2, n_short=2)
    row = _wide(weights).iloc[0]
    assert row["A"] > 0 and row["B"] > 0
    assert row["C"] < 0 and row["D"] < 0
    assert abs(row.sum()) < 1e-9
    assert np.isclose(row.abs().sum(), 1.0)


def test_weights_respect_inverse_volatility():
    dates = pd.bdate_range("2021-01-01", periods=2)
    tickers = ["A", "B", "C", "D"]
    scores = _scores(dates, tickers, {"A": 0.9, "B": 0.9, "C": -0.9, "D": -0.9})
    vol = pd.DataFrame(
        {
            "date": list(dates) * 4,
            "ticker": ["A"] * 2 + ["B"] * 2 + ["C"] * 2 + ["D"] * 2,
            "vol_20": [0.10, 0.10, 0.20, 0.20, 0.10, 0.10, 0.20, 0.20],
        }
    )
    weights = build_weights(scores, n_long=2, n_short=2, vol=vol)
    row = _wide(weights).iloc[0]
    assert row["A"] > row["B"]
    assert abs(row["C"]) > abs(row["D"])


def test_zero_volatility_does_not_divide_by_zero():
    dates = pd.bdate_range("2021-01-01", periods=2)
    tickers = ["A", "B"]
    scores = _scores(dates, tickers, {"A": 0.9, "B": 0.5})
    vol = pd.DataFrame(
        {"date": list(dates) * 2, "ticker": ["A"] * 2 + ["B"] * 2, "vol_20": [0.0, 0.0, 0.1, 0.1]}
    )
    weights = build_weights(scores, n_long=2, n_short=0, vol=vol)
    assert np.isfinite(_wide(weights).to_numpy()).all()


def test_cost_equals_turnover_times_bps():
    dates = pd.bdate_range("2021-01-01", periods=6)
    tickers = ["A", "B"]
    scores = _scores(dates, tickers, {"A": 0.9, "B": -0.9})
    weights = build_weights(scores, n_long=1, n_short=1)
    prices = pd.DataFrame(
        [
            {"date": d, "ticker": t, "ret": 0.0}
            for d in dates
            for t in tickers
        ]
    )
    result = backtest(weights, prices, rebalance_every=5, cost_bps=10.0)
    # Старт: +0.5/-0.5 -> оборот 0.5 -> 5 bps; дальше веса те же, оборот 0
    assert result.costs.sum() == pytest.approx(0.0005, rel=1e-6)
    assert result.returns.sum() == pytest.approx(-0.0005, rel=1e-6)


def test_pnl_matches_known_returns():
    dates = pd.bdate_range("2021-01-01", periods=4)
    tickers = ["A", "B"]
    scores = _scores(dates, tickers, {"A": 0.9, "B": -0.9})
    weights = build_weights(scores, n_long=1, n_short=1)
    prices = pd.DataFrame(
        [
            {"date": d, "ticker": t, "ret": r}
            for d, r in zip(dates, [0.0, 0.01, 0.02, 0.0])
            for t in tickers
        ]
    )
    result = backtest(weights, prices, rebalance_every=2, cost_bps=0.0)
    # Первый день: w(t) применяются к ret(t+1). На day2: +0.5*1% - 0.5*1% = 0
    assert result.returns.iloc[2] == pytest.approx(0.0, abs=1e-12)


def test_rebalance_holds_weights_between_dates():
    dates = pd.bdate_range("2021-01-01", periods=8)
    tickers = ["A", "B"]
    scores = _scores(dates, tickers, {"A": 0.9, "B": -0.9})
    weights = build_weights(scores, n_long=1, n_short=1)
    prices = pd.DataFrame(
        [{"date": d, "ticker": t, "ret": 0.0} for d in dates for t in tickers]
    )
    result = backtest(weights, prices, rebalance_every=5, cost_bps=10.0)
    # Скоры постоянны: вход даёт оборот 1.0 на day0, на day5 целевые веса уже
    # достигнуты, поэтому оборот 0. Издержки — только в день входа.
    nonzero_cost_days = (result.costs > 0).sum()
    assert nonzero_cost_days == 1
    assert result.turnover.iloc[0] == pytest.approx(0.5)  # long 0.5 + short 0.5


def test_gross_exposure_never_exceeds_one():
    dates = pd.bdate_range("2021-01-01", periods=4)
    tickers = [f"T{i}" for i in range(10)]
    scores = _scores(dates, tickers, {t: (i - 4.5) / 4.5 for i, t in enumerate(tickers)})
    weights = build_weights(scores, n_long=5, n_short=5)
    assert (_wide(weights).abs().sum(axis=1) <= 1.0 + 1e-9).all()


def test_empty_scores_no_positions():
    scores = pd.DataFrame(columns=["date", "ticker", "score"])
    weights = build_weights(scores, n_long=3, n_short=3)
    assert weights.empty


def test_one_asset_date_score_zero():
    dates = pd.bdate_range("2021-01-01", periods=2)
    # Кросс-секция из одного актива даёт score 0 — сделки нет (контракт спеки).
    scores = pd.DataFrame([{"date": dates[0], "ticker": "A", "score": 0.0}])
    weights = build_weights(scores, n_long=1, n_short=1)
    assert float(weights["weight"].abs().sum()) == pytest.approx(0.0)
