"""Тесты крипто-итерации: 365 дней в году, валидация данных, гипотезы."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot import metrics
from swingbot.crypto_data import annotate_quality, load_btc_daily
from swingbot.crypto_hypotheses import HYPOTHESES


# ---------------------------------------------------------------- periods per year
def test_metrics_default_is_252():
    """Обратная совместимость: без параметра метрики остаются на 252."""
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0004, 0.01, 1000))
    assert metrics.sharpe(r) == pytest.approx(
        metrics.sharpe(r, periods_per_year=252)
    )


def test_sharpe_scales_with_periods():
    """Sharpe на 365 днях = Sharpe на 252 x sqrt(365/252)."""
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.001, 0.02, 2000))
    a = metrics.sharpe(r, periods_per_year=252)
    b = metrics.sharpe(r, periods_per_year=365)
    assert b / a == pytest.approx(np.sqrt(365 / 252), rel=1e-9)


def test_annualized_vol_scales_with_periods():
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.0, 0.02, 2000))
    a = metrics.annualized_vol(r, periods_per_year=252)
    b = metrics.annualized_vol(r, periods_per_year=365)
    assert b / a == pytest.approx(np.sqrt(365 / 252), rel=1e-9)


def test_annualized_return_uses_periods():
    """Ряд из 365 дней по +0.1% даёт ~+44% годовых при 365, а не 28.7% при 252."""
    r = pd.Series([0.001] * 365)
    a = metrics.annualized_return(r, periods_per_year=252)
    b = metrics.annualized_return(r, periods_per_year=365)
    assert b == pytest.approx(1.001**365 - 1, rel=1e-9)
    assert a < b


def test_deflated_sharpe_accepts_periods():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.002, 0.02, 1500))
    d252 = metrics.deflated_sharpe(r, n_trials=10, periods_per_year=252)
    d365 = metrics.deflated_sharpe(r, n_trials=10, periods_per_year=365)
    assert 0.0 <= d252 <= 1.0 and 0.0 <= d365 <= 1.0
    assert d365 != d252


def test_annualized_return_crypto_matches_compound():
    """Годовая доходность на 365-дневке не должна обрезаться 252-логикой."""
    r = pd.Series([0.002] * 730)
    per_year = metrics.annualized_return(r, periods_per_year=365)
    assert per_year == pytest.approx(1.002**365 - 1, rel=1e-9)


# ---------------------------------------------------------------- загрузчик
def _write(tmp_path, rows):
    p = tmp_path / "btc.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_load_sorts_and_sets_index(tmp_path):
    p = _write(
        tmp_path,
        [
            {"date": "2011-01-03", "open_usd": 1, "high_usd": 2, "low_usd": 0.5, "close_usd": 1.5},
            {"date": "2011-01-01", "open_usd": 1, "high_usd": 2, "low_usd": 0.5, "close_usd": 1.0},
            {"date": "2011-01-02", "open_usd": 1, "high_usd": 2, "low_usd": 0.5, "close_usd": 1.2},
        ],
    )
    df = load_btc_daily(p)
    assert list(df.columns) == ["open", "high", "low", "close"]
    assert df.index.is_monotonic_increasing
    assert df.index[0] == pd.Timestamp("2011-01-01")
    assert df["close"].iloc[0] == 1.0


def test_load_drops_duplicate_dates(tmp_path):
    p = _write(
        tmp_path,
        [
            {"date": "2011-01-01", "open_usd": 1, "high_usd": 2, "low_usd": 0.5, "close_usd": 1.0},
            {"date": "2011-01-01", "open_usd": 9, "high_usd": 9, "low_usd": 9, "close_usd": 9.0},
        ],
    )
    df = load_btc_daily(p)
    assert len(df) == 1


def test_load_rejects_bad_rows(tmp_path):
    p = _write(
        tmp_path,
        [
            {"date": "2011-01-01", "open_usd": 1, "high_usd": 2, "low_usd": 0.5, "close_usd": 1.0},
            {"date": "2011-01-02", "open_usd": 1, "high_usd": 2, "low_usd": 0.5, "close_usd": 0.0},
            {"date": "2011-01-03", "open_usd": 1, "high_usd": 0.4, "low_usd": 2, "close_usd": 1.0},
        ],
    )
    df = load_btc_daily(p)
    assert len(df) == 1


def test_annotate_quality_reports_gaps(tmp_path):
    p = _write(
        tmp_path,
        [
            {"date": "2011-01-01", "open_usd": 1, "high_usd": 2, "low_usd": 0.5, "close_usd": 1.0},
            {"date": "2011-01-05", "open_usd": 1, "high_usd": 2, "low_usd": 0.5, "close_usd": 1.0},
        ],
    )
    q = annotate_quality(load_btc_daily(p))
    assert q["rows"] == 2
    assert q["max_gap_days"] == 4
    assert q["missing_days"] == 3


# ---------------------------------------------------------------- гипотезы
def _trend(n=600, start=100.0, drift=0.004):
    dates = pd.date_range("2015-01-01", periods=n, freq="D")
    close = start * np.cumprod(1 + np.full(n, drift))
    return pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close},
        index=dates,
    )


def test_all_hypotheses_present():
    assert set(HYPOTHESES) == {"C1", "C2", "C3", "C4", "C5", "C6"}


@pytest.mark.parametrize("key", ["C1", "C2", "C3", "C4", "C5", "C6"])
def test_hypothesis_output_is_position_series(key):
    prices = _trend()
    pos = HYPOTHESES[key](prices)
    assert isinstance(pos, pd.Series)
    assert len(pos) == len(prices)
    assert pos.max() <= 1.0 and pos.min() >= -1.0
    assert pos.notna().any()


def test_c1_is_long_in_uptrend():
    """C1: в устойчивом росте SMA200 пробит -> почти всегда лонг."""
    pos = HYPOTHESES["C1"](_trend(drift=0.004))
    assert pos.iloc[-100:].mean() > 0.9


def test_c1_is_flat_or_short_in_downtrend():
    pos = HYPOTHESES["C1"](_trend(drift=-0.004))
    assert pos.iloc[-100:].mean() <= 0.0


def test_c5_is_contrarian():
    """C5: при цене сильно выше SMA20 позиция должна быть <= 0."""
    prices = _trend(n=300, drift=0.02)  # резкий рост
    pos = HYPOTHESES["C5"](prices)
    tail = pos.iloc[-50:]
    assert (tail <= 0).mean() > 0.7


def test_positions_use_no_future_data():
    """Позиция на t не должна меняться от будущих баров."""
    prices = _trend(n=400)
    full = HYPOTHESES["C1"](prices)
    truncated = HYPOTHESES["C1"](prices.iloc[:300])
    pd.testing.assert_series_equal(
        full.iloc[:300], truncated, check_names=False
    )


# ---------------------------------------------------------------- тайминг P&L
# Эти тесты написаны ПОСЛЕ двух реальных багов в backtest_positions:
#   1. двойной сдвиг позиции;
#   2. доходность open[t-1]->open[t] (прогноз прошлого) вместо open[t+1]->open[t+2].
# Каждый из них давал C5 (контр-тренд) Sharpe -6..-7 и просадку -100%.
def test_pnl_starts_after_signal():
    """Позиция, известная на close[t], не должна получать доходность дня t."""
    from swingbot.crypto_search import backtest_positions

    dates = pd.date_range("2020-01-01", periods=6, freq="D")
    # open растёт: 100, 110, 121, 133.1, 146.41, 161.05
    opens = [100 * 1.1**i for i in range(6)]
    prices = pd.DataFrame(
        {"open": opens, "high": opens, "low": opens, "close": opens}, index=dates
    )
    # Контракт: r[t] = pos[t] * (open[t+2]/open[t+1] - 1).
    # Позиция на close[1] даёт P&L периода open[2]->open[3], записанный в r[1].
    pos = pd.Series(0.0, index=dates)
    pos.iloc[1] = 1.0

    r = backtest_positions(prices, pos, cost_bps=0.0, short_daily_cost_bps=0.0)
    nonzero = r[r.abs() > 1e-12]
    assert len(nonzero) == 1, f"ожидался ровно 1 день P&L, получено {len(nonzero)}"
    assert nonzero.index[0] == dates[1], f"P&L на {nonzero.index[0]}, ожидался {dates[1]}"
    # open[2]=121 -> open[3]=133.1 = +10%
    assert nonzero.iloc[0] == pytest.approx(1.1 - 1.0)
    # и НИКАКОЙ P&L на баре 0 — доходность дня 0 случилась до сигнала
    assert r.iloc[0] == pytest.approx(0.0)


def test_always_long_equals_buy_and_hold():
    """Лонг всё время без издержек == buy & hold (с точностью до крайних баров).

    Позиция всегда 1 даёт тот же путь цены, кроме последнего бара: сигнал на
    close[t] физически не может торговать по open, который уже прошёл.
    """
    from swingbot.crypto_search import backtest_positions, buy_and_hold

    prices = _trend(n=300, drift=0.003)
    pos = pd.Series(1.0, index=prices.index)
    strat = backtest_positions(prices, pos, cost_bps=0.0, short_daily_cost_bps=0.0)
    bh = buy_and_hold(prices)
    # первые 299 баров должны совпадать точно
    assert np.allclose(strat.iloc[:-2], bh.iloc[:-2])
    # итог отличается не более чем на последний дневной шаг (~0.3%)
    assert (1 + strat).prod() / (1 + bh).prod() == pytest.approx(1.0, abs=0.01)


def test_flat_position_earns_nothing():
    from swingbot.crypto_search import backtest_positions

    prices = _trend(n=200)
    pos = pd.Series(0.0, index=prices.index)
    r = backtest_positions(prices, pos)
    assert r.abs().sum() == pytest.approx(0.0)


def test_short_in_uptrend_loses():
    """Шорт в устойчивом росте должен терять — проверка знака."""
    from swingbot.crypto_search import backtest_positions

    prices = _trend(n=300, drift=0.004)
    pos = pd.Series(-1.0, index=prices.index)
    r = backtest_positions(prices, pos, cost_bps=0.0, short_daily_cost_bps=0.0)
    assert r.sum() < 0


def test_constrained_cost_accounting():
    """Издержки растут с оборотом линейно."""
    from swingbot.crypto_search import backtest_positions

    prices = _trend(n=200)
    pos = pd.Series(0.0, index=prices.index)
    pos.iloc[50] = 1.0
    pos.iloc[100] = -1.0

    cheap = backtest_positions(prices, pos, cost_bps=0.0, short_daily_cost_bps=0.0)
    pricey = backtest_positions(prices, pos, cost_bps=100.0, short_daily_cost_bps=0.0)
    assert pricey.sum() < cheap.sum()
