"""Тесты разметки triple-barrier по контракту спеки."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.labels import LABEL_PT, LABEL_SL, LABEL_HOLD, make_labels


def _frame(highs, lows, closes, atr=None):
    n = len(closes)
    dates = pd.bdate_range("2021-01-04", periods=n)
    atr = np.full(n, 1.0) if atr is None else atr
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": "SPY",
            "open": closes,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": 1e6,
            "atr": atr,
        }
    )


def test_profit_target_hit():
    df = _frame(
        highs=[100, 101, 102, 103, 104, 105],
        lows=[99, 99, 99, 99, 99, 99],
        closes=[100, 101, 102, 103, 104, 105],
    )
    out = make_labels(df, pt_mult=2.0, sl_mult=2.0, horizon=3)
    # ATRA=1: PT=102, SL=98 -> на t=2 high=102 >= 102
    assert out["label"].iloc[0] == LABEL_PT


def test_stop_loss_hit():
    df = _frame(
        highs=[100, 100, 100, 100, 100, 100],
        lows=[99, 98, 97, 96, 95, 94],
        closes=[100, 99, 98, 97, 96, 95],
    )
    out = make_labels(df, pt_mult=2.0, sl_mult=2.0, horizon=3)
    # SL=98 -> на t=1 low=98 <= 98
    assert out["label"].iloc[0] == LABEL_SL


def test_both_barriers_same_day_is_loss():
    df = _frame(highs=[100, 105, 100], lows=[99, 95, 99], closes=[100, 100, 100])
    out = make_labels(df, pt_mult=2.0, sl_mult=2.0, horizon=2)
    assert out["label"].iloc[0] == LABEL_SL


def test_vertical_barrier_when_no_touch():
    df = _frame(
        highs=[100, 100.5, 100.5, 100.5, 100.5],
        lows=[99.5, 99.5, 99.5, 99.5, 99.5],
        closes=[100, 100.5, 100.5, 100.5, 100.5],
    )
    out = make_labels(df, pt_mult=2.0, sl_mult=2.0, horizon=2)
    assert out["label"].iloc[0] == LABEL_HOLD


def test_last_horizon_rows_are_nan():
    df = _frame(highs=[100] * 6, lows=[99] * 6, closes=[100] * 6)
    out = make_labels(df, pt_mult=2.0, sl_mult=2.0, horizon=3)
    assert out["label"].iloc[-3:].isna().all()
    assert out["fwd_ret"].iloc[-3:].isna().all()


def test_fwd_ret_formula():
    closes = [100, 101, 102, 103, 104]
    df = _frame(highs=closes, lows=closes, closes=closes)
    out = make_labels(df, pt_mult=10.0, sl_mult=10.0, horizon=2)
    assert out["fwd_ret"].iloc[0] == pytest.approx(102 / 100 - 1)


def test_barriers_scale_with_atr():
    closes = [100, 101, 102, 103]
    df = _frame(highs=closes, lows=closes, closes=closes, atr=[5.0] * 4)
    out = make_labels(df, pt_mult=2.0, sl_mult=2.0, horizon=2)
    # PT = 100 + 10, SL = 100 - 10 -> ни один барьер не достигнут
    assert out["label"].iloc[0] == LABEL_HOLD


def test_label_domain():
    rng = np.random.default_rng(11)
    n = 400
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    high = close * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.005, n)))
    df = _frame(highs=high, lows=low, closes=close)
    out = make_labels(df, pt_mult=2.0, sl_mult=2.0, horizon=10)
    labels = out["label"].dropna().unique()
    assert set(np.unique(labels)) <= {float(LABEL_PT), float(LABEL_SL), float(LABEL_HOLD)}


def test_horizon_parameter_respected():
    closes = [100, 100, 100, 100, 100, 100]
    df = _frame(highs=closes, lows=closes, closes=closes)
    out = make_labels(df, pt_mult=2.0, sl_mult=2.0, horizon=1)
    assert out["label"].iloc[-1:].isna().all()
    assert out["label"].iloc[:-1].notna().all()


def test_row_count_and_columns_preserved():
    df = _frame(highs=[100] * 10, lows=[99] * 10, closes=[100] * 10)
    out = make_labels(df, pt_mult=2.0, sl_mult=2.0, horizon=3)
    assert len(out) == len(df)
    assert {"label", "fwd_ret", "label_upper", "label_lower"} <= set(out.columns)
