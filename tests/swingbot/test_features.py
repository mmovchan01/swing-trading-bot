"""Тесты признаков: point-in-time контракт и известные значения."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.features import FEATURE_COLUMNS, build_features


def _series_frame(n=300, start="2021-01-04"):
    """Один тикер с простым трендом и известной волатильностью."""
    dates = pd.bdate_range(start, periods=n)
    close = 100.0 * (1.001 ** np.arange(n))
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": "SPY",
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
        }
    )


@pytest.fixture()
def feats_single():
    return build_features(_series_frame())


def test_all_feature_columns_exist(feats_single):
    missing = set(FEATURE_COLUMNS) - set(feats_single.columns)
    assert not missing, missing


def test_momentum_values_match_formula(feats_single):
    df = feats_single
    n = 50
    expected = df["close"].iloc[n] / df["close"].iloc[n - 20] - 1
    assert df["mom_20"].iloc[n] == pytest.approx(expected)


def test_reversal_is_negative_return(feats_single):
    df = feats_single
    n = 30
    ret = df["close"].iloc[n] / df["close"].iloc[n - 1] - 1
    assert df["rev_1d"].iloc[n] == pytest.approx(-ret)


def test_ma_gap_and_trend(feats_single):
    df = feats_single
    n = 250
    ma20 = df["close"].iloc[n - 19 : n + 1].mean()
    assert df["ma_gap_20"].iloc[n] == pytest.approx(df["close"].iloc[n] / ma20 - 1)
    assert df["trend_200"].iloc[n] == 1.0


def test_no_lookahead_future_prices_do_not_change_past_features():
    base = _series_frame()
    perturbed = base.copy()
    perturbed.loc[200:, "close"] *= 1.5
    perturbed.loc[200:, "high"] *= 1.5
    f_base = build_features(base)
    f_new = build_features(perturbed)
    pd.testing.assert_frame_equal(
        f_base.loc[:190, FEATURE_COLUMNS].reset_index(drop=True),
        f_new.loc[:190, FEATURE_COLUMNS].reset_index(drop=True),
    )


def test_warmup_rows_are_nan(feats_single):
    df = feats_single
    assert df["mom_60"].iloc[:60].isna().all()
    assert df["trend_200"].iloc[:200].isna().all()
    assert df["trend_200"].iloc[200:].notna().all()


def test_cross_sectional_rank_bounds_and_single_asset(synthetic_prices):
    panel = build_features(synthetic_prices)
    ranks = panel["xrank_mom_20"].dropna()
    assert ranks.between(0.0, 1.0).all()
    day = panel.dropna(subset=["xrank_mom_20"])["date"].iloc[-1]
    values = panel.loc[panel["date"] == day, "xrank_mom_20"]
    assert np.allclose(values.sort_values().to_numpy(), np.linspace(0, 1, len(values)))


def test_volume_z_score_formula():
    df = _series_frame()
    df.loc[100, "volume"] = 3_000_000.0
    out = build_features(df)
    n = 100
    window = out["volume"].iloc[n - 19 : n + 1]
    assert out["volume_z_20"].iloc[n] == pytest.approx(
        (window.iloc[-1] - window.mean()) / window.std(ddof=1), rel=1e-6
    )


def test_rsi_within_unit_interval(feats_single):
    rsi = feats_single["rsi_14"].dropna()
    assert rsi.between(0.0, 1.0).all()


def test_atr_pct_positive(feats_single):
    atr = feats_single["atr_pct"].dropna()
    assert (atr > 0).all()


def test_vol_20_positive(feats_single):
    vol = feats_single["vol_20"].dropna()
    assert (vol > 0).all()


def test_constant_price_gives_zero_vol_not_nan():
    n = 260
    flat = pd.DataFrame(
        {
            "date": pd.bdate_range("2021-01-04", periods=n),
            "ticker": "SPY",
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 1e6,
        }
    )
    out = build_features(flat)
    assert out["vol_20"].iloc[-1] == pytest.approx(0.0)
    assert out["mom_20"].iloc[-1] == pytest.approx(0.0)
