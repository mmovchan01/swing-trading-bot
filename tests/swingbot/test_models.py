"""Тесты моделей и walk-forward: корректность сплитов, purge, детерминизм."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.models import PurgedWalkForward, get_model, predict_scores


@pytest.fixture()
def dates():
    return pd.bdate_range("2016-01-04", "2024-12-31")


def test_folds_have_no_overlap_and_grow(dates):
    cv = PurgedWalkForward(train_years=3, test_months=6, purge_days=15)
    folds = list(cv.split(dates))
    assert len(folds) >= 3
    for (tr_idx, te_idx) in folds:
        tr_dates, te_dates = dates[tr_idx], dates[te_idx]
        assert tr_dates.max() < te_dates.min()
        gap = np.busday_count(tr_dates.max().date(), te_dates.min().date())
        assert gap >= 15
    for (_, a), (_, b) in zip(folds, folds[1:]):
        assert dates[a].max() < dates[b].min()


def test_train_size_around_three_years(dates):
    cv = PurgedWalkForward(train_years=3, test_months=6, purge_days=15)
    tr_idx, _ = next(iter(cv.split(dates)))
    tr_dates = dates[tr_idx]
    span_days = (tr_dates.max() - tr_dates.min()).days
    assert 365 * 2 < span_days <= 365 * 4


def test_purge_removes_embargo_rows(dates):
    cv = PurgedWalkForward(train_years=3, test_months=6, purge_days=15)
    tr_idx, te_idx = next(iter(cv.split(dates)))
    test_start = dates[te_idx].min()
    forbidden_start = np.busday_offset(test_start.date(), -15, roll="backward")
    too_late = dates[tr_idx] >= pd.Timestamp(forbidden_start)
    assert not too_late.any()


def test_models_fit_and_predict_finite(synthetic_prices):
    from swingbot.features import FEATURE_COLUMNS, build_features

    panel = build_features(synthetic_prices)
    panel["y"] = panel.groupby("ticker")["close"].shift(-10) / panel["close"] - 1
    train = panel.dropna(subset=FEATURE_COLUMNS + ["y"])
    for name in ("ridge", "hgb"):
        model = get_model(name, seed=7)
        model.fit(train[FEATURE_COLUMNS], train["y"])
        pred = model.predict(train[FEATURE_COLUMNS].iloc[:50])
        assert np.isfinite(pred).all()


def test_ridge_reproducible(synthetic_prices):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 5)), columns=list("abcde"))
    y = X["a"] * 2 - X["b"] + rng.normal(0, 0.1, 100)
    p1 = get_model("ridge", seed=7).fit(X, y).predict(X)
    p2 = get_model("ridge", seed=7).fit(X, y).predict(X)
    np.testing.assert_allclose(p1, p2)


def test_scores_are_cross_sectional_percentiles(synthetic_prices):
    from swingbot.features import FEATURE_COLUMNS, build_features

    panel = build_features(synthetic_prices)
    panel["y"] = panel.groupby("ticker")["close"].shift(-10) / panel["close"] - 1
    train = panel.dropna(subset=FEATURE_COLUMNS + ["y"])
    model = get_model("ridge", seed=7).fit(train[FEATURE_COLUMNS], train["y"])
    clean = panel.dropna(subset=FEATURE_COLUMNS)
    cutoff = clean["date"].max() - pd.Timedelta(days=20)
    scored = predict_scores(model, clean[clean["date"] >= cutoff])
    scores = scored["score"].dropna()
    assert scores.between(-1.0, 1.0).all()
    last_day = scored.dropna(subset=["score"])["date"].iloc[-1]
    vals = scored.loc[scored["date"] == last_day, "score"].sort_values().to_numpy()
    assert vals[0] == pytest.approx(-1.0)
    assert vals[-1] == pytest.approx(1.0)


def test_missing_features_are_imputed_not_dropped(synthetic_prices):
    from swingbot.features import FEATURE_COLUMNS, build_features

    panel = build_features(synthetic_prices)
    panel["y"] = panel.groupby("ticker")["close"].shift(-10) / panel["close"] - 1
    train = panel.dropna(subset=FEATURE_COLUMNS + ["y"])
    model = get_model("hgb", seed=7).fit(train[FEATURE_COLUMNS], train["y"])
    test_X = train[FEATURE_COLUMNS].tail(10).copy()
    test_X.iloc[0, 0] = np.nan
    pred = model.predict(test_X)
    assert len(pred) == 10 and np.isfinite(pred).all()


def test_fold_bounds_are_inside_sample(dates):
    cv = PurgedWalkForward(train_years=3, test_months=6, purge_days=15)
    for tr_idx, te_idx in cv.split(dates):
        assert tr_idx.min() >= 0
        assert te_idx.max() < len(dates)
