"""Тесты оценки: IC, walk-forward, DSR с n_trials, вердикт."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.evaluate import (
    evidence_verdict,
    fold_sharpe_share,
    information_coefficient,
    walk_forward_windows,
)


def test_information_coefficient_perfect_signal():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-05", periods=40)
    fwd = pd.DataFrame(rng.normal(size=(40, 6)), index=dates,
                       columns=list("ABCDEF"))
    sig = fwd.rank(axis=1)
    assert information_coefficient(sig, fwd) > 0.9


def test_information_coefficient_inverse_signal_negative():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2015-01-05", periods=40)
    fwd = pd.DataFrame(rng.normal(size=(40, 6)), index=dates,
                       columns=list("ABCDEF"))
    sig = -fwd.rank(axis=1)
    assert information_coefficient(sig, fwd) < -0.9


def test_information_coefficient_noise_near_zero():
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2015-01-05", periods=200)
    a = pd.DataFrame(rng.normal(size=(200, 8)), index=dates)
    b = pd.DataFrame(rng.normal(size=(200, 8)), index=dates)
    assert abs(information_coefficient(a, b)) < 0.1


def test_walk_forward_windows_are_disjoint():
    dates = pd.bdate_range("2004-01-05", "2017-12-29")
    folds = walk_forward_windows(dates, test_months=6, purge_days=30)
    assert len(folds) >= 10
    for (_, te), (_, te2) in zip(folds, folds[1:]):
        assert dates[te].max() < dates[te2].min()
    for tr, te in folds:
        gap = np.busday_count(dates[tr].max().date(), dates[te].min().date())
        assert gap >= 30


def test_fold_sharpe_share_counts_positive():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2015-01-05", periods=252 * 6)
    positive = pd.Series(rng.normal(0.002, 0.01, len(dates)), index=dates)
    folds = walk_forward_windows(dates, test_months=6, purge_days=30)
    share = fold_sharpe_share(positive, folds)
    assert share == pytest.approx(1.0)


def test_fold_sharpe_share_random_is_half():
    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2015-01-05", periods=252 * 24)
    noise = pd.Series(rng.normal(0, 0.01, len(dates)), index=dates)
    folds = walk_forward_windows(dates, test_months=6, purge_days=30)
    share = fold_sharpe_share(noise, folds)
    assert 0.2 <= share <= 0.8


def test_verdict_all_conditions_required():
    good = dict(sharpe=0.9, dsr=0.98, fold_share=0.7, fresh_sign_ok=True)
    assert evidence_verdict(**good)["passed"]
    for bad_key, bad_val in [
        ("sharpe", 0.2), ("dsr", 0.50), ("fold_share", 0.3), ("fresh_sign_ok", False)
    ]:
        broken = dict(good)
        broken[bad_key] = bad_val
        assert not evidence_verdict(**broken)["passed"]


def test_verdict_reports_reasons():
    v = evidence_verdict(sharpe=0.1, dsr=0.4, fold_share=0.2, fresh_sign_ok=False)
    assert len(v["reasons"]) >= 3


def test_walk_forward_too_short_returns_empty():
    dates = pd.bdate_range("2017-01-02", periods=60)
    assert walk_forward_windows(dates) == []


def test_ic_degenerate_rows_skipped():
    dates = pd.bdate_range("2015-01-05", periods=10)
    fwd = pd.DataFrame(np.nan, index=dates, columns=["A", "B"])
    sig = pd.DataFrame(np.nan, index=dates, columns=["A", "B"])
    fwd.iloc[0] = [1.0, 2.0]
    sig.iloc[0] = [1.0, 2.0]
    assert np.isnan(information_coefficient(sig, fwd))
