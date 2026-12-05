"""Тесты данных: контракт DataFrame из спеки (раздел «Данные»)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.data import DataQualityError, load_prices


def _write(tmp_path, df, name):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return tmp_path


def test_long_format_required_columns(synthetic_prices, tmp_path):
    _write(tmp_path, synthetic_prices, "p.csv")
    clean = load_prices(tmp_path)
    assert set(clean.columns) >= {"date", "ticker", "open", "high", "low", "close", "volume"}
    assert clean["date"].dtype.kind == "M"
    assert clean["date"].eq(clean["date"].dt.normalize()).all()


def test_sorted_by_ticker_and_date(synthetic_prices, tmp_path):
    shuffled = synthetic_prices.sample(frac=1.0, random_state=3)
    _write(tmp_path, shuffled, "p.csv")
    clean = load_prices(tmp_path)
    keys = list(zip(clean["ticker"], clean["date"]))
    assert keys == sorted(keys)


def test_duplicate_date_ticker_rejected(synthetic_prices, tmp_path):
    dup = pd.concat([synthetic_prices, synthetic_prices.iloc[[0]]], ignore_index=True)
    _write(tmp_path, dup, "p.csv")
    with pytest.raises(DataQualityError, match="дубл"):
        load_prices(tmp_path)


def test_non_positive_close_rejected(synthetic_prices, tmp_path):
    bad = synthetic_prices.copy()
    bad.loc[5, "close"] = 0.0
    _write(tmp_path, bad, "p.csv")
    with pytest.raises(DataQualityError, match="close"):
        load_prices(tmp_path)


def test_high_low_invariant(synthetic_prices, tmp_path):
    bad = synthetic_prices.copy()
    bad.loc[10, "high"] = bad.loc[10, "low"] * 0.9
    _write(tmp_path, bad, "p.csv")
    with pytest.raises(DataQualityError, match="high"):
        load_prices(tmp_path)


def test_too_short_history_rejected(business_days, tmp_path):
    n = 120
    df = pd.DataFrame(
        {
            "date": business_days[:n],
            "ticker": "SPY",
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1e6,
        }
    )
    _write(tmp_path, df, "short.csv")
    with pytest.raises(DataQualityError, match="250"):
        load_prices(tmp_path)


def test_missing_column_rejected(synthetic_prices, tmp_path):
    _write(tmp_path, synthetic_prices.drop(columns=["volume"]), "p.csv")
    with pytest.raises(DataQualityError, match="volume"):
        load_prices(tmp_path)


def test_missing_directory_rejected(tmp_path):
    with pytest.raises(DataQualityError):
        load_prices(tmp_path / "nowhere")


def test_single_ticker_ok(synthetic_prices, tmp_path):
    one = synthetic_prices[synthetic_prices["ticker"] == "SPY"]
    _write(tmp_path, one, "spy.csv")
    clean = load_prices(tmp_path)
    assert clean["ticker"].nunique() == 1
    assert len(clean) == len(one)


def test_negative_volume_rejected(synthetic_prices, tmp_path):
    bad = synthetic_prices.copy()
    bad.loc[3, "volume"] = -1.0
    _write(tmp_path, bad, "p.csv")
    with pytest.raises(DataQualityError, match="volume"):
        load_prices(tmp_path)


def test_drop_policy_removes_bad_rows(synthetic_prices, tmp_path):
    bad = synthetic_prices.copy()
    bad.loc[10, "high"] = bad.loc[10, "low"] * 0.9
    _write(tmp_path, bad, "p.csv")
    clean = load_prices(tmp_path, on_invalid="drop")
    assert len(clean) == len(synthetic_prices) - 1


def test_drop_policy_rejects_too_many_bad_rows(synthetic_prices, tmp_path):
    bad = synthetic_prices.copy()
    many = bad.index[:100]
    bad.loc[many, "high"] = bad.loc[many, "low"] * 0.5
    _write(tmp_path, bad, "p.csv")
    with pytest.raises(DataQualityError, match="доли"):
        load_prices(tmp_path, on_invalid="drop", max_bad_fraction=0.005)
