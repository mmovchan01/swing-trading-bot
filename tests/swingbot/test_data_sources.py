"""Тесты источников данных: парсер stooq, кэш, синтетика."""

from __future__ import annotations

import pandas as pd
import pytest

from swingbot.data_sources import load_cached, make_synthetic, parse_stooq_csv

STOOQ_FIXTURE = """Date,Open,High,Low,Close,Volume
2021-01-04,373.0,374.5,368.0,369.5,1200000
2021-01-05,370.2,373.8,369.1,372.5,980000
"""


def test_parse_stooq_csv_contract():
    df = parse_stooq_csv(STOOQ_FIXTURE, ticker="SPY")
    assert list(df.columns) == ["date", "ticker", "open", "high", "low", "close", "volume"]
    assert df["ticker"].unique() == ["SPY"]
    assert df["date"].dtype.kind == "M"
    assert df["volume"].iloc[0] == 1_200_000
    assert df["close"].iloc[1] == pytest.approx(372.5)


def test_parse_bad_header_raises():
    with pytest.raises(ValueError):
        parse_stooq_csv("No data", ticker="XXX")


def test_synthetic_is_deterministic_and_valid():
    a = make_synthetic(["SPY", "QQQ"], start="2020-01-01", years=2, seed=5)
    b = make_synthetic(["SPY", "QQQ"], start="2020-01-01", years=2, seed=5)
    pd.testing.assert_frame_equal(a, b)
    assert (a["high"] >= a[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (a["low"] <= a[["open", "close"]].min(axis=1) + 1e-9).all()
    assert (a["close"] > 0).all()


def test_cache_roundtrip(tmp_path):
    df = make_synthetic(["SPY"], start="2020-01-01", years=1, seed=1)
    path = tmp_path / "SPY.csv"
    df.to_csv(path, index=False)
    loaded = load_cached(tmp_path, "SPY")
    assert loaded is not None
    assert len(loaded) == len(df)


def test_cache_miss_returns_none(tmp_path):
    assert load_cached(tmp_path, "MISSING") is None
