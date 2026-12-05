"""Тесты классификации ETF."""

from __future__ import annotations

import pandas as pd
import pytest

from swingbot.etf_classes import filter_panel, is_levered, split_universe


@pytest.mark.parametrize("ticker", ["SPXL", "TQQQ", "SOXL", "JNUG", "SPXU", "FAZ", "UCO"])
def test_known_levered(ticker):
    assert is_levered(ticker)


@pytest.mark.parametrize("ticker", ["SPY", "QQQ", "XLF", "TLT", "GLD", "EEM", "EWJ"])
def test_plain_etf(ticker):
    assert not is_levered(ticker)


def test_split_universe_partitions_all():
    tickers = ["SPY", "SPXL", "QQQ", "TQQQ", "XLF"]
    plain, levered = split_universe(tickers)
    assert sorted(plain + levered) == sorted(tickers)
    assert "SPXL" in levered and "SPY" in plain


def test_filter_panel_default_removes_levered():
    panel = pd.DataFrame(
        {"SPY": [1.0, 2.0], "QQQ": [1.0, 2.0], "TQQQ": [1.0, 2.0], "SPXL": [1.0, 2.0]}
    )
    assert list(filter_panel(panel).columns) == ["QQQ", "SPY"]
    assert "TQQQ" in filter_panel(panel, keep_levered=True).columns


def test_levered_is_case_insensitive():
    assert is_levered("tqqq")
