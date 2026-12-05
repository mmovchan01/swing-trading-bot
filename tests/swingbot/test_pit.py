"""Тесты point-in-time универсума S&P 500."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.pit import (
    load_components,
    masked_panel,
    members_on,
    pit_coverage,
)


@pytest.fixture()
def components(tmp_path):
    rows = [
        {"date": "2000-01-03", "tickers": "AAA,BBB,CCC"},
        {"date": "2001-01-02", "tickers": "AAA,BBB"},
        {"date": "2002-01-02", "tickers": "AAA,BBB,DDD"},
    ]
    path = tmp_path / "components.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_members_on_exact_snapshot(components):
    comp = load_components(components)
    assert members_on(comp, "2000-06-01") == {"AAA", "BBB", "CCC"}
    assert members_on(comp, "2001-06-01") == {"AAA", "BBB"}
    assert members_on(comp, "2003-01-01") == {"AAA", "BBB", "DDD"}


def test_members_on_before_history_is_empty(components):
    comp = load_components(components)
    assert members_on(comp, "1999-01-01") == set()


def test_members_on_returns_copy_not_reference(components):
    comp = load_components(components)
    a = members_on(comp, "2000-06-01")
    a.add("ZZZ")
    assert "ZZZ" not in members_on(comp, "2000-06-01")


def test_masked_panel_keeps_only_index_members():
    dates = pd.bdate_range("2000-01-03", periods=10)
    panel = pd.DataFrame(
        {"AAA": 1.0, "BBB": 2.0, "OUTSIDE": 3.0}, index=dates
    )
    comp = pd.DataFrame(
        [{"date": dates[0], "tickers": "AAA,BBB"}, {"date": dates[-1], "tickers": "AAA"}]
    )
    masked = masked_panel(panel, comp)
    assert list(masked.columns) == ["AAA", "BBB"]
    # BBB выходит из индекса с последней даты
    assert masked["BBB"].iloc[-1] != masked["BBB"].iloc[-1]


def test_masked_panel_uses_available_prices_only():
    dates = pd.bdate_range("2000-01-03", periods=6)
    panel = pd.DataFrame({"AAA": 1.0, "BBB": np.nan}, index=dates)
    panel.loc[dates[0]:dates[2], "BBB"] = 2.0
    comp = pd.DataFrame([{"date": dates[0], "tickers": "AAA,BBB"}])
    masked = masked_panel(panel, comp)
    assert masked["BBB"].notna().sum() == 3


def test_no_lookahead_changes_in_future_do_not_alter_past():
    dates = pd.bdate_range("2000-01-03", periods=20)
    panel = pd.DataFrame({"AAA": 1.0, "BBB": 1.0}, index=dates)
    comp = pd.DataFrame(
        [
            {"date": dates[0], "tickers": "AAA,BBB"},
            {"date": dates[10], "tickers": "AAA,CCC"},
        ]
    )
    base = masked_panel(panel, comp)
    future = comp.copy()
    future.loc[1, "tickers"] = "AAA"
    changed = masked_panel(panel, future)
    pd.testing.assert_frame_equal(base.iloc[:11], changed.iloc[:11])


def test_pit_coverage_reports_share_of_members_with_prices():
    dates = pd.bdate_range("2000-01-03", periods=5)
    panel = pd.DataFrame({"AAA": 1.0, "BBB": 1.0}, index=dates)
    comp = pd.DataFrame([{"date": dates[0], "tickers": "AAA,BBB,CCC"}])
    cov = pit_coverage(panel, comp)
    assert 0.0 < cov <= 1.0


def test_load_components_sorts_and_dedups(tmp_path):
    path = tmp_path / "c.csv"
    pd.DataFrame(
        [
            {"date": "2001-01-02", "tickers": "AAA"},
            {"date": "2000-01-03", "tickers": "BBB"},
            {"date": "2001-01-02", "tickers": "AAA"},
        ]
    ).to_csv(path, index=False)
    comp = load_components(path)
    assert comp["date"].is_monotonic_increasing
    assert len(comp) == 2
