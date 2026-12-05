"""Тесты стендов C/D: сборка, гипотезы, конфигурации."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.staged_search import (
    STANDS,
    build_stand,
    hypothesis_catalog,
    trial_count,
)


def test_stand_specs_defined():
    assert set(STANDS) == {"C", "D"}
    assert STANDS["C"]["periods"]["exploration"][0] == "2003-01-02"
    # D ограничен датой конца панели QSTK (2012-09), иначе периоды пустые
    assert STANDS["D"]["periods"]["confirmation"][1] <= "2012-09-12"


def test_hypothesis_catalog_has_new_gates():
    catalog = hypothesis_catalog()
    assert {"H1", "H2", "H3", "H4", "H5", "H6", "H7"} == set(catalog)
    assert "VIX" in catalog["H6"]
    assert "ставк" in catalog["H7"].lower()


def test_trial_count_matches_catalog_and_stands():
    # 7 гипотез × 2 стенда × периоды — считаем динамически из STANDS
    n = trial_count()
    assert n >= 14


def test_build_stand_masks_to_pit_members():
    dates = pd.bdate_range("2003-01-02", periods=300)
    panel = pd.DataFrame(
        {"AAA": np.linspace(100, 150, 300), "OUTSIDE": np.linspace(10, 20, 300)},
        index=dates,
    )
    comp = pd.DataFrame(
        [
            {"date": dates[0], "tickers": "AAA"},
            {"date": dates[150], "tickers": "AAA"},
        ]
    )
    stand = build_stand("C", panel, comp, macro=None)
    assert list(stand.columns) == ["AAA"]


def test_build_stand_requires_macro_for_d():
    dates = pd.bdate_range("2009-01-02", periods=300)
    panel = pd.DataFrame({"AAA": np.linspace(100, 150, 300)}, index=dates)
    comp = pd.DataFrame([{"date": dates[0], "tickers": "AAA"}])
    with pytest.raises(ValueError, match="макро"):
        build_stand("D", panel, comp, macro=None)
