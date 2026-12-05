"""Тесты сквозного поиска edge: конфигурации, отчёт, честный n_trials."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.search import (
    HYPOTHESES,
    configuration_table,
    edge_report_markdown,
    synthetic_stand,
)


def test_all_hypotheses_registered():
    assert set(HYPOTHESES) == {"H1", "H2", "H3", "H4", "H5"}


def test_configuration_table_counts_trials():
    table = configuration_table(["A", "B"])
    assert len(table) == len(HYPOTHESES) * 2
    assert set(table["hypothesis"]) == set(HYPOTHESES)


def test_synthetic_stand_is_deterministic_and_valid():
    a = synthetic_stand(n_assets=10, years=4, seed=11)
    b = synthetic_stand(n_assets=10, years=4, seed=11)
    pd.testing.assert_frame_equal(a, b)
    assert (a > 0).all().all()


def test_report_markdown_has_key_sections():
    results = [
        dict(hypothesis="H1", stand="A", period="full", ic=0.03, sharpe=0.6,
             cagr=0.06, mdd=-0.2, turnover=0.02, dsr=0.97, verdict="PASS", reasons=[]),
        dict(hypothesis="H4", stand="A", period="full", ic=0.00, sharpe=-0.2,
             cagr=-0.02, mdd=-0.3, turnover=0.4, dsr=0.1, verdict="FAIL", reasons=["Sharpe"]),
    ]
    md = edge_report_markdown(results, n_trials=10, config={"cost_bps": 10})
    for section in ("## Итог", "## Гипотезы", "## Испытанные конфигурации",
                    "## Ограничения"):
        assert section in md
    assert "10" in md  # n_trials отражён


def test_report_declares_no_edge_when_all_fail():
    results = [
        dict(hypothesis=h, stand="A", period="full", ic=0.0, sharpe=-0.1,
             cagr=-0.01, mdd=-0.3, turnover=0.1, dsr=0.05, verdict="FAIL", reasons=["Sharpe"])
        for h in HYPOTHESES
    ]
    md = edge_report_markdown(results, n_trials=10, config={})
    assert "не найден" in md.lower()


def test_report_declares_edge_when_one_passes_after_holdout():
    results = [
        dict(hypothesis="H1", stand="A", period="confirmation", ic=0.05,
             sharpe=0.8, cagr=0.07, mdd=-0.15, turnover=0.02, dsr=0.97,
             verdict="PASS", reasons=[]),
        dict(hypothesis="H2", stand="A", period="confirmation", ic=0.01,
             sharpe=0.1, cagr=0.01, mdd=-0.3, turnover=0.1, dsr=0.2,
             verdict="FAIL", reasons=["Sharpe"]),
    ]
    md = edge_report_markdown(results, n_trials=10, config={})
    assert "H1" in md
    assert "кандидат" in md.lower() or "подтвержд" in md.lower()
