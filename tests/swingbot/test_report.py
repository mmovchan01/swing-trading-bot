"""Тесты отчёта: файлы, обязательные секции, честность вывода."""

from __future__ import annotations

import numpy as np
import pandas as pd

from swingbot.report import render_markdown, write_report


def _stats(sharpe_value):
    return {
        "cagr": 0.08,
        "vol": 0.12,
        "sharpe": sharpe_value,
        "sortino": 0.9,
        "max_dd": -0.15,
        "calmar": 0.53,
        "hit_rate": 0.54,
        "n_days": 2000,
        "dsr": 0.97,
        "turnover": 0.4,
        "cost_bps": 10.0,
    }


def _curves(n=500):
    rng = np.random.default_rng(9)
    dates = pd.bdate_range("2019-01-01", periods=n)
    return pd.DataFrame(
        {
            "date": dates,
            "strategy": np.cumprod(1 + rng.normal(0.0002, 0.008, n)),
            "spy": np.cumprod(1 + rng.normal(0.0003, 0.009, n)),
            "ew": np.cumprod(1 + rng.normal(0.0001, 0.008, n)),
        }
    )


def test_markdown_has_required_sections():
    md = render_markdown(
        stats=_stats(0.7),
        benchmark_stats={"spy": _stats(0.5), "ew": _stats(0.3)},
        curves=_curves(),
        config={"universe": ["SPY", "QQQ"], "cost_bps": 10.0, "rebalance_every": 5},
        folds=[{"fold": 1, "train": "2016–2018", "test": "2019H1", "sharpe": 0.6}],
    )
    for section in ("## Итог", "## Метрики", "## Бенчмарки", "## Walk-forward", "## Ограничения"):
        assert section in md


def test_report_states_edge_not_confirmed_when_dsr_low():
    md = render_markdown(
        stats={**_stats(0.1), "dsr": 0.4},
        benchmark_stats={"spy": _stats(0.5), "ew": _stats(0.3)},
        curves=_curves(),
        config={"universe": ["SPY"], "cost_bps": 10.0, "rebalance_every": 5},
        folds=[],
    )
    assert "не подтверждён" in md.lower()


def test_write_report_creates_files(tmp_path):
    md = write_report(
        out_dir=tmp_path,
        stats=_stats(0.0),
        benchmark_stats={"spy": _stats(0.4), "ew": _stats(0.2)},
        curves=_curves(),
        config={"universe": ["SPY", "QQQ"], "cost_bps": 10.0, "rebalance_every": 5},
        folds=[],
        title="Демо",
    )
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "equity.png").exists()
    assert md == (tmp_path / "report.md").read_text(encoding="utf-8")


def test_report_lists_limitations():
    md = render_markdown(
        stats=_stats(0.9),
        benchmark_stats={"spy": _stats(0.5), "ew": _stats(0.3)},
        curves=_curves(),
        config={"universe": ["SPY"], "cost_bps": 10.0, "rebalance_every": 5},
        folds=[],
    )
    assert "издерж" in md.lower()
    assert "прошл" in md.lower()
