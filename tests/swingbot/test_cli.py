"""Тесты CLI: demo без сети, run на локальной папке, отсутствие данных."""

from __future__ import annotations

import pandas as pd
import pytest

from swingbot.cli import main
from swingbot.data_sources import make_synthetic


def test_demo_creates_report(tmp_path):
    code = main(
        [
            "demo",
            "--out",
            str(tmp_path / "demo"),
            "--years",
            "6",
            "--train-years",
            "2",
            "--seed",
            "3",
            "--tickers",
            "SPY,QQQ,IWM,TLT,GLD,EEM,EFA,XLF",
            "--fast",
        ]
    )
    assert code == 0
    assert (tmp_path / "demo" / "report.md").exists()
    assert (tmp_path / "demo" / "equity.png").exists()


def test_run_on_local_csv(tmp_path):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    df = make_synthetic(["SPY", "QQQ", "IWM", "TLT", "GLD", "EEM", "EFA", "XLF"],
                        start="2018-01-02", years=5, seed=2)
    df.to_csv(data_dir / "panel.csv", index=False)
    out = tmp_path / "out"
    code = main(["run", "--data-dir", str(data_dir), "--out", str(out),
                 "--train-years", "2", "--test-months", "6", "--fast"])
    assert code == 0
    assert (out / "report.md").exists()


def test_run_missing_dir_returns_error(tmp_path):
    code = main(["run", "--data-dir", str(tmp_path / "nope"), "--out", str(tmp_path / "o")])
    assert code == 2


def test_run_empty_dir_returns_error(tmp_path):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    code = main(["run", "--data-dir", str(data_dir), "--out", str(tmp_path / "o")])
    assert code == 2


def test_invalid_cost_bps_rejected(tmp_path):
    with pytest.raises(SystemExit):
        main(["demo", "--out", str(tmp_path / "d"), "--cost-bps", "-1"])
