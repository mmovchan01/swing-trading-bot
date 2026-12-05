"""Тесты загрузки стендов и фильтра выбросов."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swingbot.universe import clip_returns, desplit_panel, load_wide


def _write_csv(dirpath, ticker, dates, closes, volume=None):
    volume = volume if volume is not None else [1_000_000] * len(dates)
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": closes,
            "High": np.asarray(closes) * 1.01,
            "Low": np.asarray(closes) * 0.99,
            "Close": closes,
            "Volume": volume,
        }
    )
    df.to_csv(dirpath / f"{ticker}.csv", index=False)


def test_load_wide_builds_close_panel(tmp_path):
    dates = pd.bdate_range("2010-01-04", periods=300)
    _write_csv(tmp_path, "AAA", dates, np.linspace(10, 20, 300))
    _write_csv(tmp_path, "BBB", dates, np.linspace(30, 40, 300))
    panel = load_wide(tmp_path, min_days=200)
    assert list(panel.columns) == ["AAA", "BBB"]
    assert panel.index.is_monotonic_increasing
    assert panel.notna().all().all()


def test_load_wide_drops_short_series(tmp_path):
    dates = pd.bdate_range("2010-01-04", periods=300)
    _write_csv(tmp_path, "AAA", dates, np.linspace(10, 20, 300))
    _write_csv(tmp_path, "SHORT", dates[:100], np.ones(100) * 5)
    panel = load_wide(tmp_path, min_days=200)
    assert "SHORT" not in panel.columns


def test_load_wide_keeps_nan_after_listing_ends(tmp_path):
    d1 = pd.bdate_range("2010-01-04", periods=300)
    d2 = d1[:200]
    _write_csv(tmp_path, "AAA", d1, np.linspace(10, 20, 300))
    _write_csv(tmp_path, "DEAD", d2, np.linspace(5, 4, 200))
    panel = load_wide(tmp_path, min_days=150)
    assert panel["DEAD"].notna().sum() == 200
    assert panel["DEAD"].isna().sum() == 100


def test_clip_returns_marks_extreme_values():
    r = pd.Series([0.01, 0.02, 0.9, -1.2, 0.0])
    clipped = clip_returns(r, limit=0.5)
    assert clipped.iloc[2] != clipped.iloc[2]  # NaN
    assert clipped.iloc[3] != clipped.iloc[3]
    assert clipped.iloc[0] == pytest.approx(0.01)


def test_load_wide_empty_dir_raises(tmp_path):
    with pytest.raises(ValueError):
        load_wide(tmp_path, min_days=100)


def test_load_wide_handles_bad_rows(tmp_path):
    dates = pd.bdate_range("2010-01-04", periods=300)
    closes = np.linspace(10, 20, 300)
    df = pd.DataFrame({"Date": dates, "Close": closes, "Volume": 1e6})
    df.loc[5, "Close"] = np.nan
    df.to_csv(tmp_path / "AAA.csv", index=False)
    panel = load_wide(tmp_path, min_days=200)
    assert panel["AAA"].notna().sum() == 299


def test_desplit_masks_reverse_split_jumps(tmp_path):
    dates = pd.bdate_range("2010-01-04", periods=300)
    closes = np.full(300, 1.0)
    closes[250] = 100.0  # реверс-сплит 1:100
    _write_csv(tmp_path, "SPLIT", dates, closes)
    panel = load_wide(tmp_path, min_days=200)
    assert panel["SPLIT"].iloc[250] != panel["SPLIT"].iloc[250]  # NaN
    assert panel["SPLIT"].iloc[249] == 1.0


def test_desplit_keeps_normal_returns():
    panel = pd.DataFrame({"A": [100.0, 101.0, 102.0, 100.0]},
                         index=pd.bdate_range("2010-01-04", periods=4))
    out = desplit_panel(panel)
    pd.testing.assert_frame_equal(out, panel)


def test_load_wide_handles_reverse_chronological_csv(tmp_path):
    """QSTK и подобные датасеты хранят строки от новых к старым."""
    dates = pd.bdate_range("2010-01-04", periods=300)
    closes = np.linspace(10, 20, 300)
    df = pd.DataFrame({"Date": dates[::-1], "Close": closes[::-1]})
    df.to_csv(tmp_path / "REV.csv", index=False)
    panel = load_wide(tmp_path, min_days=200)
    assert panel.index.is_monotonic_increasing
    assert panel["REV"].iloc[0] == pytest.approx(10.0)
    assert panel["REV"].iloc[-1] == pytest.approx(20.0)
