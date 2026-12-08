"""Оценка: IC, walk-forward с purge, доля положительных фолдов, вердикт."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from swingbot.metrics import deflated_sharpe, summarize

PURGE_DAYS = 30
MIN_TEST_DAYS = 40


def information_coefficient(signals: pd.DataFrame, forward: pd.DataFrame) -> float:
    """Средний по датам Spearman между сигналом и будущей доходностью."""
    common_idx = signals.index.intersection(forward.index)
    common_cols = signals.columns.intersection(forward.columns)
    if len(common_idx) == 0 or len(common_cols) == 0:
        return float("nan")

    ics = []
    for date in common_idx:
        s = signals.loc[date, common_cols]
        f = forward.loc[date, common_cols]
        mask = s.notna() & f.notna()
        if mask.sum() < 3 or s[mask].nunique() < 2:
            continue
        ic = spearmanr(s[mask], f[mask]).statistic
        if np.isfinite(ic):
            ics.append(ic)
    return float(np.mean(ics)) if ics else float("nan")


def walk_forward_windows(
    dates: pd.DatetimeIndex,
    test_months: int = 6,
    purge_days: int = PURGE_DAYS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Расширяющееся окно train → test, без пересечений и с purge."""
    dates = pd.DatetimeIndex(sorted(dates))
    if len(dates) < 100:
        return []
    # первый фолд: train — половина ряда, дальше расширяем
    start_test = dates[int(len(dates) * 0.5)]
    folds = []
    purge = pd.offsets.BDay(purge_days)
    test_start = start_test
    end = dates[-1]
    while test_start + pd.DateOffset(months=test_months) <= end + pd.Timedelta(days=31):
        test_end = test_start + pd.DateOffset(months=test_months)
        train_mask = dates < (test_start - purge)
        test_mask = (dates >= test_start) & (dates < test_end)
        if train_mask.sum() >= 250 and test_mask.sum() >= MIN_TEST_DAYS:
            folds.append((np.flatnonzero(train_mask), np.flatnonzero(test_mask)))
        test_start = test_end
    return folds


def _sharpe(returns: pd.Series) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 5 or r.std(ddof=1) < 1e-12:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(252))


def fold_sharpe_share(returns: pd.Series, folds: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Доля фолдов (по test-участку) с положительным Sharpe."""
    if not folds:
        return 0.0
    dates = returns.index
    scores = []
    for _, te in folds:
        seg = returns.reindex(dates[te])
        scores.append(_sharpe(seg))
    return float(np.mean([s > 0 for s in scores]))


def evaluate_strategy(
    returns: pd.Series,
    signals: pd.DataFrame,
    forward: pd.DataFrame,
    n_trials: int,
    cost_bps: float = 10.0,
) -> dict:
    """Собрать метрики одной гипотезы на одном периоде."""
    r = pd.Series(returns).dropna()
    stats = summarize(r, cost_bps=cost_bps)
    stats["ic"] = information_coefficient(signals, forward)
    stats["dsr"] = deflated_sharpe(r, n_trials=max(n_trials, 1))
    stats["turnover"] = float(stats.get("turnover", 0.0))
    return stats


def evidence_verdict(
    sharpe: float,
    dsr: float,
    fold_share: float,
    fresh_sign_ok: bool,
    sharpe_min: float = 0.5,
    dsr_min: float = 0.95,
    fold_min: float = 0.6,
) -> dict:
    """Вердикт по четырём условиям спеки. Все обязательны."""
    reasons = []
    if not sharpe > sharpe_min:
        reasons.append(f"Sharpe {sharpe:.2f} ≤ {sharpe_min}")
    if not dsr >= dsr_min:
        reasons.append(f"DSR {dsr:.3f} < {dsr_min}")
    if not fold_share >= fold_min:
        reasons.append(f"доля фолдов {fold_share:.0%} < {fold_min:.0%}")
    if not fresh_sign_ok:
        reasons.append("знак эффекта не подтверждён на свежих данных")
    return {"passed": not reasons, "reasons": reasons}
