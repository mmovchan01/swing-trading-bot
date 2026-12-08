"""Метрики стратегии и Deflated Sharpe Ratio.

Формулы — как в спеке (Bailey & López de Prado, 2014).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    r = pd.Series(returns).dropna()
    if r.empty:
        return 0.0
    total = float((1.0 + r).prod())
    years = len(r) / periods_per_year
    if years <= 0 or total <= 0:
        return 0.0
    return float(total ** (1.0 / years) - 1.0)


def annualized_vol(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return 0.0
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(
    returns: pd.Series,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    r = pd.Series(returns).dropna() - risk_free / periods_per_year
    if len(r) < 2:
        return 0.0
    std = float(r.std(ddof=1))
    if std < 1e-12:
        return 0.0
    return float(r.mean() / std * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return 0.0
    downside = r[r < 0]
    if downside.empty:
        return float("inf") if r.mean() > 0 else 0.0
    dd = float(np.sqrt((downside**2).mean()))
    if dd < 1e-12:
        return 0.0
    return float(r.mean() / dd * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    e = pd.Series(equity).dropna().astype(float)
    if e.empty:
        return 0.0
    peak = e.cummax()
    return float((e / peak - 1.0).min())


def calmar(
    returns: pd.Series,
    mdd: float | None = None,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    if mdd is None:
        equity = (1.0 + pd.Series(returns).fillna(0.0)).cumprod()
        mdd = max_drawdown(equity)
    if mdd is None or abs(mdd) < 1e-12:
        return 0.0
    return float(annualized_return(returns, periods_per_year) / abs(mdd))


def deflated_sharpe(
    returns: pd.Series,
    n_trials: int = 1,
    trial_sharpe_std: float | None = None,
    euler_gamma: float = 0.5772156649,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Deflated Sharpe Ratio: вероятность, что SR реален после множественных испытаний."""
    r = pd.Series(returns).dropna().astype(float)
    TRADING_DAYS = periods_per_year  # локальная подмена для крипты (365)
    T = len(r)
    if T < 10:
        return 0.0
    sr = float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if r.std(ddof=1) > 0 else 0.0
    sr_daily = sr / np.sqrt(TRADING_DAYS)
    n_trials = max(int(n_trials), 1)
    if n_trials == 1:
        sr0_daily = 0.0
        variance_term = 0.0
    else:
        if trial_sharpe_std is None:
            variance_term = 1.0 / TRADING_DAYS
        else:
            variance_term = (trial_sharpe_std**2) / TRADING_DAYS
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr0 = np.sqrt(max(variance_term, 1e-12)) * ((1 - euler_gamma) * z1 + euler_gamma * z2)
        sr0_daily = float(sr0)

    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurt()) + 3.0
    denom = 1.0 - skew * sr_daily + (kurt - 1.0) / 4.0 * sr_daily**2
    if denom <= 0:
        return 0.0
    z = (sr_daily - sr0_daily) * np.sqrt(T - 1) / np.sqrt(denom)
    return float(norm.cdf(z))


def summarize(
    returns: pd.Series,
    cost_bps: float = 10.0,
    periods_per_year: int = TRADING_DAYS,
    n_trials: int = 8,
) -> dict:
    r = pd.Series(returns).dropna()
    equity = (1.0 + r).cumprod()
    mdd = max_drawdown(equity)
    return {
        "cagr": annualized_return(r, periods_per_year),
        "vol": annualized_vol(r, periods_per_year),
        "sharpe": sharpe(r, periods_per_year=periods_per_year),
        "sortino": sortino(r, periods_per_year),
        "max_dd": mdd,
        "calmar": calmar(r, mdd, periods_per_year),
        "hit_rate": float((r > 0).mean()) if len(r) else 0.0,
        "n_days": int(len(r)),
        "dsr": deflated_sharpe(r, n_trials=n_trials, periods_per_year=periods_per_year),
        "cost_bps": cost_bps,
    }
