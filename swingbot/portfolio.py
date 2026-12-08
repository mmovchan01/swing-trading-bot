"""Портфели гипотез и расчёт доходности net-of-costs.

Исполнение: вес, выставленный по данным до t, применяется к доходности t → t+1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_GROSS = 1.0


@dataclass
class StrategyResult:
    returns: pd.Series
    costs: pd.Series
    gross_returns: pd.Series
    turnover: pd.Series
    equity: pd.Series
    weights: pd.DataFrame


def equal_weights_from_gate(gate: pd.DataFrame) -> pd.DataFrame:
    """H1: равные веса среди активов в тренде; нет трендов — весь кэш."""
    n_on = gate.fillna(0.0).sum(axis=1)
    weights = gate.fillna(0.0).div(n_on.where(n_on > 0, np.nan), axis=0).fillna(0.0)
    return weights.clip(-MAX_GROSS, MAX_GROSS)


def top_bottom_weights(
    signal_row: pd.Series,
    k: int = 5,
    vol: pd.Series | None = None,
) -> pd.Series:
    """Долларово-нейтральный портфель: K лучших лонг, K худших шорт.

    Внутри стороны — обратная волатильность (если передана), по 50% gross.
    """
    valid = signal_row.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=signal_row.index)

    ranked = valid.sort_values(ascending=False)
    n_side = min(int(k), len(ranked) // 2)
    if n_side == 0:
        return pd.Series(0.0, index=signal_row.index)

    longs = ranked.head(n_side)
    shorts = ranked.tail(n_side)

    weights = pd.Series(0.0, index=signal_row.index)

    def _side(idx: pd.Index, sign: float) -> None:
        if vol is not None:
            v = vol.reindex(idx).astype(float)
            iv = (1.0 / v.where(v > 0, np.nan)).fillna(1.0)
        else:
            iv = pd.Series(1.0, index=idx)
        share = iv / iv.sum()
        for ticker, w in share.items():
            weights[ticker] = sign * 0.5 * float(w)

    _side(longs.index, +1.0)
    _side(shorts.index, -1.0)
    return weights


def build_weights(
    signals: pd.DataFrame,
    mode: str,
    rebalance_mask: pd.Series,
    vol: pd.DataFrame | None = None,
    k: int = 5,
) -> pd.DataFrame:
    """Построить матрицу весов по датам ребаланса; между — держим."""
    weights = pd.DataFrame(np.nan, index=signals.index, columns=signals.columns)
    for date in signals.index[rebalance_mask.reindex(signals.index).fillna(False)]:
        row = signals.loc[date]
        if mode == "gate":
            w = equal_weights_from_gate(row.to_frame().T).iloc[0]
        else:
            v = vol.loc[date] if vol is not None and date in vol.index else None
            w = top_bottom_weights(row, k=k, vol=v)
        weights.loc[date] = w

    weights = weights.ffill().fillna(0.0)
    gross = weights.abs().sum(axis=1)
    over = gross > MAX_GROSS
    if over.any():
        weights.loc[over] = weights.loc[over].div(gross[over], axis=0)
    return weights


def run_strategy(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    cost_bps: float = 10.0,
) -> StrategyResult:
    """Доходность стратегии: w(t) · r(t+1), издержки на оборот."""
    # Позиция держится до следующего изменения весов: ffill, а не fillna(0),
    # иначе молчаливая «перекладка» в ноль на следующем баре.
    w = (
        weights.reindex(index=prices.index, columns=prices.columns)
        .ffill()
        .fillna(0.0)
    )
    close_ret = prices.pct_change()

    # Оборот считаем по весам в момент t (изменение с t-1), издержки — в этот день.
    # build_weights держит веса между ребалансами, поэтому оборот здесь честный:
    # после входа и до выхода он нулевой, а не «перекладка каждый день».
    traded = w.diff().abs().sum(axis=1)
    traded.iloc[0] = w.iloc[0].abs().sum().sum()
    costs = traded * cost_bps / 10_000.0

    gross = (w.shift(1).fillna(0.0) * close_ret.fillna(0.0)).sum(axis=1)
    net = gross - costs
    return StrategyResult(
        returns=net,
        costs=costs,
        gross_returns=gross,
        turnover=traded,
        equity=(1.0 + net).cumprod(),
        weights=w,
    )
