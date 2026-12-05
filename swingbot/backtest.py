"""Портфельные веса, издержки и P&L по контракту спеки.

Исполнение: веса из даты t применяются к доходностям t+1, поэтому признаки
и скоры даты t не содержат информации из будущего.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def build_weights(
    scores: pd.DataFrame,
    n_long: int = 3,
    n_short: int = 3,
    max_weight: float = 0.25,
    max_net: float = 0.5,
    vol: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Веса long/short: по 50% gross на сторону, внутри — обратная волатильность.

    Возвращает long-формат (date, ticker, weight). Σ|w| ≤ 1, |w| ≤ max_weight.
    """
    empty = pd.DataFrame(columns=["date", "ticker", "weight"])
    if scores is None or scores.empty:
        return empty

    frame = scores.dropna(subset=["score"]).copy()
    if frame.empty:
        return empty

    # Скоры могут уже содержать vol_20 (pipeline передаёт панель целиком):
    # убираем, чтобы merge не создал vol_20_x/vol_20_y.
    frame = frame.drop(columns=["vol_20"], errors="ignore")
    if vol is not None and not vol.empty:
        frame = frame.merge(
            vol[["date", "ticker", "vol_20"]].drop_duplicates(["date", "ticker"]),
            on=["date", "ticker"],
            how="left",
        )
    else:
        frame["vol_20"] = np.nan

    safe_vol = frame["vol_20"].where(frame["vol_20"] > 0, np.nan)
    frame["iv"] = (1.0 / safe_vol).fillna(1.0)

    rows = []
    for date, group in frame.groupby("date", sort=True):
        longs = group[group["score"] > 0].sort_values("score", ascending=False)
        shorts = group[group["score"] < 0].sort_values("score", ascending=True)

        n_l = min(int(n_long), len(longs))
        n_s = min(int(n_short), len(shorts))
        if n_l + n_s == 0:
            rows.append(
                pd.DataFrame(
                    {"date": [date], "ticker": [group["ticker"].iloc[0]], "weight": [0.0]}
                )
            )
            continue

        weights: dict[str, float] = {}
        if n_l > 0:
            chosen = longs.head(n_l)
            share = chosen["iv"] / chosen["iv"].sum()
            side = 0.5 if n_s > 0 else 1.0
            for ticker, w in zip(chosen["ticker"], share * side):
                weights[str(ticker)] = weights.get(str(ticker), 0.0) + float(w)
        if n_s > 0:
            chosen = shorts.head(n_s)
            share = chosen["iv"] / chosen["iv"].sum()
            side = 0.5 if n_l > 0 else 1.0
            for ticker, w in zip(chosen["ticker"], share * side):
                weights[str(ticker)] = weights.get(str(ticker), 0.0) - float(w)

        weights = _cap_and_rescale(weights, max_weight, max_net, mixed=n_l > 0 and n_s > 0)
        rows.append(
            pd.DataFrame(
                {"date": date, "ticker": list(weights), "weight": list(weights.values())}
            )
        )

    result = pd.concat(rows, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"])
    result["ticker"] = result["ticker"].astype(str)
    result["weight"] = result["weight"].astype(float)
    return result.sort_values(["date", "ticker"]).reset_index(drop=True)


def _cap_and_rescale(
    weights: dict[str, float],
    max_weight: float,
    max_net: float,
    mixed: bool = True,
) -> dict:
    """Cap на имя и gross ≤ 1; для смешанного портфеля поджимаем net."""
    w = dict(weights)
    for _ in range(8):
        w = {k: float(np.clip(v, -max_weight, max_weight)) for k, v in w.items()}
        gross = sum(abs(v) for v in w.values())
        if gross > 1.0:
            w = {k: v / gross for k, v in w.items()}
        net = sum(w.values())
        if mixed and abs(net) > max_net and len(w) > 0:
            shift = (abs(net) - max_net) / len(w)
            w = {k: (v - shift if net > 0 else v + shift) for k, v in w.items()}
            continue
        gross = sum(abs(v) for v in w.values())
        if gross > 1.0:
            w = {k: v / gross for k, v in w.items()}
        break
    return w


@dataclass
class BacktestResult:
    returns: pd.Series
    costs: pd.Series
    gross_returns: pd.Series
    turnover: pd.Series
    equity: pd.Series
    weights: pd.DataFrame


def backtest(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    rebalance_every: int = 5,
    cost_bps: float = 10.0,
) -> BacktestResult:
    """Доходность портфеля net-of-costs.

    prices: long-таблица (date, ticker, ret). Веса даты t применяются к ret t+1.
    Между ребалансами веса держатся; издержки = оборот × bps.
    """
    dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    tickers = sorted(prices["ticker"].astype(str).unique())
    ret_matrix = (
        prices.assign(ticker=prices["ticker"].astype(str))
        .pivot_table(index="date", columns="ticker", values="ret", aggfunc="first")
        .reindex(index=dates, columns=tickers)
        .fillna(0.0)
    )

    if weights is None or weights.empty:
        zero = pd.Series(0.0, index=dates)
        return BacktestResult(zero, zero, zero, zero, pd.Series(1.0, index=dates),
                              pd.DataFrame(0.0, index=dates, columns=tickers))

    weight_matrix = (
        weights.assign(ticker=weights["ticker"].astype(str))
        .pivot_table(index="date", columns="ticker", values="weight", aggfunc="sum")
        .reindex(index=dates, columns=tickers)
        .fillna(0.0)
    )

    held = pd.DataFrame(0.0, index=dates, columns=tickers)
    prev = pd.Series(0.0, index=tickers)
    turnover_list = []
    for i, date in enumerate(dates):
        target = weight_matrix.loc[date] if i % rebalance_every == 0 else prev
        turnover_list.append(float((target - prev).abs().sum()))
        held.loc[date] = target
        prev = target

    turnover = pd.Series(turnover_list, index=dates)
    gross = (held.shift(1) * ret_matrix).sum(axis=1).fillna(0.0)
    gross.iloc[0] = 0.0
    costs = turnover * cost_bps / 10_000.0
    net = gross - costs
    equity = (1.0 + net).cumprod()

    return BacktestResult(
        returns=net,
        costs=costs,
        gross_returns=gross,
        turnover=turnover,
        equity=equity,
        weights=held,
    )
