"""Сквозной прогон: признаки → модель → веса → бэктест → отчёт.

Валидация — purged walk-forward. Модель каждого фолда обучается только на
train-дате фолда; веса и доходности — на test-участке. Дефолты фиксированы:
подгонки под тест нет, поэтому DSR считается с n_trials=8 (две модели ×
четыре разумных конфига).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from swingbot.backtest import backtest, build_weights
from swingbot.features import FEATURE_COLUMNS, build_features
from swingbot.labels import make_labels
from swingbot.metrics import summarize
from swingbot.models import PurgedWalkForward, get_model, predict_scores
from swingbot.report import write_report


@dataclass
class PipelineConfig:
    model: str = "ridge"
    horizon: int = 10
    train_years: int = 3
    test_months: int = 6
    purge_days: int = 15
    n_long: int = 3
    n_short: int = 3
    rebalance_every: int = 5
    cost_bps: float = 10.0
    max_weight: float = 0.25
    seed: int = 42
    n_trials: int = 8
    fast: bool = False
    universe: list[str] = field(default_factory=list)


def _prepare(prices: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = build_features(prices)
    labeled = make_labels(features, pt_mult=2.0, sl_mult=2.0, horizon=cfg.horizon)
    labeled = labeled.sort_values(["ticker", "date"]).reset_index(drop=True)
    labeled["ret"] = labeled.groupby("ticker", sort=False)["close"].pct_change()
    return features, labeled


def _rebalance_scores(scores: pd.DataFrame, every: int) -> pd.DataFrame:
    dates = pd.DatetimeIndex(sorted(scores["date"].unique()))
    keep = dates[::every]
    return scores[scores["date"].isin(keep)]


def run_research(
    prices: pd.DataFrame,
    out_dir: str | Path,
    cfg: PipelineConfig | None = None,
    title: str = "Swing-стратегия v0",
) -> dict:
    cfg = cfg or PipelineConfig()
    features, labeled = _prepare(prices, cfg)
    dates = pd.DatetimeIndex(sorted(labeled["date"].unique()))
    cv = PurgedWalkForward(train_years=cfg.train_years, test_months=cfg.test_months,
                           purge_days=cfg.purge_days)
    folds = cv.split(dates)

    all_scores = []
    fold_rows = []
    for k, (tr_idx, te_idx) in enumerate(folds, start=1):
        tr_dates = set(dates[tr_idx])
        te_dates = set(dates[te_idx])
        train = labeled[labeled["date"].isin(tr_dates)].dropna(
            subset=FEATURE_COLUMNS + ["fwd_ret"]
        )
        test = labeled[labeled["date"].isin(te_dates)].dropna(subset=FEATURE_COLUMNS)
        if train.empty or test.empty or len(train) < 200:
            continue
        model = get_model(cfg.model, seed=cfg.seed)
        model.fit(train[FEATURE_COLUMNS].astype(float), train["fwd_ret"].astype(float))
        scored = predict_scores(model, test)
        scored["fold"] = k
        all_scores.append(scored)

        fold_test = test.copy()
        fold_test["pred"] = scored["pred"].to_numpy()
        fold_test["score"] = scored["score"].to_numpy()
        weights_f = build_weights(
            _rebalance_scores(fold_test, cfg.rebalance_every),
            n_long=cfg.n_long, n_short=cfg.n_short,
            max_weight=cfg.max_weight,
            vol=fold_test[["date", "ticker", "vol_20"]],
        )
        res_f = backtest(
            weights_f, fold_test[["date", "ticker", "ret"]],
            rebalance_every=cfg.rebalance_every, cost_bps=cfg.cost_bps,
        )
        fold_rows.append(
            {
                "fold": k,
                "train": f"{dates[tr_idx].min():%Y-%m-%d}–{dates[tr_idx].max():%Y-%m-%d}",
                "test": f"{dates[te_idx].min():%Y-%m-%d}–{dates[te_idx].max():%Y-%m-%d}",
                "sharpe": summarize(res_f.returns.dropna()).get("sharpe", 0.0),
            }
        )

    if not all_scores:
        raise RuntimeError(
            "Walk-forward не дал ни одного фолда: мало данных. Нужно ≥ "
            f"{cfg.train_years + cfg.test_months} лет истории."
        )

    oos = pd.concat(all_scores, ignore_index=True).sort_values(["date", "ticker"])
    weights = build_weights(
        _rebalance_scores(oos, cfg.rebalance_every),
        n_long=cfg.n_long, n_short=cfg.n_short,
        max_weight=cfg.max_weight, vol=oos[["date", "ticker", "vol_20"]],
    )

    oos_dates = pd.DatetimeIndex(sorted(oos["date"].unique()))
    prices_oos = labeled[labeled["date"].isin(set(oos_dates))][["date", "ticker", "ret"]]
    result = backtest(weights, prices_oos, rebalance_every=cfg.rebalance_every,
                      cost_bps=cfg.cost_bps)

    stats = summarize(result.returns.dropna(), cost_bps=cfg.cost_bps)
    stats["turnover"] = float(result.turnover.mean())
    stats["dsr"] = _dsr(result.returns.dropna(), cfg.n_trials)

    bench = _benchmarks(prices_oos, oos_dates, cfg.cost_bps)
    spy_close = labeled[labeled["date"].isin(set(oos_dates))].pivot_table(
        index="date", columns="ticker", values="close"
    )
    curves = pd.DataFrame(
        {
            "date": oos_dates,
            "strategy": result.equity.reindex(oos_dates).to_numpy(),
        }
    )
    for name, series in (("spy", bench["curves"]["spy"]), ("ew", bench["curves"]["ew"])):
        curves[name] = series.reindex(oos_dates).to_numpy()

    config_rows = {
        "model": cfg.model,
        "horizon_days": cfg.horizon,
        "train_years": cfg.train_years,
        "test_months": cfg.test_months,
        "purge_days": cfg.purge_days,
        "rebalance_every": cfg.rebalance_every,
        "cost_bps": cfg.cost_bps,
        "long/short": f"{cfg.n_long}/{cfg.n_short}",
        "universe": ",".join(sorted(prices["ticker"].unique())),
        "n_trials": cfg.n_trials,
        "period": f"{oos_dates.min():%Y-%m-%d} … {oos_dates.max():%Y-%m-%d}",
        "spy_close_last": round(float(spy_close.iloc[-1].mean()), 2),
    }

    out_dir = Path(out_dir)
    write_report(
        out_dir=out_dir,
        stats=stats,
        benchmark_stats=bench["stats"],
        curves=curves,
        config=config_rows,
        folds=fold_rows,
        title=title,
    )
    return {"stats": stats, "benchmarks": bench["stats"], "folds": fold_rows, "out_dir": out_dir}


def _dsr(returns: pd.Series, n_trials: int) -> float:
    from swingbot.metrics import deflated_sharpe

    return deflated_sharpe(returns, n_trials=n_trials)


def _benchmarks(prices_oos: pd.DataFrame, oos_dates: pd.DatetimeIndex, cost_bps: float) -> dict:
    ret_wide = prices_oos.pivot_table(index="date", columns="ticker", values="ret",
                                      aggfunc="first").reindex(oos_dates).fillna(0.0)
    curves, stats = {}, {}
    # buy&hold SPY: покупаем в первый день OOS, издержки один раз
    if "SPY" in ret_wide.columns:
        r = ret_wide["SPY"].copy()
        r.iloc[0] -= cost_bps / 10_000.0
        curves["spy"] = (1.0 + r).cumprod()
        stats["spy"] = summarize(r, cost_bps)
    else:
        ew0 = ret_wide.mean(axis=1)
        curves["spy"] = (1.0 + ew0).cumprod()
        stats["spy"] = summarize(ew0, cost_bps)
    # равновесный портфель: 1/N, издержки на начальную аллокацию
    ew = ret_wide.mean(axis=1).copy()
    ew.iloc[0] -= cost_bps / 10_000.0
    curves["ew"] = (1.0 + ew).cumprod()
    stats["ew"] = summarize(ew, cost_bps)
    return {"curves": curves, "stats": stats}
