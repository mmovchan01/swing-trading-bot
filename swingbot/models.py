"""Ридж-baseline, gradient boosting и purged walk-forward из спеки."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from swingbot.features import FEATURE_COLUMNS


def get_model(name: str, seed: int = 42):
    """Модель с медианным импутером; NaN не выбрасываются."""
    if name == "ridge":
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ]
        )
        return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
    if name == "hgb":
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "hgb",
                    HistGradientBoostingRegressor(
                        max_depth=3,
                        learning_rate=0.05,
                        max_iter=200,
                        min_samples_leaf=40,
                        random_state=seed,
                    ),
                ),
            ]
        )
        return pipe
    raise ValueError(f"Неизвестная модель: {name}")


@dataclass
class PurgedWalkForward:
    """Walk-forward: train N лет, test M месяцев, purge между ними."""

    train_years: int = 3
    test_months: int = 6
    purge_days: int = 15

    def split(self, dates: pd.Series | pd.DatetimeIndex):
        dates = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates).unique())).sort_values()
        start, end = dates.min(), dates.max()
        folds = []
        purge = pd.offsets.BDay(self.purge_days)
        test_start = start + pd.DateOffset(years=self.train_years) + purge
        while test_start + pd.DateOffset(months=self.test_months) <= end + pd.Timedelta(days=30):
            test_end = test_start + pd.DateOffset(months=self.test_months)
            train_mask = dates < (test_start - purge)
            test_mask = (dates >= test_start) & (dates < test_end)
            if train_mask.sum() >= 250 and test_mask.sum() >= 20:
                folds.append((np.flatnonzero(train_mask), np.flatnonzero(test_mask)))
            test_start = test_end
        return folds


def predict_scores(model, panel: pd.DataFrame) -> pd.DataFrame:
    """Скор = кросс-секционный перцентиль предсказания в [-1, 1]."""
    out = panel.copy()
    X = out[FEATURE_COLUMNS].astype(float)
    pred = model.predict(X)
    out["pred"] = pred
    out["score"] = out.groupby("date", sort=False)["pred"].transform(_rank_to_score)
    return out


def _rank_to_score(s: pd.Series) -> pd.Series:
    n = int(s.notna().sum())
    if n <= 1:
        return s.where(s.isna(), 0.0)
    ranked = s.rank(method="average")
    return 2.0 * (ranked - 1.0) / (n - 1.0) - 1.0
