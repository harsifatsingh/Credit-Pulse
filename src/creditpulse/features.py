from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureSpec:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    categories: dict[str, tuple[str, ...]]
    means: dict[str, float]
    stds: dict[str, float]

    @property
    def feature_names(self) -> tuple[str, ...]:
        one_hot_names: list[str] = []
        for column in self.categorical:
            one_hot_names.extend(f"{column}={value}" for value in self.categories[column])
        return (*self.numeric, *one_hot_names)


def infer_feature_spec(
    frame: pd.DataFrame,
    numeric: Iterable[str],
    categorical: Iterable[str],
) -> FeatureSpec:
    numeric_tuple = tuple(numeric)
    categorical_tuple = tuple(categorical)
    missing = set(numeric_tuple + categorical_tuple) - set(frame.columns)
    if missing:
        raise ValueError(f"missing feature columns: {sorted(missing)}")

    means = {column: float(frame[column].mean()) for column in numeric_tuple}
    stds = {
        column: float(frame[column].std(ddof=0)) if float(frame[column].std(ddof=0)) > 0 else 1.0
        for column in numeric_tuple
    }
    categories = {
        column: tuple(sorted(str(value) for value in frame[column].dropna().unique()))
        for column in categorical_tuple
    }
    return FeatureSpec(
        numeric=numeric_tuple,
        categorical=categorical_tuple,
        categories=categories,
        means=means,
        stds=stds,
    )


def transform_features(frame: pd.DataFrame, spec: FeatureSpec) -> np.ndarray:
    columns: list[np.ndarray] = []
    for column in spec.numeric:
        values = frame[column].astype(float).to_numpy()
        columns.append((values - spec.means[column]) / spec.stds[column])

    for column in spec.categorical:
        values = frame[column].astype(str).to_numpy()
        for category in spec.categories[column]:
            columns.append((values == category).astype(float))

    matrix = np.column_stack(columns)
    if np.isnan(matrix).any():
        raise ValueError("feature matrix contains NaN values")
    return matrix

