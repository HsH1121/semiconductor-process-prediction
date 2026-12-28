"""Fit only on the current training partition, including during the final refit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .dataset import DatasetConfig
from .xgb import XGBInputs


def fit_inputs(cfg: DatasetConfig, frame: pd.DataFrame, name: str) -> ColumnTransformer | XGBInputs:
    if name == "xgboost":
        return XGBInputs(cfg.categorical_inputs).fit(frame[cfg.inputs])
    parts = []
    if cfg.numeric_inputs:
        numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        parts.append(("numeric", numeric, cfg.numeric_inputs))
    if cfg.categorical_inputs:
        categorical = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
        )
        parts.append(("categorical", categorical, cfg.categorical_inputs))
    return ColumnTransformer(parts).fit(frame[cfg.inputs])


def check_size(cfg: DatasetConfig, fit: pd.DataFrame, max_rows: int) -> int:
    # A wafer ID mistaken for equipment can turn a modest CSV into an n² allocation.
    width = len(cfg.numeric_inputs) + sum(fit[c].nunique() for c in cfg.categorical_inputs)
    if max_rows * width > 50_000_000:
        raise ValueError(f"원-핫 변환 후 {width}열입니다. 식별자·범주 수를 확인하세요 (밀집 배열 5천만 값 한도).")
    return width


def transform(cfg: DatasetConfig, encoder: ColumnTransformer | XGBInputs, frame: pd.DataFrame,
              stage: str, notices: list[str]) -> np.ndarray:
    if cfg.categorical_inputs:
        if isinstance(encoder, XGBInputs):
            categories = [encoder.categories_[c] for c in cfg.categorical_inputs]
        else:
            categories = encoder.named_transformers_["categorical"][-1].categories_
        for col, known in zip(cfg.categorical_inputs, categories):
            unseen = frame[col].notna() & ~frame[col].isin(known)
            if unseen.any():
                notices.append(f"{stage} · {col} 미등록 범주 {unseen.sum()}행 (원-핫 모두 0)")
    return encoder.transform(frame[cfg.inputs])
