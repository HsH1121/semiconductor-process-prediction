"""Inner cross-validation on the training partition. All indices are positional."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, TimeSeriesSplit

from .dataset import SEED, DatasetConfig


def _time_splits(training: pd.DataFrame, column: str, n: int):
    if column not in training:
        raise ValueError(f"교차 검증 시각 열 '{column}'이 없습니다.")
    times = pd.to_datetime(training[column], format="ISO8601", errors="coerce", utc=True)
    if times.isna().any():
        raise ValueError(f"교차 검증 시각 열 '{column}'에 결측 또는 형식 오류가 있습니다.")
    # Split unique instants, then expand each contiguous range to rows. Identical
    # times stay together even if their UTC offsets or original row order differ.
    codes, instants = pd.factorize(times, sort=True)
    if len(instants) <= n:
        raise ValueError(f"{n}분할 시계열 교차 검증에는 서로 다른 시각이 {n + 1}개 이상 필요합니다.")
    order = np.argsort(codes, kind="stable")
    ends = np.bincount(codes).cumsum()
    for fit, valid in TimeSeriesSplit(n_splits=n).split(instants):
        start = ends[fit[-1]]
        yield order[:start], order[start:ends[valid[-1]]]


def early_stop_rows(cfg: DatasetConfig, rows: pd.DataFrame) -> np.ndarray:
    """Positions (about 15%) that decide when a fixed MLP stops. Time and groups stay intact."""
    strategy = cfg.split.strategy
    share = 0.15
    if strategy == "time":
        codes, instants = pd.factorize(
            pd.to_datetime(rows[cfg.split.column], format="ISO8601", utc=True), sort=True)
        if len(instants) > 1:
            cut = max(1, np.sort(codes)[int(len(codes) * (1 - share))])
            return np.flatnonzero(codes >= cut)
    group = cfg.split.column if strategy == "group" else cfg.tuning.group_column if cfg.tuning else None
    keys = rows[group].to_numpy() if group else None
    if group is None or pd.isna(keys).any() or len(pd.unique(keys)) < 2:
        keys = np.arange(len(rows))
    return next(GroupShuffleSplit(1, test_size=share, random_state=SEED).split(rows, groups=keys))[1]


def inner_splits(cfg: DatasetConfig, training: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return deterministic fit/validation positions for training.iloc only."""
    if cfg.tuning is None:
        raise ValueError("교차 검증에는 튜닝 설정이 필요합니다.")
    n = cfg.tuning.folds
    strategy = cfg.split.strategy
    if strategy == "predefined" and cfg.split.column in training:
        if not training[cfg.split.column].isin(["train", "valid"]).all():
            raise ValueError("내부 교차 검증에는 지정된 train, valid 행만 사용할 수 있습니다.")
    group = cfg.split.column if strategy == "group" else cfg.tuning.group_column
    if strategy == "time":
        folds = list(_time_splits(training, cfg.split.column, n))
    elif group:
        if group not in training or training[group].isna().any():
            raise ValueError(f"교차 검증 그룹 열 '{group}'이 없거나 결측이 있습니다.")
        if training[group].nunique() < n:
            raise ValueError(f"{n}분할 교차 검증에는 서로 다른 그룹이 {n}개 이상 필요합니다.")
        folds = list(GroupKFold(n_splits=n).split(training, groups=training[group]))
    else:
        if len(training) < n:
            raise ValueError(f"{n}분할 교차 검증에는 학습 행이 {n}개 이상 필요합니다.")
        folds = list(KFold(n_splits=n, shuffle=True, random_state=SEED).split(training))

    for i, (fit, _) in enumerate(folds, 1):
        if len(fit) < 2:
            raise ValueError(f"교차 검증 {i}번째 학습 구간에 행이 2개 이상 필요합니다.")
        for name in cfg.inputs:
            if training[name].iloc[fit].isna().all():
                raise ValueError(f"교차 검증 {i}번째 학습 구간 입력 '{name}' 전체가 결측입니다.")
        for name in cfg.targets:
            if training[name].iloc[fit].nunique() < 2:
                raise ValueError(f"교차 검증 {i}번째 학습 구간 정답 '{name}'의 분산이 0입니다.")
    return folds
