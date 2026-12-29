"""교차검증 분할. 설정의 분할 방식(split.method)을 그대로 따른다."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit

from .config import CompanyConfig


def make_folds(cfg: CompanyConfig, rows: pd.DataFrame, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(학습, 검증) 행 위치 목록. rows.iloc에 쓰며 rows의 순서를 지킨다.

    time은 뒤쪽 절반을 n개로 나눠 각각 그 이전 행으로 예측하고, group은 그룹을 통째로 뺀다.
    시각이나 그룹이 모자라면 n을 줄인다.
    """
    s = cfg.split
    if s.method == "time":
        codes, times = pd.factorize(rows[cfg.dataset.time_column], sort=True)  # 같은 시각은 나누지 않는다
        n = min(n, len(times) - 1)
        _need_two(n, "시각")
        blocks = TimeSeriesSplit(n, test_size=max(1, len(times) // (2 * n))).split(times)
        return [(np.flatnonzero(codes < b[0]), np.flatnonzero((codes >= b[0]) & (codes <= b[-1]))) for _, b in blocks]
    if s.method == "group":
        groups = rows[s.group_column]
        n = min(n, groups.nunique())
        _need_two(n, f"'{s.group_column}' 그룹")
        return list(GroupKFold(n).split(rows, groups=groups))
    return list(KFold(n, shuffle=True, random_state=s.seed).split(rows))


def _need_two(n: int, what: str) -> None:
    if n < 2:
        raise ValueError(f"교차검증을 하기에 서로 다른 {what}이 부족합니다")
