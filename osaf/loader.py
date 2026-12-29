"""데이터 Loader.

- 실측 데이터는 읽기만 한다 (이 모듈은 쓰기 함수가 없다).
- 예측 결과 파일(is_prediction 컬럼)은 학습 데이터로 읽기를 거부한다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CompanyConfig

PREDICTION_FLAG = "is_prediction"


class PredictionAsTrainingDataError(ValueError):
    """예측값이 학습 데이터로 들어오려 할 때."""


def load_measured(cfg: CompanyConfig, path: str | Path | None = None) -> pd.DataFrame:
    p = Path(path) if path else cfg.dataset_path()
    if not p.exists():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {p} (scripts/ 의 다운로드 스크립트를 먼저 실행)")
    r = cfg.dataset.read
    df = pd.read_csv(p, sep=r.sep, skiprows=r.skiprows, encoding=r.encoding, low_memory=False)
    if PREDICTION_FLAG in df.columns:
        raise PredictionAsTrainingDataError(
            f"{p} 에 '{PREDICTION_FLAG}' 컬럼이 있습니다. 예측값은 학습 데이터로 쓸 수 없습니다."
        )
    if cfg.dataset.time_column and cfg.dataset.time_column in df.columns:
        df[cfg.dataset.time_column] = pd.to_datetime(df[cfg.dataset.time_column], errors="coerce")
    return df


def apply_row_filters(cfg: CompanyConfig, df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """row_filters를 적용하고 몇 행이 왜 빠졌는지 기록을 돌려준다."""
    log = []
    keep = pd.Series(True, index=df.index)
    for f in cfg.row_filters:
        col = df[f.column]
        if f.not_equal is not None:
            m = col != f.not_equal
        elif f.equal is not None:
            m = col == f.equal
        else:
            continue
        dropped = int((keep & ~m).sum())
        keep &= m
        log.append({"column": f.column, "rule": f.model_dump(exclude_none=True), "dropped": dropped})
    return df.loc[keep].copy(), log


def resolve_inputs(cfg: CompanyConfig, columns: list[str]) -> list[str]:
    """입력 컬럼 목록을 정한다. 누수/타깃/제외 컬럼은 여기서도 한 번 더 걸러진다."""
    targets = set(cfg.targets.resolve())
    meta = {cfg.dataset.id_column, cfg.dataset.time_column, cfg.split.group_column, cfg.split.partition_column}
    if cfg.inputs.columns is not None:
        return list(cfg.inputs.columns)  # 명시 목록은 Validator가 누수 여부를 검사
    excl = set(cfg.inputs.exclude_columns)
    return [
        c
        for c in columns
        if c not in targets and c not in meta and c not in excl and not cfg.inputs.is_leakage(c)
    ]
