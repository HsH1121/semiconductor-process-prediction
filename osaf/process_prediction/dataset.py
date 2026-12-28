"""JSON / CSV contract for one process prediction dataset. CSV record 1 is the header."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.model_selection import train_test_split

from ..loader import PREDICTION_FLAG, PredictionAsTrainingDataError

SEED = 42
FRACTIONS = {"train": 0.64, "valid": 0.16, "test": 0.20}
Name = Annotated[str, Field(pattern=r"^\S(?:[^\r\n]*\S)?$")]
CsvPath = Annotated[str, Field(pattern=r"^\S[^\r\n]*\.[cC][sS][vV]$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class RandomSplit(_Strict):
    strategy: Literal["random"]


class ColumnSplit(_Strict):
    strategy: Literal["group", "time", "predefined"]
    column: Name


def _check_unique(names: list[str], role: str) -> None:
    repeated = [k for k, v in Counter(names).items() if v > 1]
    if repeated:
        raise ValueError(f"{role} 중복 열: {', '.join(repeated)}")


class TuningConfig(_Strict):
    trials: int = Field(default=20, ge=1, le=200)
    folds: int = Field(default=3, ge=2, le=10)
    max_steps: int = Field(default=500, ge=2, le=2000)
    patience: int = Field(default=30, ge=1)
    group_column: Name | None = None

    @model_validator(mode="after")
    def check_budget(self) -> TuningConfig:
        if self.patience > self.max_steps:
            raise ValueError("조기 종료 대기 횟수는 최대 학습 횟수 이하여야 합니다.")
        return self


class DatasetConfig(_Strict):
    train_csv: CsvPath
    predict_csv: CsvPath | None = None
    numeric_inputs: list[Name]
    categorical_inputs: list[Name]
    targets: list[Name] = Field(min_length=1)
    split: RandomSplit | ColumnSplit = Field(discriminator="strategy")
    device: Literal["auto", "cuda", "cpu"]
    units: dict[Name, Name] = Field(default_factory=dict)
    compare_train_below: float | None = Field(default=None, allow_inf_nan=False)
    tuning: TuningConfig | None = None
    # 1 compares candidates once on the validation rows only.
    selection_folds: int = Field(default=5, ge=1, le=10)

    @property
    def inputs(self) -> list[str]:
        return self.numeric_inputs + self.categorical_inputs

    @property
    def training_columns(self) -> list[str]:
        extra = [self.split.column] if isinstance(self.split, ColumnSplit) else []
        if self.tuning and self.tuning.group_column:
            extra.append(self.tuning.group_column)
        return self.inputs + self.targets + extra

    @model_validator(mode="after")
    def check_roles(self) -> DatasetConfig:
        if not self.inputs:
            raise ValueError("입력 열을 하나 이상 지정하세요.")
        if self.tuning and self.tuning.group_column and self.split.strategy in {"time", "group"}:
            raise ValueError("시간·그룹 분할은 기존 열을 유지합니다. tuning.group_column을 생략하세요.")
        if self.compare_train_below is not None and len(self.targets) != 1:
            raise ValueError("학습 상한 비교는 단일 출력에만 사용할 수 있습니다.")
        if PREDICTION_FLAG in self.training_columns:
            raise ValueError(f"'{PREDICTION_FLAG}'는 예측 결과용 예약 열입니다.")
        _check_unique(self.training_columns, "입력·정답·분할")
        unknown = self.units.keys() - set(self.targets)
        if unknown:
            raise ValueError(f"정답에 없는 단위 지정: {sorted(unknown)}")
        return self


def _unique_keys(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 키 중복: {key}")
        result[key] = value
    return result


def load_config(path: Path) -> DatasetConfig:
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
    if isinstance(obj, dict) and "predict_csv" in obj and obj["predict_csv"] is None:
        raise ValueError("predict_csv는 CSV 경로를 지정하거나 키를 생략하세요.")
    return DatasetConfig.model_validate(obj)


def _read(cfg: DatasetConfig, path: Path, *, training: bool) -> tuple[pd.DataFrame, dict]:
    required = cfg.training_columns if training else cfg.inputs
    numeric = cfg.numeric_inputs + (cfg.targets if training else [])
    raw = Path(path).read_bytes()
    records = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    try:
        header = next(records, [])
        if not header or any(not h or h != h.strip() or "\n" in h or "\r" in h for h in header):
            raise ValueError("CSV 헤더가 없거나 빈 열 이름, 양끝 공백 또는 줄바꿈이 있습니다.")
        _check_unique(header, "CSV 헤더")
        if training and PREDICTION_FLAG in header:
            raise PredictionAsTrainingDataError(f"'{PREDICTION_FLAG}' 열이 있는 예측 결과는 학습할 수 없습니다.")
        absent = [name for name in required if name not in header]
        if absent:
            raise ValueError(f"필수 열 누락: {', '.join(absent)}")
        positions = [header.index(name) for name in required]
        rows = []
        for number, row in enumerate(records, 2):
            if len(row) != len(header):
                raise ValueError(f"CSV {number}행의 열 수가 헤더와 다릅니다.")
            rows.append([row[i] if row[i].strip() else np.nan for i in positions])
    except csv.Error as exc:
        raise ValueError(f"CSV {records.line_num}줄 형식 오류: {exc}") from exc

    if not rows:
        raise ValueError(f"입력 {len(cfg.inputs)}열, 정답 {len(cfg.targets) if training else 0}열, 데이터 0행")
    frame = pd.DataFrame(rows, columns=required, dtype=object, index=range(2, len(rows) + 2))
    for name in numeric:
        values = pd.to_numeric(frame[name], errors="coerce").astype(float)
        invalid = frame[name].notna() & ~np.isfinite(values)
        if invalid.any():
            raise ValueError(f"CSV {invalid.idxmax()}행 '{name}'에 유한한 숫자가 필요합니다.")
        frame[name] = values
    return frame, {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "columns": header,
        "ignored_columns": [h for h in header if h not in required],
        "rows": len(rows),
        "missing": frame.isna().sum().to_dict(),
    }


def read_inputs(cfg: DatasetConfig, path: Path) -> tuple[pd.DataFrame, list[str]]:
    frame, summary = _read(cfg, path, training=False)
    ignored = summary["ignored_columns"]
    return frame, [f"예측에서 제외한 열: {', '.join(ignored)}"] if ignored else []


def _partition(frame: pd.DataFrame, cfg: DatasetConfig) -> dict[str, list[int]]:
    # Assign whole groups (or equal timestamps) before expanding to CSV record numbers.
    if isinstance(cfg.split, RandomSplit):
        keys = frame.index.to_series()
    else:
        keys = frame[cfg.split.column]
        if cfg.split.strategy == "time":
            keys = pd.to_datetime(keys, format="ISO8601", errors="coerce", utc=True)
        if keys.isna().any():
            raise ValueError(f"CSV {keys.isna().idxmax()}행 분할 열 '{cfg.split.column}' 결측 또는 형식 오류")
        if cfg.split.strategy == "predefined":
            invalid = ~keys.isin(FRACTIONS)
            if invalid.any():
                raise ValueError(f"CSV {invalid.idxmax()}행 '{cfg.split.column}'에 train, valid, test 중 하나가 필요합니다.")
            parts = {name: keys.index[keys == name].tolist() for name in FRACTIONS}
            for name, rows in parts.items():
                if not rows:
                    raise ValueError(f"지정된 분할 '{name}'에 데이터가 없습니다.")
            return parts

    units = keys.unique()
    if len(units) < 3:
        raise ValueError("학습·검증·테스트 분할에 서로 다른 행, 그룹 또는 시각이 3개 이상 필요합니다.")
    if cfg.split.strategy == "time":
        # Choose the closest row-count boundaries, keeping every set nonempty.
        counts = keys.value_counts().sort_index()
        units = counts.index
        cumulative = counts.cumsum().to_numpy()
        cut2 = 2 + int(np.argmin(abs(cumulative[1:-1] - len(frame) * 0.80)))
        cut1 = 1 + int(np.argmin(abs(cumulative[:cut2 - 1] - len(frame) * 0.64)))
        train, valid, test = units[:cut1], units[cut1:cut2], units[cut2:]
    else:
        train_valid, test = train_test_split(units, test_size=0.20, random_state=SEED)
        train, valid = train_test_split(train_valid, test_size=0.20, random_state=SEED)
    return {
        name: keys.index[keys.isin(selected)].tolist()
        for name, selected in zip(FRACTIONS, (train, valid, test))
    }


def _check_fit_rows(cfg: DatasetConfig, rows: pd.DataFrame, label: str) -> None:
    for name in cfg.inputs:
        if rows[name].isna().all():
            raise ValueError(f"{label} 입력 '{name}' 전체가 결측입니다.")
    for name in cfg.targets:
        if rows[name].nunique() < 2:
            raise ValueError(f"{label} 정답 '{name}'의 분산이 0입니다.")


def prepare(cfg: DatasetConfig) -> tuple[pd.DataFrame, dict[str, list[int]], dict]:
    frame, summary = _read(cfg, Path(cfg.train_csv), training=True)
    if cfg.split.strategy == "predefined":
        for name in cfg.targets:
            missing = frame[name].isna()
            if missing.any():
                raise ValueError(f"CSV {missing.idxmax()}행 정답 '{name}' 결측으로 지정된 분할을 유지할 수 없습니다.")
    else:
        frame = frame.dropna(subset=cfg.targets)
    if frame.empty:
        raise ValueError("결측 정답을 제외한 유효 행이 0개입니다.")
    splits = _partition(frame, cfg)
    train = frame.loc[splits["train"]]
    candidates = [train]
    if cfg.compare_train_below is not None:
        subset = train[train[cfg.targets[0]] < cfg.compare_train_below]
        summary["trial_excluded_rows"] = len(train) - len(subset)
        if subset.empty:
            raise ValueError("비교 상한 미만에 해당하는 학습 행이 없습니다.")
        candidates.append(subset)
    for candidate in candidates:
        _check_fit_rows(cfg, candidate, "학습 구간")
    if cfg.split.strategy != "predefined":
        summary["target_fractions"] = FRACTIONS
    if cfg.tuning:
        from .folds import inner_splits
        summary["tuning"] = cfg.tuning.model_dump(exclude_none=True)
        if cfg.tuning.group_column:
            # The inner grouping must never silently redefine the user's outer splits.
            groups = {k: set(frame.loc[v, cfg.tuning.group_column].dropna())
                      for k, v in splits.items()}
            summary["group_overlap"] = {
                "train_valid": len(groups["train"] & groups["valid"]),
                "train_test": len(groups["train"] & groups["test"]),
                "valid_test": len(groups["valid"] & groups["test"]),
            }
        for candidate in candidates:
            inner_splits(cfg, candidate)
    if cfg.selection_folds > 1:
        from .folds import inner_splits, selection_splits
        development = frame.loc[splits["train"] + splits["valid"]]
        folds = selection_splits(cfg, development)
        summary["selection_folds"] = len(folds)
        for i, (fit, _) in enumerate(folds, 1):
            rows = development.iloc[fit]
            parts = [rows]
            if cfg.compare_train_below is not None:
                parts.append(rows[rows[cfg.targets[0]] < cfg.compare_train_below])
            for part in parts:
                _check_fit_rows(cfg, part, f"반복 검증 {i}번째 학습 구간")
                if cfg.tuning:
                    inner_splits(cfg, part)
    summary.update(
        inputs=cfg.inputs, targets=cfg.targets, valid_rows=len(frame),
        excluded_rows=summary["rows"] - len(frame),
        split_counts={name: len(ids) for name, ids in splits.items()},
        split_fractions={name: len(ids) / len(frame) for name, ids in splits.items()},
    )
    return frame, splits, summary
