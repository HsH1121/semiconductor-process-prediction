"""공정 예측용 XGBoost. 회사별 YAML 흐름의 전처리와 모델을 그대로 쓴다.

기본 설정은 osaf/models/registry.py 한 곳에만 둔다. 튜닝도 그 설정에서 출발해 일부 값만 바꾼다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..config import OperatorSpec
from ..features import FeaturePipeline
from ..models.registry import get_algorithm

MODEL_FILE = "xgboost.joblib"
MISSING_LIMIT = 0.5


class XGBInputs:
    """api/drafts.py가 만드는 기본 연산자 목록과 같은 전처리."""

    def __init__(self, categorical: list[str]):
        self.categorical = list(categorical)

    def fit(self, X: pd.DataFrame) -> XGBInputs:
        self.categories_ = {c: sorted(X[c].dropna().astype(str).unique()) for c in self.categorical}
        # one_hot은 앞 단계에서 제거된 열을 찾으면 실패하므로 남는 범주 열만 넘긴다.
        kept = [c for c in self.categorical
                if len(self.categories_[c]) > 1 and X[c].isna().mean() < MISSING_LIMIT]
        specs = [
            OperatorSpec(name="drop_high_missing", params={"threshold": MISSING_LIMIT}),
            OperatorSpec(name="drop_constant"),
            OperatorSpec(name="missing_indicator", params={"min_fraction": 0.05}),
            OperatorSpec(name="impute", params={"strategy": "median"}),
        ]
        if kept:
            specs.append(OperatorSpec(name="one_hot", params={"columns": kept}))
        self.pipeline_ = FeaturePipeline(specs)
        if self.pipeline_.fit_transform(X).empty:
            raise ValueError("XGBoost 입력이 모두 상수이거나 결측이 많아 학습할 열이 없습니다.")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline_.transform(X).to_numpy(dtype=float)


@dataclass
class XGBoost:
    estimator: Any
    info: dict

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(X), dtype=float).reshape(len(X), -1)

    def save(self, directory: Path) -> None:
        joblib.dump(self.estimator, directory / MODEL_FILE)


def _device_notes(device: str) -> list[str]:
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"지원하지 않는 장치 {device}")
    return ["XGBoost는 CPU로 학습합니다. cuda 설정은 MLP에만 적용됩니다."] if device == "cuda" else []


def fit_xgb(X: np.ndarray, y: np.ndarray, device: str) -> XGBoost:
    notes = _device_notes(device)
    estimator = get_algorithm("xgboost").build()
    estimator.fit(X, y)
    params = {k: v for k, v in estimator.regressor_.get_params().items()
              if isinstance(v, (str, int, float)) and not (isinstance(v, float) and math.isnan(v))}
    return XGBoost(estimator, {"devices": ["cpu"], "warnings": notes, "params": params})


def _shared_settings() -> dict:
    return get_algorithm("xgboost").build().regressor.get_params()


def default_params() -> dict:
    """공통 설정을 탐색 공간의 한 점으로 나타낸다. 첫 번째 시도로 쓴다."""
    shared = _shared_settings()
    # 공통 설정이 지정하지 않은 값은 None이며 XGBoost 기본값 1과 같다.
    return {k: shared[k] if shared[k] is not None else 1.0
            for k in ("max_depth", "learning_rate", "min_child_weight", "subsample",
                      "colsample_bytree", "reg_lambda")}


def suggest_params(trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 24.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30.0, log=True),
    }


def fit_tuned(X, y, device, params, *, max_steps, patience, validation=None, steps=None) -> XGBoost:
    """max_steps는 MLP 에포크 상한이다. 트리 수는 공통 설정의 트리 수를 상한으로 쓴다."""
    notes = _device_notes(device)
    if (validation is None) == (steps is None):
        raise ValueError("조기 종료용 검증 데이터 또는 재학습 횟수 중 하나만 지정하세요.")
    limit = _shared_settings()["n_estimators"]
    if steps is not None and (len(steps) != 1 or not 1 <= steps[0] <= limit):
        raise ValueError("공통 설정의 트리 수 이하인 재학습 횟수 하나가 필요합니다.")
    extra, fit_options = {"n_estimators": limit if steps is None else int(steps[0])}, {}
    if validation is not None:
        extra.update(early_stopping_rounds=patience, eval_metric="rmse")
    estimator = get_algorithm("xgboost").build({**params, **extra})
    if validation is not None:
        # 바깥 추정기는 정답을 표준화해 학습하므로 조기 종료용 정답도 같은 기준으로 바꾼다.
        scale = StandardScaler().fit(y)
        fit_options = {"eval_set": [(validation[0], scale.transform(validation[1]))], "verbose": False}
    estimator.fit(X, y, **fit_options)
    model = estimator.regressor_
    trained = model.get_booster().num_boosted_rounds()
    best = trained if validation is None else model.best_iteration + 1
    return XGBoost(estimator, {"devices": ["cpu"], "warnings": notes, "params": params, "seed": 42,
                               "steps": [best], "iterations": [trained]})


def load_xgb(directory: Path) -> XGBoost:
    path = directory / MODEL_FILE
    if not path.is_file():
        raise ValueError("이전 XGBoost 구현으로 저장한 실행이라 예측할 수 없습니다. 같은 설정으로 다시 학습하세요.")
    return XGBoost(joblib.load(path), {"devices": ["cpu"], "warnings": []})
