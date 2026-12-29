"""Optuna로 모델 파라미터를 찾는다 (YAML의 tuning).

받은 행 안에서만 교차검증하므로 그 밖의 구간은 보지 않는다. 학습 횟수(트리 수, epoch)도 조기 종료로 함께 정한다.
결과는 YAML의 params에 그대로 옮겨 적을 수 있는 값이다.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import CompanyConfig, ModelSpec
from .experiment import fit_pipeline
from .folds import make_folds
from .metrics import mean_score, normalized_rmse
from .models.registry import get_algorithm


@dataclass(frozen=True)
class Tuner:
    start: Callable[[dict], dict]  # YAML의 params -> 기본값까지 채운 첫 시도
    suggest: Callable[[Any], dict]  # Optuna trial -> 이번에 시도할 값
    fit: Callable[..., tuple[Any, int]]  # 조기 종료 학습 -> (모델, 가장 좋았던 학습 횟수)
    steps: str  # 학습 횟수를 고정하는 파라미터
    max_targets: int | None = None  # 탐색에 쓸 타깃 수 상한


def _xgb_start(params: dict) -> dict:
    full = get_algorithm("xgboost").build(params).regressor.get_params()
    return {**full, **{k: 1.0 for k in ("min_child_weight", "reg_lambda") if full[k] is None}}  # XGBoost 기본값


def _xgb_suggest(trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 24.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30.0, log=True),
    }


def _xgb_fit(params: dict, X, Y, X_stop, Y_stop, patience: int):
    # 탐색할 때만 히스토그램 구간을 줄인다. A사에서 시간은 절반, 점수 차이는 시드를 바꾼 정도였다.
    est = get_algorithm("xgboost").build({"max_bin": 64, **params, "early_stopping_rounds": patience, "eval_metric": "rmse"})
    scale = StandardScaler().fit(Y)  # 모델이 타깃을 표준화해 학습하므로 멈출 때 볼 값도 같은 기준으로 바꾼다
    est.fit(X, Y, eval_set=[(X_stop, scale.transform(Y_stop))], verbose=False)
    return est, est.regressor_.best_iteration + 1


def _mlp_start(params: dict) -> dict:
    return get_algorithm("mlp").build(params).params.model_dump()


def _mlp_suggest(trial) -> dict:
    return {
        "n_layers": trial.suggest_int("n_layers", 1, 3),
        "hidden_size": trial.suggest_int("hidden_size", 32, 128, log=True),
        "activation": trial.suggest_categorical("activation", ["tanh", "relu"]),
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.02, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 0.05, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.35),
        "loss": trial.suggest_categorical("loss", ["mse", "huber"]),
    }


def _mlp_fit(params: dict, X, Y, X_stop, Y_stop, patience: int):
    est = get_algorithm("mlp").build({**params, "patience": patience}).fit(X, Y, (X_stop, Y_stop))
    return est, est.info_["epochs"]


TUNERS = {
    # XGBoost는 타깃마다 트리를 따로 만들어 시간이 타깃 수에 비례한다. 처음·가운데·끝 타깃으로만 탐색한다.
    "xgboost": Tuner(_xgb_start, _xgb_suggest, _xgb_fit, "n_estimators", max_targets=3),
    "mlp": Tuner(_mlp_start, _mlp_suggest, _mlp_fit, "epochs"),
}


def search(cfg: CompanyConfig, spec: ModelSpec, rows: pd.DataFrame, inputs: list[str],
           targets: list[str]) -> tuple[dict, dict]:
    """(찾은 params, 탐색 기록). 첫 시도는 항상 spec.params 다."""
    import optuna  # 선택 의존성: 쓸 때만 import

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    began = perf_counter()
    tuner, t = TUNERS[spec.algorithm], spec.tuning
    if tuner.max_targets and len(targets) > tuner.max_targets:
        targets = [targets[i] for i in np.linspace(0, len(targets) - 1, tuner.max_targets).round().astype(int)]
    data = []
    for fit, stop in make_folds(cfg, rows, t.folds):
        pipe, Z = fit_pipeline("tuning", spec.algorithm, cfg.features.operators, rows.iloc[fit][inputs])
        data.append((Z, rows.iloc[fit][targets].to_numpy(float),
                     pipe.transform(rows.iloc[stop][inputs]), rows.iloc[stop][targets].to_numpy(float)))

    def objective(trial) -> float:
        params, scores, steps = {**spec.params, **tuner.suggest(trial)}, [], []
        for i, (Z, Y, Z_stop, Y_stop) in enumerate(data, 1):
            est, best = tuner.fit(params, Z, Y, Z_stop, Y_stop, t.patience)
            scores.append(normalized_rmse(Y_stop, est.predict(Z_stop), Y))
            steps.append(best)
            trial.report(mean_score(scores), i)
            if i < len(data) and trial.should_prune():
                raise optuna.TrialPruned
        trial.set_user_attr("steps", steps)
        return mean_score(scores)

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1))
    start = tuner.start(spec.params)
    study.enqueue_trial({k: start[k] for k in tuner.suggest(optuna.create_study().ask())})  # 탐색하는 이름만 고른다
    study.optimize(objective, n_trials=t.trials, catch=(FloatingPointError,))  # 발산한 시도는 버리고 계속한다
    best = study.best_trial
    steps = math.ceil(np.median(best.user_attrs["steps"]))
    states = [x.state.name for x in study.trials]
    return {**spec.params, **best.params, tuner.steps: steps}, {
        "trials": len(states), "pruned": states.count("PRUNED"), "failed": states.count("FAIL"), "folds": len(data),
        "targets": targets, "first_score": study.trials[0].value, "score": best.value,
        "seconds": round(perf_counter() - began, 1),
    }
