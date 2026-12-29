from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, target_names: list[str]) -> dict:
    """지점별 MAE/RMSE/R²와 전체 평균(지점 평균)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    per = {}
    for j, n in enumerate(target_names):
        per[n] = {
            "mae": float(mean_absolute_error(y_true[:, j], y_pred[:, j])),
            "rmse": float(np.sqrt(mean_squared_error(y_true[:, j], y_pred[:, j]))),
            "r2": float(r2_score(y_true[:, j], y_pred[:, j])),
        }
    overall = {k: float(np.mean([v[k] for v in per.values()])) for k in ("mae", "rmse", "r2")}
    return {"overall": overall, "per_target": per}


def normalized_rmse(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> float:
    """타깃별 RMSE를 학습 행의 표준편차로 나눈 값의 평균. 1이면 학습 평균만 예측한 수준이다."""
    y_true, y_pred, std = np.asarray(y_true, float), np.asarray(y_pred, float), np.std(np.asarray(y_train, float), axis=0)
    rmse = np.sqrt(((y_pred - y_true) ** 2).mean(axis=0))
    return float((rmse / np.where(std > 0, std, 1.0)).mean())


def mean_score(scores: list[float]) -> float:
    """분할별 점수의 기하평균. 비율로 비교하므로 극단값이 몰린 한 분할이 결과를 좌우하지 않는다."""
    return float(np.exp(np.mean(np.log(np.maximum(scores, 1e-12)))))
