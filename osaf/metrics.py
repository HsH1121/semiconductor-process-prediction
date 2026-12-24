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
