"""Training-only hyperparameter search and fixed-budget refitting."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import mlp, xgb
from .dataset import DatasetConfig, SEED
from .folds import inner_splits
from .preprocessing import check_size, fit_inputs, transform

MODELS = {"mlp": mlp, "xgboost": xgb}


def _score(actual, predicted):
    """Average per-target RMSE in units of the current training fold's std."""
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("교차 검증 예측 차원 또는 유한값 확인 실패")
    return float(np.sqrt(np.mean((actual - predicted) ** 2, axis=0)).mean())


def search(cfg: DatasetConfig, name: str, training: pd.DataFrame) -> dict:
    """Only training enters this API. No preprocessing state crosses fold boundaries."""
    if name not in MODELS:
        raise ValueError(f"튜닝을 지원하지 않는 모델 {name}")
    import optuna

    module = MODELS[name]

    start = perf_counter()
    options = cfg.tuning
    folds = inner_splits(cfg, training)
    width = check_size(cfg, training, len(training))
    notices = set()
    # Avoid retaining multiple dense copies of large one-hot matrices.
    cache = {}
    cache_ok = width * len(training) * len(folds) <= 5_000_000

    def fold_data(i):
        if i in cache:
            return cache[i]
        fit, stop = folds[i]
        rows, holdout = training.iloc[fit], training.iloc[stop]
        encoder = fit_inputs(cfg, rows, name)
        scaler = StandardScaler()
        notes = []
        result = (encoder.transform(rows[cfg.inputs]), scaler.fit_transform(rows[cfg.targets]),
                  transform(cfg, encoder, holdout, f"내부 검증 {i+1}", notes),
                  scaler.transform(holdout[cfg.targets]))
        notices.update(notes)
        if cache_ok:
            cache[i] = result
        return result

    def objective(trial):
        params = module.suggest_params(trial)
        scores, history = [], []
        for i in range(len(folds)):
            x, y, x_stop, y_stop = fold_data(i)
            model = module.fit_tuned(x, y, cfg.device, params, max_steps=options.max_steps,
                                     patience=options.patience, validation=(x_stop, y_stop))
            notices.update(model.info["warnings"])
            scores.append(_score(y_stop, model.predict(x_stop)))
            history.append({
                "fit_rows": len(x), "valid_rows": len(x_stop),
                "steps": model.info["steps"], "iterations": model.info["iterations"],
                "train_score": _score(y, model.predict(x)), "valid_score": scores[-1],
                "devices": model.info["devices"],
            })
            del model
            value = float(np.mean(scores))
            trial.report(value, step=i+1)
            if i+1 < len(folds) and trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("folds", history)
        return value

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1),
    )
    # The default settings are always tried, so the search starts from a known good point.
    study.enqueue_trial(module.default_params())
    study.optimize(objective, n_trials=options.trials, n_jobs=1)
    best = study.best_trial
    results = best.user_attrs["folds"]
    # Freeze one epoch or tree count for the refit.
    steps = np.median([r["steps"] for r in results], axis=0)
    history = [{"number": t.number, "state": t.state.name, "params": t.params,
                "score": t.value if t.state.name == "COMPLETE" else None,
                "folds_run": len(t.intermediate_values)} for t in study.trials]
    return {
        "best_params": best.params, "best_steps": np.ceil(steps).astype(int).tolist(),
        "best_score": best.value, "best_trial": best.number, "best_folds": results,
        "completed_trials": sum(t["state"] == "COMPLETE" for t in history),
        "pruned_trials": sum(t["state"] == "PRUNED" for t in history),
        "history": history, "warnings": sorted(notices), "seconds": perf_counter()-start,
    }
