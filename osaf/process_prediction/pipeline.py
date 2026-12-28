"""Validation, a single final test and portable local inference."""
from __future__ import annotations

import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from ..loader import PREDICTION_FLAG
from .dataset import SEED, DatasetConfig, load_config, prepare, read_inputs
from .folds import early_stop_rows
from .mlp import fit_mlp, load_legacy, load_tuned
from .preprocessing import check_size, fit_inputs, transform
from .xgb import fit_xgb, load_xgb


_FROM_CONFIG = object()


def _settings(config_path, tuning):
    cfg = load_config(config_path)
    if tuning is _FROM_CONFIG:
        return cfg
    return DatasetConfig.model_validate({**cfg.model_dump(), "tuning": tuning})


def fit_model(name: str, x: np.ndarray, y: np.ndarray, device: str, holdout=None):
    """기본 설정 모델을 학습한다. holdout은 MLP의 조기 종료에만 쓴다."""
    return fit_mlp(x, y, device, holdout) if name == "mlp" else fit_xgb(x, y, device)


def validate(config_path: Path, *, tuning=_FROM_CONFIG) -> dict:
    cfg = _settings(config_path, tuning)
    frame, split, summary = prepare(cfg)
    summary["train_width"] = check_size(cfg, frame.loc[split["train"]], len(frame))
    return summary


def evaluate(actual: np.ndarray, predicted: np.ndarray, targets: list[str]) -> dict:
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("모델 출력 차원 또는 유한값 검사 실패")
    result = {}
    for col, y, pred in zip(targets, actual.T, predicted.T):
        errors = y - pred
        result[col] = {
            "mae": float(np.abs(errors).mean()),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "r2": float(r2_score(y, pred)) if len(y) > 1 and np.ptp(y) else None,
        }
    return result


def _validation_metrics(actual, predicted, cfg, scale):
    per_target = evaluate(actual, predicted, cfg.targets)
    normalized = [per_target[col]["rmse"] / std for col, std in zip(cfg.targets, scale)]
    return {"score": float(np.mean(normalized)), "per_target": per_target}


def _fit(cfg, name, frame, y_scaled, *, frozen=None):
    tuned = cfg.tuning is not None
    # Search sees only the rows passed here. With a single validation split the refit
    # receives the winning parameters and number of iterations explicitly.
    study = None
    if tuned and frozen is None:
        from .tuning import search
        study = search(cfg, name, frame)
        frozen = study
    encoder = fit_inputs(cfg, frame, name)
    x = encoder.transform(frame[cfg.inputs])
    start = perf_counter()
    if tuned:
        from .tuning import MODELS
        model = MODELS[name].fit_tuned(x, y_scaled, cfg.device, frozen["best_params"],
                                       max_steps=cfg.tuning.max_steps, patience=cfg.tuning.patience,
                                       steps=frozen["best_steps"])
    else:
        model = fit_model(name, x, y_scaled, cfg.device, holdout=early_stop_rows(cfg, frame))
    info = {**model.info, "seconds": perf_counter() - start, "width": x.shape[1]}
    if study is not None:
        info["tuning"] = study
        info["warnings"] = list(dict.fromkeys(info["warnings"] + study["warnings"]))
    return encoder, model, info


def _original_units(scale, model, x):
    # Keep small variations around large measurement offsets during inverse scaling.
    return scale.inverse_transform(np.asarray(model.predict(x), dtype=np.float64))


def _json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def train(config_path: Path, *, model: str = "mlp", runs_dir: Path | None = None,
          tuning=_FROM_CONFIG) -> Path:
    if model not in {"mlp", "xgboost"}:
        raise ValueError(f"지원하지 않는 모델 {model}")
    cfg = _settings(config_path, tuning)
    frame, split, summary = prepare(cfg)
    training = frame.loc[split["train"]]
    check_size(cfg, training, len(frame))
    notices = []
    valid, test = frame.loc[split["valid"]], frame.loc[split["test"]]
    scale = StandardScaler()
    y = scale.fit_transform(training[cfg.targets])
    actual = valid[cfg.targets].to_numpy(dtype=float)
    baseline = np.broadcast_to(scale.mean_, actual.shape)
    scores = {"mean": {**_validation_metrics(actual, baseline, cfg, scale.scale_), "devices": [], "seconds": 0.0}}
    encoder, fitted, info = _fit(cfg, model, training, y)
    predicted = _original_units(scale, fitted, transform(cfg, encoder, valid, "검증", notices))
    scores[model] = {**info, "algorithm": model, "train_rows": len(training),
                     **_validation_metrics(actual, predicted, cfg, scale.scale_)}
    notices.extend(info["warnings"])
    for col in cfg.targets:
        if scores[model]["per_target"][col]["rmse"] >= scores["mean"]["per_target"][col]["rmse"]:
            notices.append(f"{col} · 검증 RMSE가 평균 기준보다 개선되지 않았습니다.")

    # The final fit uses all rows outside the test set.
    combined = frame.loc[split["train"] + split["valid"]]
    check_size(cfg, combined, len(frame))
    scale = StandardScaler()
    y = scale.fit_transform(combined[cfg.targets])
    encoder, fitted, info = _fit(cfg, model, combined, y, frozen=scores[model].get("tuning"))
    notices.extend(f"재학습 · {msg}" for msg in info["warnings"])
    predicted = _original_units(scale, fitted, transform(cfg, encoder, test, "테스트", notices))
    test_metrics = evaluate(test[cfg.targets].to_numpy(dtype=float), predicted, cfg.targets)

    root = Path(runs_dir or os.environ.get("OSAF_RUNS_DIR") or "runs") / "process_prediction"
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    destination = root / f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    # Publish a complete run only. The UI lists directories containing manifest.json.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder = Path(temp) / "run"
        folder.mkdir()
        fitted.save(folder)
        joblib.dump((encoder, scale), folder / "preprocess.joblib")
        labels = {idx: part for part, indices in split.items() for idx in indices}
        pd.Series(labels, name="split").sort_index().to_csv(folder / "split.csv", index_label="csv_row")
        _json(folder / "metrics.json", {
            "validation": scores, "winner": model, "selected": model,
            "test": {"per_target": test_metrics}, "warnings": list(dict.fromkeys(notices)),
        })
        _json(folder / "manifest.json", {
            "format": 1, "created_at": now.isoformat(), "seed": SEED,
            "config": cfg.model_dump(exclude_none=True), "dataset": summary,
            "winner": model, "selected": model, "tuned": cfg.tuning is not None, "refit": info, "refit_rows": len(combined),
            "versions": {"python": platform.python_version(), **{
                p: version(p) for p in ("pandas", "numpy", "torch", "xgboost", "scikit-learn", "joblib")
                + (("optuna",) if cfg.tuning else ())
            }},
        })
        folder.rename(destination)
    return destination


def predict(run_dir: Path, csv_path: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Load a trusted local run. Never fit or read original training rows here."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != 1:
        raise ValueError("지원하지 않는 공정 예측 실행 형식입니다.")
    cfg = DatasetConfig.model_validate(manifest["config"])
    source = csv_path or cfg.predict_csv
    if not source:
        raise ValueError("예측용 CSV 경로가 필요합니다.")
    frame, notices = read_inputs(cfg, Path(source))
    width = manifest["refit"]["width"]
    if width * len(frame) > 50_000_000:
        raise ValueError("원-핫 변환 후 5천만 값 초과. 예측 CSV를 나눠 주세요.")
    encoder, scale = joblib.load(run_dir / "preprocess.joblib")
    x = transform(cfg, encoder, frame, "예측", notices)
    if manifest["winner"] == "xgboost":
        model = load_xgb(run_dir)
    elif "n_layers" in manifest["refit"]["params"]:
        model = load_tuned(run_dir, width, len(cfg.targets), manifest["refit"]["params"])
    else:
        model = load_legacy(run_dir, width, len(cfg.targets))
    values = _original_units(scale, model, x)
    if values.shape != (len(frame), len(cfg.targets)) or not np.isfinite(values).all():
        raise ValueError("예측 결과 차원 또는 유한값 검사 실패")
    result = pd.DataFrame(values, columns=cfg.targets)
    path = run_dir / "predictions.csv"
    if path.exists():
        path = run_dir / f"predictions-{uuid4().hex[:8]}.csv"
    result.assign(**{PREDICTION_FLAG: True}).to_csv(path, index=False, mode="x")
    result.attrs["path"] = str(path)
    return result, notices
