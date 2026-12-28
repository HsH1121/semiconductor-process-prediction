"""Validation-only selection, a single final test and portable local inference."""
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
from .folds import early_stop_rows, selection_splits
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


def _fit(cfg, name, frame, y_scaled, *, frozen=None, tuned=True):
    # tuned=False keeps the fixed defaults even when the config enables tuning.
    tuned = tuned and cfg.tuning is not None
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


def _setting_choices(scores):
    """Pick between matching candidates on the common, unrounded validation metric."""
    choices = {}
    for key, row in scores.items():
        if key == "mean" or row["tuned"]:
            continue
        proposal = row["algorithm"] + "_tuned" + ("_below" if row["filtered"] else "")
        if proposal in scores:
            improved = scores[proposal]["score"] < row["score"]
            choices[key] = {"default": key, "tuned": proposal,
                            "adopted": proposal if improved else key}
    return choices


def _compare(cfg, training, valid, notices):
    reference = StandardScaler().fit(training[cfg.targets])
    actual = valid[cfg.targets].to_numpy(dtype=float)
    baseline = np.broadcast_to(reference.mean_, actual.shape)
    scores = {"mean": {**_validation_metrics(actual, baseline, cfg, reference.scale_),
                       "devices": [], "seconds": 0.0}}
    variants = {"": training}
    if cfg.compare_train_below is not None:
        subset = training[training[cfg.targets[0]] < cfg.compare_train_below]
        if len(subset) < len(training):
            variants["_below"] = subset
            notices.append(f"학습 {len(training)-len(subset)}건을 보류한 경우도 비교했습니다. 검증·테스트는 전체를 유지했습니다.")
    for suffix, rows in variants.items():
        scale = StandardScaler()
        y = scale.fit_transform(rows[cfg.targets])
        # Fixed defaults always compete, so tuning is adopted only when it validates better.
        for name, tuned in [(n, t) for t in ([False, True] if cfg.tuning else [False])
                            for n in ("mlp", "xgboost")]:
            key = name + ("_tuned" if tuned else "") + suffix
            encoder, model, info = _fit(cfg, name, rows, y, tuned=tuned)
            x = transform(cfg, encoder, valid, "검증", notices)
            predicted = _original_units(scale, model, x)
            # The denominator must be shared even when training distributions differ.
            scores[key] = {**info, "algorithm": name, "train_rows": len(rows),
                           "filtered": bool(suffix), "tuned": tuned,
                           **_validation_metrics(actual, predicted, cfg, reference.scale_)}
            notices.extend(f"{key} · {msg}" for msg in info["warnings"])
            del model
    return _winner(scores), scores


def _winner(scores):
    choices = _setting_choices(scores)
    eligible = [choices[k]["adopted"] if k in choices else k
                for k, row in scores.items() if k != "mean" and not row["tuned"]]
    return min(eligible, key=lambda k: (scores[k]["score"], scores[k]["filtered"],
                                        scores[k]["tuned"], scores[k]["algorithm"] != "mlp"))


def _combine_folds(results):
    """Average each candidate over folds that every candidate was scored on.

    The geometric mean compares candidates by ratio. One fold with extreme targets
    raises every candidate's error there and must not outvote the other folds.
    """
    combined = {}
    for key in dict.fromkeys(k for scores in results for k in scores):
        # Without rows above the limit, the restricted candidate equals the full one.
        rows = [scores[key] if key in scores else scores[key.removesuffix("_below")] for scores in results]
        values = [row["score"] for row in rows]
        first = next(scores[key] for scores in results if key in scores)
        per_target = {}
        for col in first["per_target"]:
            stats = [row["per_target"][col] for row in rows]
            r2 = [s["r2"] for s in stats if s["r2"] is not None]
            per_target[col] = {"mae": float(np.mean([s["mae"] for s in stats])),
                               "rmse": float(np.mean([s["rmse"] for s in stats])),
                               "r2": float(np.mean(r2)) if r2 else None}
        entry = {
            "score": float(np.exp(np.mean(np.log(np.maximum(values, 1e-12))))),
            "fold_scores": values, "per_target": per_target,
            "devices": list(dict.fromkeys(d for row in rows for d in row["devices"])),
            "seconds": float(sum(row["seconds"] for row in rows)),
        }
        if key != "mean":
            entry.update({k: first[k] for k in ("algorithm", "filtered", "tuned")},
                         train_rows=round(np.mean([row["train_rows"] for row in rows])),
                         warnings=list(dict.fromkeys(w for row in rows for w in row["warnings"])))
            if first["tuned"]:
                entry["fold_tuning"] = [{k: v for k, v in row["tuning"].items() if k != "history"}
                                        for row in rows]
        combined[key] = entry
    return combined


def _select(cfg, frame, split, notices):
    """Choose a candidate without looking at the test rows."""
    if cfg.selection_folds == 1:
        winner, scores = _compare(cfg, frame.loc[split["train"]], frame.loc[split["valid"]], notices)
    else:
        development = frame.loc[split["train"] + split["valid"]]
        # Every fold repeats preprocessing and tuning, so its held-out rows stay unseen.
        results = [_compare(cfg, development.iloc[fit], development.iloc[held], notices)[1]
                   for fit, held in selection_splits(cfg, development)]
        scores = _combine_folds(results)
        winner = _winner(scores)
    for col in cfg.targets:
        if scores[winner]["per_target"][col]["rmse"] >= scores["mean"]["per_target"][col]["rmse"]:
            notices.append(f"{col} · 선택 모델의 검증 RMSE가 평균 기준보다 개선되지 않았습니다.")
    return winner, scores


def _json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def train(config_path: Path, *, runs_dir: Path | None = None, tuning=_FROM_CONFIG) -> Path:
    cfg = _settings(config_path, tuning)
    frame, split, summary = prepare(cfg)
    training = frame.loc[split["train"]]
    check_size(cfg, training, len(frame))
    notices = []
    if any(summary.get("group_overlap", {}).values()):
        notices.append(f"교차 검증 그룹 열 '{cfg.tuning.group_column}'의 일부 값이 학습·검증·테스트 "
                       "구간 사이에 겹칩니다. 원래 분할을 유지했으므로 새 그룹만의 성능으로 해석할 수 없습니다.")
    selected, scores = _select(cfg, frame, split, notices)
    winner = scores[selected]["algorithm"]

    # The final fit uses all rows outside the test set after the candidate is fixed.
    combined = frame.loc[split["train"] + split["valid"]]
    excluded = []
    if scores[selected]["filtered"]:
        excluded = combined.index[combined[cfg.targets[0]] >= cfg.compare_train_below].tolist()
        combined = combined.drop(index=excluded)
    check_size(cfg, combined, len(frame))
    scale = StandardScaler()
    y = scale.fit_transform(combined[cfg.targets])
    tuned = scores[selected]["tuned"]
    encoder, model, info = _fit(cfg, winner, combined, y, tuned=tuned,
                                frozen=scores[selected].get("tuning") if tuned else None)
    if "tuning" in info:
        # Repeated validation compares the whole procedure, so the refit searches once more.
        scores[selected]["tuning"] = info["tuning"]
    notices.extend(f"재학습 · {msg}" for msg in info["warnings"])
    test = frame.loc[split["test"]]
    x_test = transform(cfg, encoder, test, "테스트", notices)
    predicted = _original_units(scale, model, x_test)
    test_metrics = evaluate(test[cfg.targets].to_numpy(dtype=float), predicted, cfg.targets)

    root = Path(runs_dir or os.environ.get("OSAF_RUNS_DIR") or "runs") / "process_prediction"
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    destination = root / f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    # Publish a complete run only. The UI lists directories containing manifest.json.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder = Path(temp) / "run"
        folder.mkdir()
        model.save(folder)
        joblib.dump((encoder, scale), folder / "preprocess.joblib")
        labels = {idx: part for part, indices in split.items() for idx in indices}
        pd.Series(labels, name="split").sort_index().to_csv(folder / "split.csv", index_label="csv_row")
        _json(folder / "metrics.json", {
            "validation": scores, "winner": winner, "selected": selected,
            "setting_choices": _setting_choices(scores),
            "selection": "출력별 검증 RMSE를 전체 학습 표준편차로 나눈 값의 평균"
                         + (f"을 {summary['selection_folds']}개 분할에서 기하평균한 값" if cfg.selection_folds > 1 else "")
                         + " 최소, 동점 시 전체 학습, 기본 설정, MLP 순으로 우선",
            "test": {"per_target": test_metrics}, "warnings": list(dict.fromkeys(notices)),
        })
        _json(folder / "manifest.json", {
            "format": 1, "created_at": now.isoformat(), "seed": SEED,
            "config": cfg.model_dump(exclude_none=True), "dataset": summary,
            "winner": winner, "selected": selected, "tuned": tuned, "refit": info, "refit_rows": len(combined),
            "refit_excluded_csv_rows": excluded,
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
