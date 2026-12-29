"""학습·평가·사전 예측을 한 번에 실행하는 E2E 흐름.

load -> validate -> row filter -> time split -> profile -> (후보 비교, tuning) -> feature pipeline -> train
-> valid 평가(본 모델 + 기준선) -> new 구간 사전 예측 저장 -> 사전 보고서

후보를 비교하는 설정(selection)은 평가한 뒤 학습+검증 구간으로 다시 학습한 모델로 new 구간을 예측한다.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import PARTITIONS, CompanyConfig, ModelSpec, OperatorSpec
from .features import FeaturePipeline
from .loader import apply_row_filters, load_measured
from .metrics import regression_metrics
from .models.registry import get_algorithm
from .profiler import profile
from .validator import validate

PRED_PREFIX = "pred__"


def load_plugins(cfg: CompanyConfig) -> None:
    for mod in cfg.plugins:
        importlib.import_module(mod)  # 모듈이 import 시 register_operator 로 등록


@dataclass
class FittedModel:
    name: str
    algorithm: str
    pipeline: FeaturePipeline
    estimator: object

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.pipeline.transform(X)
        pred = self.estimator.predict(Z)
        return np.asarray(pred, float).reshape(len(X), -1)


def fit_pipeline(name: str, algorithm: str, specs: list[OperatorSpec],
                 X: pd.DataFrame) -> tuple[FeaturePipeline, pd.DataFrame]:
    pipe = FeaturePipeline(specs)
    Z = pipe.fit_transform(X)
    if not get_algorithm(algorithm).supports_nan and Z.isna().any().any():
        raise ValueError(f"{name}: '{algorithm}'은 결측을 처리하지 못합니다. impute 연산자를 넣으세요")
    return pipe, Z


def fit_model(name: str, algorithm: str, params: dict, specs: list[OperatorSpec],
              X: pd.DataFrame, Y: pd.DataFrame) -> FittedModel:
    pipe, Z = fit_pipeline(name, algorithm, specs, X)
    est = get_algorithm(algorithm).build(params)
    est.fit(Z, Y.values)
    return FittedModel(name, algorithm, pipe, est)


def time_split(cfg: CompanyConfig, df: pd.DataFrame) -> dict[str, pd.Index]:
    s = cfg.split
    if s.method == "group":
        # 그룹을 처음 나타난 시각 순(시간 컬럼이 없으면 seed 고정 섞기)으로 세워 뒤쪽 그룹을 new 로 둔다.
        # 검증은 나머지 그룹의 교차검증이므로 valid 는 비워 둔다.
        groups = df[s.group_column]
        if cfg.dataset.time_column:
            names = df.groupby(s.group_column)[cfg.dataset.time_column].min().sort_values(kind="stable").index
        else:
            names = pd.Series(groups.unique()).sample(frac=1.0, random_state=s.seed)
        n_new = min(len(names) - 2, max(1, round(len(names) * (1 - s.train_fraction - s.valid_fraction))))
        is_new = groups.isin(list(names[-n_new:]))
        order = df.sort_values(cfg.dataset.time_column or cfg.dataset.id_column).index
        return {"train": order[~is_new.loc[order]], "valid": order[:0], "new": order[is_new.loc[order]]}
    if s.method == "predefined":
        # 파일이 ID 순으로 정렬돼 있어도 뒤쪽 행이 치우치지 않게 섞는다 (MLP는 뒤쪽 행으로 멈출 시점을 정한다)
        parts = df[s.partition_column].sample(frac=1.0, random_state=s.seed)
        return {name: parts.index[parts == value] for name, value in PARTITIONS.items()}
    if s.method == "time":
        order = df.sort_values([cfg.dataset.time_column, cfg.dataset.id_column]).index
    else:
        order = df.sample(frac=1.0, random_state=s.seed).index
    n = len(order)
    a, b = int(n * s.train_fraction), int(n * (s.train_fraction + s.valid_fraction))
    return {"train": order[:a], "valid": order[a:b], "new": order[b:]}


def out_of_range_counts(X_train: pd.DataFrame, X_new: pd.DataFrame) -> pd.Series:
    """새 입력마다 학습 구간 1~99 분위를 벗어난 숫자 입력 개수."""
    num = X_train.select_dtypes("number").columns
    lo, hi = X_train[num].quantile(0.01), X_train[num].quantile(0.99)
    Xn = X_new[num]
    return ((Xn < lo) | (Xn > hi)).sum(axis=1)


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_specs(cfg: CompanyConfig, model: ModelSpec, params: dict) -> list[tuple]:
    """fit_model에 넘길 (이름, 알고리즘, params, 연산자). 본 모델 다음에 기준선이 온다."""
    specs = [("model", model.algorithm, params, cfg.features.operators)]
    return specs + [(b.name, b.algorithm, b.params, cfg.features.operators if b.operators is None else b.operators)
                    for b in cfg.baselines]


def group_cross_validate(cfg: CompanyConfig, specs: list[tuple], df: pd.DataFrame, idx: pd.Index, inputs: list[str],
                         targets: list[str]) -> tuple[dict[str, np.ndarray], dict]:
    """idx 안에서 그룹을 하나씩 빼고 학습해 뺀 그룹을 예측한다 (모델·기준선 모두)."""
    groups = df.loc[idx, cfg.split.group_column].to_numpy()
    oof = {name: np.full((len(idx), len(targets)), np.nan) for name, *_ in specs}
    fold_rmse: dict[str, list[float]] = {name: [] for name in oof}
    for g in pd.unique(groups):
        held = groups == g
        tr, te = idx[~held], idx[held]
        for name, algorithm, params, ops in specs:
            m = fit_model(name, algorithm, params, ops, df.loc[tr, inputs], df.loc[tr, targets])
            pred = m.predict(df.loc[te, inputs])
            oof[name][held] = pred
            err = pred - df.loc[te, targets].to_numpy(float)
            fold_rmse[name].append(float(np.sqrt((err ** 2).mean(axis=0)).mean()))
    summary = {
        "folds": len(fold_rmse["model"]),
        "group_rmse": {n: {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}
                       for n, v in fold_rmse.items()},
    }
    return oof, summary


def run(cfg: CompanyConfig, runs_dir: str | Path = "runs", data_path: str | Path | None = None) -> Path:
    load_plugins(cfg)
    df = load_measured(cfg, data_path)
    vres = validate(cfg, df)
    vres.raise_if_failed()

    targets = cfg.targets.resolve()
    inputs = vres.input_columns
    idc, tc = cfg.dataset.id_column, cfg.dataset.time_column

    split = time_split(cfg, df)
    # 계측 품질 등 사후 정보 기반 필터는 학습·검증 구간에만 적용한다.
    # new 구간은 '계측 전'이라 품질을 모르므로 전부 예측한다.
    fitpart, filter_log = apply_row_filters(cfg, df.loc[split["train"].append(split["valid"])])
    train_idx = split["train"].intersection(fitpart.index)
    valid_idx = split["valid"].intersection(fitpart.index)
    new_idx = split["new"]
    grouped = cfg.split.method == "group"
    if grouped:
        valid_idx = train_idx  # 교차검증: 학습 그룹 전체를 그룹 밖 예측으로 평가

    X_tr, Y_tr = df.loc[train_idx, inputs], df.loc[train_idx, targets]
    X_va, Y_va = df.loc[valid_idx, inputs], df.loc[valid_idx, targets]
    X_new = df.loc[new_idx, inputs]

    prof = profile(cfg, df.loc[train_idx], inputs)

    spec, fit_idx, selection = cfg.model, train_idx, None
    if cfg.selection:
        from .selection import select

        fit_idx = train_idx if grouped else train_idx.append(valid_idx)  # 신규 구간을 뺀 전부
        selection = select(cfg, df.loc[fit_idx], inputs, targets)
        spec = cfg.candidates()[selection["selected"]]
    params, tuning = spec.params, None
    if spec.tuning:
        from .tuning import search

        params, tuning = search(cfg, spec, df.loc[fit_idx], inputs, targets)

    cfg_dump = cfg.model_dump(exclude={"source_path", "llm"})  # llm 전송 옵션은 모델과 무관
    for key in ("group_column", "partition_column"):
        if cfg_dump["split"][key] is None:
            del cfg_dump["split"][key]  # 기존 설정의 해시를 바꾸지 않는다
    if cfg_dump["model"]["tuning"] is None:
        del cfg_dump["model"]["tuning"]
    if cfg_dump["selection"] is None:
        del cfg_dump["selection"]
    if cfg_dump["llm_proposal"] is None:
        del cfg_dump["llm_proposal"]  # 손으로 쓴 설정의 해시는 이 필드와 무관해야 한다
    # layout 은 그림 표시용이라 모델 버전에 영향을 주지 않는다.
    hashed = {**cfg_dump, "targets": {k: v for k, v in cfg_dump["targets"].items() if k != "layout"}}
    cfg_hash = _hash(hashed)[:8]
    now = datetime.now(timezone.utc)
    run_id = f"{cfg.company}-{now:%Y%m%dT%H%M%SZ}-{cfg_hash}"
    model_version = f"{cfg.company}/{spec.algorithm}/{cfg_hash}"
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    # 본 모델 + 기준선 학습
    specs = _model_specs(cfg, spec, params)
    models = [fit_model(*s, X_tr, Y_tr) for s in specs]

    cv = None
    if grouped:
        valid_preds, cv = group_cross_validate(cfg, specs, df, train_idx, inputs, targets)
    else:
        valid_preds = {m.name: m.predict(X_va) for m in models}
    valid_metrics = {n: regression_metrics(Y_va.values, P, targets) for n, P in valid_preds.items()}

    # 검증 구간 예측: 화면의 판정 가능 여부를 신규 구간이 아닌 검증 구간에서 정하기 위해 남긴다.
    V = pd.DataFrame(valid_preds["model"], columns=[PRED_PREFIX + t for t in targets], index=valid_idx)
    V.insert(0, idc, df.loc[valid_idx, idc].values)
    V["predictor"] = "model"
    V["is_prediction"] = True
    V["run_id"] = run_id
    V.to_csv(run_dir / "valid_predictions.csv", index=False)

    # 후보를 비교했으면 검증 구간까지 넣어 다시 학습한다. 기준선도 같은 행으로 학습해야 비교가 공정하다.
    refit = len(fit_idx) > len(train_idx)
    if refit:
        models = [fit_model(*s, df.loc[fit_idx, inputs], df.loc[fit_idx, targets]) for s in specs]

    # 사전 예측 (new 구간) - 실측과 분리된 예측 테이블로 저장
    ood = out_of_range_counts(df.loc[fit_idx, inputs], X_new)
    pred_frames = []
    for m in models:
        P = pd.DataFrame(m.predict(X_new), columns=[PRED_PREFIX + t for t in targets], index=new_idx)
        P.insert(0, idc, df.loc[new_idx, idc].values)
        if tc:
            P.insert(1, tc, df.loc[new_idx, tc].values)
        P["predictor"] = m.name
        P["model_version"] = model_version if m.name == "model" else f"{model_version}/baseline:{m.name}"
        P["ood_input_count"] = ood.values
        P["is_prediction"] = True
        P["run_id"] = run_id
        pred_frames.append(P)
    preds = pd.concat(pred_frames, ignore_index=True)
    preds.to_csv(run_dir / "predictions.csv", index=False)

    # 본 모델만 저장한다. 기준선은 위의 성능 비교·예측에만 쓰고 파일로 남기지 않는다 (용량).
    joblib.dump({"model": models[0]}, run_dir / "models.joblib")
    data_file = Path(data_path) if data_path else cfg.dataset_path()
    meta = {
        "run_id": run_id,
        "created_at": now.isoformat(),
        "model_version": model_version,
        "config": cfg_dump,
        "config_hash": cfg_hash,
        "data_file": str(data_file),
        "data_md5": _file_md5(data_file),
        "validation_issues": vres.as_dicts(),
        "row_filter_log": filter_log,
        "split": {
            "method": cfg.split.method,
            "train_rows": len(train_idx), "valid_rows": len(valid_idx), "new_rows": len(new_idx),
            "train_time": [str(df.loc[train_idx, tc].min()), str(df.loc[train_idx, tc].max())] if tc else None,
            "valid_time": [str(df.loc[valid_idx, tc].min()), str(df.loc[valid_idx, tc].max())] if tc else None,
            "new_time": [str(df.loc[new_idx, tc].min()), str(df.loc[new_idx, tc].max())] if tc else None,
            "new_ids": df.loc[new_idx, idc].tolist(),
            "train_ids": df.loc[train_idx, idc].tolist(),
            **({"refit_ids": df.loc[fit_idx, idc].tolist()} if refit else {}),
            **({"group_column": cfg.split.group_column, "cv": cv,
                "train_groups": int(df.loc[train_idx, cfg.split.group_column].nunique()),
                "new_groups": int(df.loc[new_idx, cfg.split.group_column].nunique())} if grouped else {}),
        },
        "input_columns": inputs,
        "feature_columns": {m.name: m.pipeline.columns_ for m in models},
        "dropped_by_operators": {
            m.name: {op.name: getattr(op, "dropped_", []) for op in m.pipeline.ops if hasattr(op, "dropped_")}
            for m in models
        },
        "targets": targets,
        "model": {"algorithm": spec.algorithm, "params": params, "tuning": tuning,
                  "training": getattr(models[0].estimator, "info_", None)},
        **({"selection": selection} if selection else {}),
        "profile": prof,
        "valid_metrics": valid_metrics,
    }
    (run_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    from .reports import write_pre_report

    write_pre_report(run_dir)
    return run_dir
