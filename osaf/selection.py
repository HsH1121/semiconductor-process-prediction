"""본 모델 후보 비교 (YAML의 selection).

신규 구간을 뺀 행을 여러 번 나눠 모든 후보를 같은 행에서 검증한다. 튜닝 후보는 나눌 때마다 학습 쪽 행만으로
다시 탐색하므로, 검증 행이 파라미터를 고르는 데 쓰이지 않는다.
"""
from __future__ import annotations

import logging
from time import perf_counter

import numpy as np
import pandas as pd

from .config import CompanyConfig
from .experiment import fit_model, fit_pipeline
from .folds import make_folds
from .metrics import mean_score, normalized_rmse
from .tuning import search

log = logging.getLogger(__name__)


def select(cfg: CompanyConfig, rows: pd.DataFrame, inputs: list[str], targets: list[str]) -> dict:
    """후보별 점수와 선택한 후보 이름. rows는 신규 구간을 뺀 행이다."""
    candidates, operators = cfg.candidates(), cfg.features.operators
    for name, spec in candidates.items():  # 결측 처리 누락은 오래 걸리는 비교를 시작하기 전에 알린다
        fit_pipeline(name, spec.algorithm, operators, rows[inputs])
    folds = make_folds(cfg, rows, cfg.selection.folds)
    results = {name: {"algorithm": spec.algorithm, "tuned": bool(spec.tuning), "score": None, "fold_scores": [],
                      "fold_rmse": [], "seconds": 0.0, **({"fold_params": []} if spec.tuning else {})}
               for name, spec in candidates.items()}
    for i, (fit, held) in enumerate(folds, 1):
        train, valid = rows.iloc[fit], rows.iloc[held]
        for name, spec in candidates.items():
            began, params, r = perf_counter(), spec.params, results[name]
            if spec.tuning:
                params, _ = search(cfg, spec, train, inputs, targets)
                r["fold_params"].append(params)
            model = fit_model(name, spec.algorithm, params, operators, train[inputs], train[targets])
            pred, actual = model.predict(valid[inputs]), valid[targets].to_numpy(float)
            r["fold_scores"].append(normalized_rmse(actual, pred, train[targets]))
            r["fold_rmse"].append(float(np.sqrt(((pred - actual) ** 2).mean(axis=0)).mean()))
            r["seconds"] = round(r["seconds"] + perf_counter() - began, 1)
            log.info("후보 비교 %d/%d %s: %.4f", i, len(folds), name, r["fold_scores"][-1])
    for r in results.values():
        r["score"] = mean_score(r["fold_scores"])
    selected = min(results, key=lambda name: results[name]["score"])
    log.info("선택: %s (점수 %.4f)", selected, results[selected]["score"])
    return {"selected": selected, "rows": len(rows), "candidates": results,
            "folds": [{"train_rows": len(fit), "valid_rows": len(held)} for fit, held in folds]}
