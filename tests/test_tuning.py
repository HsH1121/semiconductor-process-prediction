"""YAML의 model.tuning: 학습 구간 안의 교차검증으로 파라미터를 찾는다."""
import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from osaf import experiment, tuning
from osaf.config import ModelSpec
from osaf.experiment import run
from osaf.folds import make_folds
from osaf.loader import load_measured
from osaf.validator import validate

from .conftest import make_toy, write_cfg

pytest.importorskip("optuna")

FAST = {"trials": 3, "folds": 2, "patience": 5}
MODELS = {
    "xgboost": {"algorithm": "xgboost", "params": {"n_estimators": 60, "max_depth": 3}},
    "mlp": {"algorithm": "mlp", "params": {"device": "cpu", "max_epochs": 40}},
}


def _config(toy, tmp_path, **changes):
    _, _, d = toy
    d.update(changes)
    return write_cfg(tmp_path, d)


def test_time_folds_predict_later_blocks(toy, tmp_path):
    cfg = _config(toy, tmp_path)
    rows = pd.DataFrame({"ts": np.repeat(pd.date_range("2024-01-01", periods=30), 2)})  # 같은 시각 두 행씩
    folds = make_folds(cfg, rows, 5)
    assert len(folds) == 5
    for fit, held in folds:
        assert rows.ts[fit].max() < rows.ts[held].min()
        assert len(fit) >= len(rows) / 2 and (rows.ts[held].value_counts() == 2).all()
    assert folds[-1][1][-1] == len(rows) - 1  # 마지막 구간까지 검증한다
    assert len(make_folds(cfg, rows[:6], 5)) == 2  # 시각이 3개뿐이면 줄인다
    with pytest.raises(ValueError, match="시각"):
        make_folds(cfg, rows[:2], 5)


def test_group_and_random_folds(toy, tmp_path):
    rows = pd.DataFrame({"lot": np.repeat(list("ABCDEFG"), 4)})
    grouped = _config(toy, tmp_path, split={"method": "group", "group_column": "lot"})
    shuffled = _config(toy, tmp_path, split={"method": "random"})
    for cfg in (grouped, shuffled):
        folds = make_folds(cfg, rows, 5)
        assert sorted(np.concatenate([held for _, held in folds])) == list(range(len(rows)))
        assert all((np.diff(fit) > 0).all() for fit, _ in folds)  # 행 순서를 지킨다
    for fit, held in make_folds(grouped, rows, 5):
        assert not set(rows.lot[fit]) & set(rows.lot[held])
    assert len(make_folds(grouped, rows[:12], 5)) == 3


@pytest.mark.parametrize("name", MODELS)
def test_search_starts_from_yaml_params_and_fits_only_fold_rows(toy, tmp_path, monkeypatch, name):
    if name == "mlp":
        pytest.importorskip("torch")
    cfg = _config(toy, tmp_path, model={**MODELS[name], "tuning": FAST})
    rows = load_measured(cfg).sort_values("ts")[:200]
    inputs, targets = ["S0", "S2", "tool"], ["T1", "T2", "T3", "T4", "T5"]
    seen, tried = [], []
    real_pipeline, tuner = tuning.fit_pipeline, tuning.TUNERS[name]
    monkeypatch.setattr(tuning, "fit_pipeline", lambda n, a, ops, X: seen.append(len(X)) or real_pipeline(n, a, ops, X))
    fit = lambda params, *rest: tried.append(params) or tuner.fit(params, *rest)  # noqa: E731
    monkeypatch.setitem(tuning.TUNERS, name, tuning.Tuner(tuner.start, tuner.suggest, fit, tuner.steps, tuner.max_targets))
    cfg.features.operators = [o for o in cfg.features.operators if o.name in ("impute", "one_hot")]
    params, log = tuning.search(cfg, cfg.model, rows, inputs, targets)

    assert seen == [len(fit) for fit, _ in make_folds(cfg, rows, 2)]
    start = tuner.start(cfg.model.params)
    assert {k: start[k] for k in cfg.model.params} == cfg.model.params
    assert all(tried[0][k] == start[k] for k in tuner.suggest(_AnyTrial()))
    assert set(cfg.model.params) <= set(params) and 1 <= params[tuner.steps]
    assert log["score"] <= log["first_score"] and log["trials"] == 3
    assert log["targets"] == (["T1", "T3", "T5"] if name == "xgboost" else targets)
    json.dumps([params, log], allow_nan=False)


class _AnyTrial:
    """탐색하는 파라미터 이름만 얻는다."""

    def __getattr__(self, _):
        return lambda *args, **kwargs: None


def test_run_tunes_on_training_rows_and_params_reproduce_the_model(toy, tmp_path, monkeypatch):
    df, _, d = toy
    d["model"] = {**MODELS["xgboost"], "tuning": FAST}
    searched = []
    real = tuning.search
    monkeypatch.setattr(tuning, "search", lambda cfg, spec, rows, *rest: searched.append(set(rows["wid"]))
                        or real(cfg, spec, rows, *rest))
    rd = run(write_cfg(tmp_path, d), tmp_path / "runs")
    meta = json.loads((rd / "metadata.json").read_text(encoding="utf-8"))
    assert searched == [set(meta["split"]["train_ids"])]  # 검증·신규 구간은 보지 않는다
    assert meta["config"]["model"]["tuning"] == FAST
    report = (rd / "pre_report.md").read_text(encoding="utf-8")
    assert "튜닝: 3회 시도" in report and f"\"n_estimators\": {meta['model']['params']['n_estimators']}" in report

    d["model"] = {"algorithm": "xgboost", "params": meta["model"]["params"]}
    again = run(write_cfg(tmp_path, d), tmp_path / "again")
    a, b = (pd.read_csv(p / "predictions.csv").filter(like="pred__") for p in (rd, again))
    pd.testing.assert_frame_equal(a, b)


def test_group_validation_uses_tuned_params(tmp_path, toy, monkeypatch):
    _, data, d = toy
    df = make_toy(n=120)
    df["lot"] = [f"L{i // 30}" for i in range(len(df))]
    df.to_csv(data, index=False)
    d.update(split={"method": "group", "group_column": "lot"}, model={**MODELS["xgboost"], "tuning": FAST}, baselines=[])
    used = []
    real = experiment.fit_model
    monkeypatch.setattr(experiment, "fit_model", lambda name, algorithm, params, *rest: used.append(params)
                        or real(name, algorithm, params, *rest))
    rd = run(write_cfg(tmp_path, d), tmp_path / "runs")
    meta = json.loads((rd / "metadata.json").read_text(encoding="utf-8"))
    assert used == [meta["model"]["params"]] * 4  # 최종 모델 1 + 그룹 3개
    assert "검증 행도 본 모델을 고르는 데 쓰였으므로" in (rd / "pre_report.md").read_text(encoding="utf-8")


def test_tuning_settings_are_checked(toy, tmp_path):
    cfg = _config(toy, tmp_path, model={"algorithm": "linear", "tuning": {}})
    assert "not_tunable" in {i.code for i in validate(cfg, load_measured(cfg)).issues}
    for bad in ({"trials": 0}, {"folds": 1}, {"trails": 5}):
        with pytest.raises(ValidationError):
            ModelSpec(algorithm="xgboost", tuning=bad)


def test_runs_without_tuning_are_recorded_as_before(toy, tmp_path):
    _, _, d = toy
    rd = run(write_cfg(tmp_path, d), tmp_path / "runs")
    meta = json.loads((rd / "metadata.json").read_text(encoding="utf-8"))
    assert set(meta["config"]["model"]) == {"algorithm", "params"}
    assert meta["model"]["tuning"] is None and "튜닝:" not in (rd / "pre_report.md").read_text(encoding="utf-8")
