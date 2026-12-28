"""Streamlit의 공정 예측 메뉴가 사용자 요청 시에만 학습·예측하는지 검사한다."""
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from osaf import process_prediction  # noqa: E402
from ui import data  # noqa: E402


def test_process_prediction_menu(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "runs"))
    path = tmp_path / "configs" / "example.json"
    path.parent.mkdir()
    config = {"numeric_inputs": ["temp"], "categorical_inputs": [], "predict_csv": "new.csv"}
    path.write_text(json.dumps(config), encoding="utf-8")
    (path.parent / "dataset.schema.json").write_text("{}", encoding="utf-8")
    run = data.runs_dir() / "process_prediction" / "demo"
    calls = []

    def validate(cfg):
        calls.append(("validate", cfg))
        return {"rows": 100, "valid_rows": 100, "excluded_rows": 0,
                "split_counts": {"train": 64, "valid": 16, "test": 20}}

    def train(cfg):
        calls.append(("train", cfg))
        run.mkdir(parents=True)
        scores = {"per_target": {"thickness": {"mae": 2, "rmse": 3, "r2": None}}, "score": 0.4}
        metrics = {"validation": {"mean": scores, "mlp": scores, "xgboost": scores},
                   "winner": "mlp", "test": scores, "warnings": []}
        (run / "manifest.json").write_text(json.dumps({"config": config}), encoding="utf-8")
        (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        return run

    def predict(run_dir):
        calls.append(("predict", run_dir))
        return pd.DataFrame({"thickness": [1.2, 1.3]}), ["unseen category"]

    monkeypatch.setattr(process_prediction, "validate", validate)
    monkeypatch.setattr(process_prediction, "train", train)
    monkeypatch.setattr(process_prediction, "predict", predict)
    at = AppTest.from_file(str(Path(__file__).parents[1] / "ui" / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value("공정 결과 예측").run()
    assert not at.exception and not calls
    assert at.selectbox[0].options == ["example.json"]
    at.button[0].click().run()
    assert calls == [("validate", path)]
    at.button[1].click().run()
    assert not at.exception and not at.error
    assert at.selectbox[1].value == "demo"
    assert calls == [("validate", path), ("train", path)]
    at.button[2].click().run()
    assert not at.exception and not at.error
    assert calls[-1] == ("predict", run)
    assert at.warning[0].value == "unseen category"
    assert at.dataframe[-1].value["thickness"].tolist() == [1.2, 1.3]


def _optuna_menu(tmp_path, monkeypatch, config, name="example.json"):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "runs"))
    path = tmp_path / "configs" / name
    path.parent.mkdir()
    path.write_text(json.dumps(config), encoding="utf-8")
    at = AppTest.from_string("from ui.process_prediction import render\nrender()").run()
    assert not at.exception and not at.error
    return path, at


def test_optuna_overrides_and_saved_metrics(tmp_path, monkeypatch):
    calls = []
    config = {"numeric_inputs": ["temp"], "categorical_inputs": [],
              "split": {"strategy": "predefined", "column": "partition"}}

    def validate(path, *, tuning):
        calls.append(("validate", path, tuning))
        return {"rows": 100, "valid_rows": 100, "excluded_rows": 0,
                "split_counts": {"train": 64, "valid": 16, "test": 20}}

    def train(path, *, tuning):
        calls.append(("train", path, tuning))
        run = data.runs_dir() / "process_prediction" / "demo"
        run.mkdir(parents=True)
        scores = {"per_target": {"thickness": {"mae": 2, "rmse": 3, "r2": 0.8}}, "score": 0.4}
        summary = {"best_params": {"width": 32}, "best_steps": [4], "best_score": 0.25,
                   "completed_trials": 2, "pruned_trials": 1, "seconds": 1.2,
                   "best_folds": [dict(fit_rows=42, valid_rows=22, train_score=0.125,
                                       valid_score=0.25, steps=[4], iterations=[6])]}
        metrics = {"validation": {"mean": scores, "mlp": {**scores, "tuning": summary}},
                   "winner": "mlp", "test": scores, "warnings": []}
        manifest = {"config": {**config, "tuning": tuning}}
        (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        return run

    monkeypatch.setattr(process_prediction, "validate", validate)
    monkeypatch.setattr(process_prediction, "train", train)
    path, at = _optuna_menu(tmp_path, monkeypatch, config)
    assert not at.checkbox[0].value and not at.number_input
    at.checkbox[0].check().run()
    assert [w.value for w in at.number_input] == [20, 3, 500, 30]
    at.number_input[0].set_value(3)
    at.number_input[2].set_value(8).run()
    assert at.number_input[3].value <= 8
    at.number_input[3].set_value(2)
    at.text_input[0].set_value(" WAFER_ID ").run()
    assert not calls
    settings = dict(trials=3, folds=3, max_steps=8, patience=2, group_column="WAFER_ID")
    at.button[0].click().run()
    at.button[1].click().run()
    assert not at.exception and not at.error
    assert calls == [("validate", path, settings), ("train", path, settings)]
    assert json.loads(path.read_text(encoding="utf-8")) == config
    assert any("Optuna" in exp.label for exp in at.expander)
    assert any("width" in value.value for value in at.json)
    assert any(0.25 in frame.value.values for frame in at.dataframe)
    assert any("검증 − 학습" in frame.value.columns for frame in at.dataframe)
    assert all("채택 설정" not in frame.value.columns for frame in at.dataframe)


@pytest.mark.parametrize("winner,header", [
    ("mlp", "MLP · 기본 설정"),
    ("xgboost_tuned_below", "XGBoost · 상한 미만 · 튜닝 설정"),
])
def test_optuna_choices_include_filtered_candidates(tmp_path, monkeypatch, winner, header):
    cfg = {"numeric_inputs": ["x"], "categorical_inputs": [], "compare_train_below": 1000}
    _, at = _optuna_menu(tmp_path, monkeypatch, cfg)
    run = data.runs_dir() / "process_prediction" / "demo"
    run.mkdir(parents=True)
    stats = {"per_target": {"y": {"mae": 1, "rmse": 2, "r2": 0.8}}}
    valid = {"mean": {**stats, "score": 1.1}}
    pairs = {}
    for name, trial, base, tuned in [
        ("mlp", "mlp_tuned", 0.2 if winner == "mlp" else 0.5, 0.7),
        ("xgboost", "xgboost_tuned", 0.9, 0.6),
        ("mlp_below", "mlp_tuned_below", 0.8, 0.8),
        ("xgboost_below", "xgboost_tuned_below", 0.6, 0.3),
    ]:
        valid[name], valid[trial] = {**stats, "score": base}, {**stats, "score": tuned}
        pairs[name] = {"default": name, "tuned": trial, "adopted": trial if tuned < base else name}
    metrics = {"validation": valid, "winner": winner.split("_")[0], "selected": winner,
               "setting_choices": pairs, "test": stats, "warnings": []}
    (run/"manifest.json").write_text(json.dumps({"config": cfg}), encoding="utf-8")
    (run/"metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    at.run()
    assert not at.exception and not at.error
    assert any(f"선택 모델 · {header}" in line.value for line in at.markdown)
    table = at.dataframe[0].value.set_index("모델")
    assert table.loc["MLP", "채택 설정"] == "기본 설정"
    assert table.loc["XGBoost", "채택 설정"] == "튜닝 설정"
    assert table.loc["MLP · 상한 미만", "채택 설정"] == "기본 설정"
    assert table.loc["XGBoost · 상한 미만", "채택 점수"] == 0.3


def test_optuna_config_can_be_turned_off(tmp_path, monkeypatch):
    calls = []

    def validate(path, *, tuning):
        calls.append(tuning)
        return {"rows": 100, "valid_rows": 100, "excluded_rows": 0,
                "split_counts": {"train": 64, "valid": 16, "test": 20}}

    monkeypatch.setattr(process_prediction, "validate", validate)
    config = {"split": {"strategy": "time", "column": "date"},
              "tuning": {"trials": 8, "folds": 4, "max_steps": 20, "patience": 3}}
    path, at = _optuna_menu(tmp_path, monkeypatch, config)
    assert at.checkbox[0].value and not at.text_input
    assert [w.value for w in at.number_input] == [8, 4, 20, 3]
    at.button[0].click().run()
    at.checkbox[0].uncheck().run()
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert calls == [config["tuning"], None]
    assert json.loads(path.read_text(encoding="utf-8")) == config


def test_cmp_optuna_defaults_to_wafer_groups(tmp_path, monkeypatch):
    config = {"split": {"strategy": "predefined", "column": "PARTITION"}}
    _, at = _optuna_menu(tmp_path, monkeypatch, config, "company_d_cmp.json")
    assert any("validation" in item.value for item in at.caption)
    at.checkbox[0].check().run()
    assert not at.exception and not at.error
    assert at.text_input[0].value == "WAFER_ID"
