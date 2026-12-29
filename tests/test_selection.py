"""YAML의 selection: model과 후보를 반복 검증으로 비교해 가장 좋은 것을 본 모델로 쓴다."""
import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from osaf import experiment, selection, tuning
from osaf.config import CompanyConfig
from osaf.experiment import run
from osaf.folds import make_folds
from osaf.loader import load_measured
from osaf.metrics import mean_score, normalized_rmse
from osaf.reports import write_post_report
from osaf.validator import validate

from .conftest import make_toy, write_cfg


@pytest.fixture
def config(toy):
    """타깃이 입력의 선형 결합이라 linear 후보가 이기는 설정."""
    _, _, d = toy
    d["features"]["operators"] = [o for o in d["features"]["operators"] if o["name"] in ("impute", "one_hot")]
    d["model"] = {"algorithm": "random_forest", "params": {"n_estimators": 10}}
    d["selection"] = {"candidates": [{"algorithm": "mean"}, {"algorithm": "linear"}], "folds": 3}
    d["baselines"] = d["baselines"][:1]
    return d


def _meta(rd):
    return json.loads((rd / "metadata.json").read_text(encoding="utf-8"))


def test_best_candidate_becomes_the_model(config, tmp_path):
    rd = run(write_cfg(tmp_path, config), tmp_path / "runs")
    meta = _meta(rd)
    sel = meta["selection"]
    assert sel["selected"] == "linear" and list(sel["candidates"]) == ["random_forest", "mean", "linear"]
    assert meta["model"]["algorithm"] == "linear" and "/linear/" in meta["model_version"]
    for r in sel["candidates"].values():
        assert len(r["fold_scores"]) == 3 and r["score"] == pytest.approx(mean_score(r["fold_scores"]))
    assert sel["candidates"]["linear"]["score"] < 0.3 < 0.8 < sel["candidates"]["mean"]["score"]

    write_post_report(rd)
    for name in ("pre_report.md", "post_report.md"):
        text = (rd / name).read_text(encoding="utf-8")
        assert "알고리즘 linear" in text
    pre = (rd / "pre_report.md").read_text(encoding="utf-8")
    assert "## 성능 (모델 후보 비교)" in pre and "| linear (선택) |" in pre and "검증 행도 본 모델을 고르는 데" in pre


def test_new_rows_are_unseen_and_the_final_model_uses_the_rest(config, tmp_path, monkeypatch):
    fits = []

    def spy(module):
        real = module.fit_model

        def fit(name, algorithm, params, specs, X, Y):
            fits.append((module.__name__, name, list(X.index)))
            return real(name, algorithm, params, specs, X, Y)

        monkeypatch.setattr(module, "fit_model", fit)

    spy(experiment)
    spy(selection)
    cfg = write_cfg(tmp_path, config)
    meta = _meta(run(cfg, tmp_path / "runs"))
    ids = load_measured(cfg)["wid"]
    train, new = meta["split"]["train_ids"], set(meta["split"]["new_ids"])
    rest = meta["split"]["refit_ids"]
    assert rest[:len(train)] == train and len(rest) == len(train) + meta["split"]["valid_rows"]
    compared = [set(ids[rows]) for module, _, rows in fits if module == "osaf.selection"]
    assert len(compared) == 3 * 3 and all(rows < set(rest) for rows in compared)
    final = [(name, ids[rows].tolist()) for module, name, rows in fits if module == "osaf.experiment"]
    # 학습 구간으로 검증 성능을 잰 뒤, 본 모델과 기준선 모두 학습+검증 구간으로 다시 학습한다.
    assert final == [("model", train), ("mean", train), ("model", rest), ("mean", rest)]
    assert not new & set(rest)


def test_tuned_candidate_searches_inside_each_fold(config, tmp_path, monkeypatch):
    searched = []

    def search(cfg, spec, rows, inputs, targets):
        searched.append(list(rows.index))
        return {"n_estimators": 5}, {"trials": 1, "pruned": 0, "failed": 0, "folds": 2, "targets": targets,
                                     "first_score": 0.5, "score": 0.4, "seconds": 0.0}

    monkeypatch.setattr(selection, "search", search)
    monkeypatch.setattr(tuning, "search", search)
    config["model"] = {"algorithm": "mean"}
    config["selection"]["candidates"] = [{"algorithm": "xgboost", "tuning": {}}]
    cfg = write_cfg(tmp_path, config)
    meta = _meta(run(cfg, tmp_path / "runs"))
    df = load_measured(cfg)
    rest = df.index[df["wid"].isin(meta["split"]["refit_ids"])]
    folds = make_folds(cfg, df.loc[rest], 3)
    assert searched == [list(rest[fit]) for fit, _ in folds] + [list(rest)]  # 분할마다 학습 쪽 행만, 마지막에 전체
    assert meta["selection"]["selected"] == "xgboost_tuned"
    assert meta["selection"]["candidates"]["xgboost_tuned"]["fold_params"] == [{"n_estimators": 5}] * 3
    assert meta["model"]["params"] == {"n_estimators": 5} and meta["model"]["tuning"]["score"] == 0.4


def test_equal_scores_keep_the_first_candidate(config, tmp_path):
    config["model"] = {"algorithm": "linear"}
    config["selection"]["candidates"] = [{"algorithm": "linear", "name": "same"}]
    assert _meta(run(write_cfg(tmp_path, config), tmp_path / "runs"))["selection"]["selected"] == "linear"


def test_scores_compare_by_ratio():
    # 극단값이 몰린 한 분할이 나머지 네 분할의 결과를 뒤집지 않는다.
    good, bad = [0.1] * 4 + [2.4], [0.2] * 4 + [1.9]
    assert np.mean(good) > np.mean(bad) and mean_score(good) < mean_score(bad)
    train = np.array([[0.0, 5.0], [2.0, 5.0]])  # 두 번째 타깃은 상수
    assert normalized_rmse([[3.0, 6.0]], [[1.0, 5.0]], train) == pytest.approx((2 / 1 + 1) / 2)


def test_group_split_compares_whole_groups(config, tmp_path):
    df = make_toy(n=240)
    df["lot"] = [f"L{i // 40}" for i in range(len(df))]
    df.to_csv(config["dataset"]["path"], index=False)
    config["split"] = {"method": "group", "group_column": "lot"}
    rd = run(write_cfg(tmp_path, config), tmp_path / "runs")
    meta = _meta(rd)
    assert meta["selection"]["selected"] == "linear" and len(meta["selection"]["folds"]) == 3
    assert "refit_ids" not in meta["split"]  # 그룹 분할은 원래 학습 그룹 전체로 최종 모델을 만든다
    assert "검증 행도 본 모델을 고르는 데" in (rd / "pre_report.md").read_text(encoding="utf-8")


def test_candidate_settings_are_checked(config, tmp_path):
    config["selection"]["candidates"] = [{"algorithm": "random_forest"}]
    with pytest.raises(ValidationError, match="이름이 겹칩니다"):
        CompanyConfig.model_validate(config)
    config["selection"]["candidates"] = [{"algorithm": "nope"}, {"algorithm": "linear", "tuning": {}}]
    cfg = write_cfg(tmp_path, config)
    found = {(i.code, i.message.split(":")[0]) for i in validate(cfg, load_measured(cfg)).issues}
    assert {("unknown_algorithm", "selection/nope"), ("not_tunable", "selection/linear_tuned")} <= found


def test_missing_values_stop_before_the_comparison(config, tmp_path, monkeypatch):
    config["features"]["operators"] = [{"name": "one_hot", "params": {"columns": ["tool"]}}]
    monkeypatch.setattr(selection, "fit_model", lambda *a: pytest.fail("비교를 시작하면 안 된다"))
    with pytest.raises(ValueError, match="linear.*impute"):
        run(write_cfg(tmp_path, config), tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_streamlit_shows_the_comparison(config, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from .test_ui import APP

    run(write_cfg(tmp_path, config), tmp_path / "runs")
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "runs"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "모델 후보 비교" in [s.value for s in at.subheader]
    table = next(t.value for t in at.dataframe if "후보" in t.value)
    assert table["후보"].tolist()[0] == "linear" and table["선택"].tolist() == ["✅", "", ""]


def test_web_prediction_compares_inputs_with_the_refit_rows(config, tmp_path):
    pytest.importorskip("fastapi")
    from api.predict import create_pre_report

    rd = run(write_cfg(tmp_path, config), tmp_path / "runs")
    meta = _meta(rd)
    df = pd.read_csv(config["dataset"]["path"])
    new = df[df["wid"].isin(meta["split"]["new_ids"])]
    made = create_pre_report(rd, meta, new[["wid", "ts", *meta["input_columns"]]].to_csv(index=False), tmp_path / "runs")
    again = pd.read_csv(tmp_path / "runs" / made / "predictions.csv").set_index("wid")
    first = pd.read_csv(rd / "predictions.csv").query("predictor == 'model'").set_index("wid").loc[again.index]
    pd.testing.assert_series_equal(again["ood_input_count"], first["ood_input_count"])
    np.testing.assert_allclose(again.filter(like="pred__"), first.filter(like="pred__"))
