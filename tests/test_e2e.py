"""E2E 스모크 테스트: YAML만 바꿔서 두 회사(다른 컬럼명·지점 수)를 끝까지 돌린다."""
import json
import math
from xml.etree import ElementTree

import pandas as pd
import pytest

from osaf.experiment import run
from osaf.reports import write_post_report
from osaf.wafermap import spiral_positions

from .conftest import base_config, make_toy, write_cfg


def _run(tmp_path, d):
    cfg = write_cfg(tmp_path, d, f"{d['company']}.yaml")
    return run(cfg, tmp_path / "runs")


def test_end_to_end_company_one(toy, tmp_path):
    df, _, d = toy
    rd = _run(tmp_path, d)
    meta = json.loads((rd / "metadata.json").read_text(encoding="utf-8"))
    vm = meta["valid_metrics"]
    assert vm["model"]["overall"]["rmse"] < vm["mean"]["overall"]["rmse"]

    preds = pd.read_csv(rd / "predictions.csv")
    assert preds["is_prediction"].all()
    assert set(preds["predictor"]) == {"model", "mean", "linear"}
    # 예측 대상은 시간상 가장 뒤 구간이고 학습 ID와 겹치지 않는다
    assert not set(meta["split"]["new_ids"]) & set(meta["split"]["train_ids"])
    assert pd.to_datetime(meta["split"]["new_time"][0]) > pd.to_datetime(meta["split"]["train_time"][1])
    # 예측 파일에는 실측 타깃 컬럼이 없다
    assert not {"T1", "T2"} & set(preds.columns)

    pre = (rd / "pre_report.md").read_text(encoding="utf-8")
    assert "사전 보고서" in pre and "합성 데이터 기준" in pre

    post = write_post_report(rd)
    text = post.read_text(encoding="utf-8")
    assert "사후 보고서" in text and "재학습 후보" in text
    cand = pd.read_csv(rd / "retrain_candidates.csv")
    assert (cand["source"] == "measured").all()
    assert set(cand["wid"]) <= set(meta["split"]["new_ids"])


def test_second_company_yaml_only(tmp_path):
    """다른 컬럼명(P*, Y*)과 지점 수(3)인 회사도 코어 수정 없이 YAML만으로 동작."""
    df = make_toy(n=300, n_sensors=6, n_points=3, prefix="P", tprefix="Y", seed=1)
    data = tmp_path / "b.csv"
    df.to_csv(data, index=False)
    d = base_config(data, n_points=3, prefix="P", tprefix="Y", company="toy_b")
    d["model"] = {"algorithm": "xgboost", "params": {"n_estimators": 50}}
    rd = _run(tmp_path, d)
    meta = json.loads((rd / "metadata.json").read_text(encoding="utf-8"))
    assert meta["targets"] == ["Y1", "Y2", "Y3"]
    write_post_report(rd)
    assert (rd / "post_report.md").exists()


def test_invalid_config_stops_before_training(toy, tmp_path):
    _, _, d = toy
    d["inputs"]["columns"] = ["S0", "T1"]
    with pytest.raises(ValueError):
        _run(tmp_path, d)
    assert not (tmp_path / "runs").exists()


def test_wafer_maps(toy, tmp_path):
    _, data, d = toy
    d["targets"]["layout"] = "spiral"
    rd = _run(tmp_path, d)
    write_post_report(rd)
    for kind in ("pre", "post"):
        svg = ElementTree.parse(rd / f"wafer_map_{kind}.svg")  # 올바른 XML
        assert any(e.text and e.text.startswith("지점 5:") for e in svg.iter())
        assert f"](wafer_map_{kind}.svg)" in (rd / f"{kind}_report.md").read_text(encoding="utf-8")
    radii = [math.hypot(*p) for p in spiral_positions(17)]
    assert radii == sorted(radii) and radii[0] == 0
