"""UI 스모크 테스트: 합성 데이터 run을 만들고 화면이 예외 없이 그려지는지 확인한다."""
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from osaf.config import load_config  # noqa: E402
from osaf.experiment import run  # noqa: E402
from osaf.loader import resolve_inputs  # noqa: E402
from osaf.reports import write_post_report  # noqa: E402
from ui import data  # noqa: E402

from .conftest import write_cfg  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")


def test_ui_renders_run(toy, tmp_path, monkeypatch):
    _, _, d = toy
    rd = run(write_cfg(tmp_path, d), tmp_path / "runs")
    write_post_report(rd)
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "runs"))

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    company, item, chosen_run = at.sidebar.selectbox
    assert (company.value, item.value, chosen_run.value) == ("toy", "toy", rd)

    meta = data.read_json(rd / "metadata.json")
    preds = data.load_predictions(rd)
    wid = preds["wid"].iloc[0]
    prof = data.wafer_profile(preds, data.load_run_measured(meta), meta, wid)
    assert list(prof.columns) == ["지점", "타깃", "예측", "실측"]
    assert len(prof) == len(meta["targets"])


def test_ui_shows_wafer_map(toy, tmp_path, monkeypatch):
    _, _, d = toy
    d["targets"]["layout"] = "spiral"
    rd = run(write_cfg(tmp_path, d), tmp_path / "runs")
    write_post_report(rd)
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "runs"))

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.get("image")) == 4  # 한눈에 보기 1 + 선택 웨이퍼 1 + 사전·사후 보고서 그림 2


def test_ui_selects_company_then_element(toy, tmp_path, monkeypatch):
    _, data_file, d = toy
    for name in ("c8cbad07f_rs", "c8cbad07f", "c1fd05ba0"):
        run(write_cfg(tmp_path, {**d, "company": name}, f"{name}.yaml"), tmp_path / "runs")
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "runs"))

    at = AppTest.from_file(APP, default_timeout=60).run()
    company, item, _ = at.sidebar.selectbox
    assert list(company.options) == ["A사", "B사"] and list(item.options) == ["두께", "면저항"]
    item.select("c8cbad07f_rs").run()
    assert not at.exception and "c8cbad07f_rs" in at.sidebar.selectbox[2].value.name
    assert list(at.multiselect[0].value) == ["두께", "면저항"]
    at.multiselect[0].unselect("두께").run()
    assert not at.exception
    at.sidebar.selectbox[0].select("B사").run()
    assert not at.exception and "c1fd05ba0" in at.sidebar.selectbox[2].value.name


def test_picking_table_row_sets_wafer(toy, tmp_path, monkeypatch):
    """AppTest 는 표 클릭을 흉내낼 수 없어 콜백을 직접 확인한다."""
    import streamlit as st

    state = {"t": {"selection": {"rows": [2]}}}
    monkeypatch.setattr(st, "session_state", state)
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "none"))
    from ui.app import pick_wafer

    pick_wafer("t", "w", ["W1", "W2", "W3"])
    assert state["w"] == "W3"
    state["t"]["selection"]["rows"] = []  # 선택 해제는 현재 웨이퍼를 유지한다
    pick_wafer("t", "w", ["W1", "W2", "W3"])
    assert state["w"] == "W3"


def test_ui_without_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "none"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception  # example_run (예측 파일 없음)도 그려져야 한다


def test_company_a_configs_block_all_measurements():
    """두께·면저항·비저항은 서로 계산되므로, 어느 것을 예측하든 셋 다 입력이 될 수 없다."""
    measured = [f"RAW_VALUE_{kind}{i}" for kind in ("", "r_", "t_") for i in range(1, 18)]
    for path in data.list_configs():
        if path.name.startswith("company_a"):
            cfg = load_config(path)
            assert resolve_inputs(cfg, measured + ["mean_thickness", "sensor"]) == ["sensor"], path.name


def test_detection_and_trust():
    lo, hi = pd.Series({"a": 0.0, "b": 0.0}), pd.Series({"a": 1.0, "b": 1.0})
    actual = pd.DataFrame({"a": [2.0, 0.5, 2.0], "b": [0.5, -1.0, 0.5]}, index=["w1", "w2", "w3"])
    pred = pd.DataFrame({"a": [2.0, 0.5, 0.5], "b": [0.5, 0.5, 0.5]}, index=["w1", "w2", "w3"])
    d = data.detection(pred, actual, lo, hi)
    assert (d["out"], d["flagged"], d["hit"]) == (3, 1, 1)
    assert data.trust(d) == (True, False)  # 주의는 맞지만 대부분 놓치므로 '정상'은 말하지 않는다
    assert data.trust(data.detection(actual, actual, lo, hi)) == (True, True)
    assert data.trust(None) == (False, False)


def test_run_saves_validation_predictions(toy, tmp_path):
    _, _, d = toy
    rd = run(write_cfg(tmp_path, d), tmp_path / "runs")
    meta = data.read_json(rd / "metadata.json")
    valid = data.load_valid_predictions(rd)
    assert valid["is_prediction"].all()
    assert len(valid) == meta["split"]["valid_rows"]
    assert not set(valid["wid"]) & set(meta["split"]["new_ids"])
