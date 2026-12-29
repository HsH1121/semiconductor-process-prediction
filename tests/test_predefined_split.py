"""split.method=predefined: 데이터에 적힌 train / valid / test 구분을 그대로 쓴다."""
import json

import pandas as pd
import pytest
from pydantic import ValidationError

from osaf.config import CompanyConfig
from osaf.experiment import run
from osaf.loader import load_measured
from osaf.reports import write_post_report
from osaf.validator import validate

from .conftest import make_toy, write_cfg


@pytest.fixture
def config(toy):
    """시간 컬럼이 없고, 행마다 구분이 적힌 데이터."""
    _, data, d = toy
    df = make_toy().drop(columns="ts")
    df["part"] = ["train", "train", "test", "train", "valid"] * (len(df) // 5)
    df.to_csv(data, index=False)
    del d["dataset"]["time_column"]
    d["split"] = {"method": "predefined", "partition_column": "part"}
    return d


def test_marked_rows_are_used_as_they_are(config, tmp_path):
    rd = run(write_cfg(tmp_path, config), tmp_path / "runs")
    meta = json.loads((rd / "metadata.json").read_text(encoding="utf-8"))
    df = pd.read_csv(config["dataset"]["path"])
    ids = {part: set(df.loc[df["part"] == part, "wid"]) for part in ("train", "valid", "test")}
    good = set(df.loc[df["qc"] == "good", "wid"])
    train, new = meta["split"]["train_ids"], meta["split"]["new_ids"]
    assert set(train) == ids["train"] & good and set(new) == ids["test"]  # 신규 구간은 품질로 거르지 않는다
    assert set(pd.read_csv(rd / "valid_predictions.csv")["wid"]) == ids["valid"] & good
    assert train != sorted(train)  # 파일이 ID 순이어도 학습 행은 섞여 있다
    assert "part" not in meta["input_columns"]
    write_post_report(rd)
    pre, post = ((rd / f"{n}_report.md").read_text(encoding="utf-8") for n in ("pre", "post"))
    assert "데이터에 표시된 학습·검증·신규 구분" in pre and "신규 구간: 시간 컬럼 없음" in post
    assert "None" not in pre + post
    # 시간 컬럼이 없으면 구간과 미리보기 표에서 시간 칸을 뺀다
    assert f"학습 {len(train)}행, 검증" in pre and "| wid | 예측 평균 |" in pre


def test_candidates_are_compared_without_the_test_rows(config, tmp_path):
    config["selection"] = {"candidates": [{"algorithm": "linear"}], "folds": 3}
    meta = json.loads((run(write_cfg(tmp_path, config), tmp_path / "runs") / "metadata.json").read_text(encoding="utf-8"))
    split = meta["split"]
    assert meta["selection"]["rows"] == len(split["refit_ids"]) == split["train_rows"] + split["valid_rows"]
    assert not set(split["refit_ids"]) & set(split["new_ids"])


@pytest.mark.parametrize("change", [{"valid": None}, {"valid": "VALID"}, {"valid": "valid "}, {"test": "train"}])
def test_wrong_marks_are_rejected(config, tmp_path, change):
    df = pd.read_csv(config["dataset"]["path"])
    df["part"] = df["part"].replace(change) if None not in change.values() else df["part"].where(df["part"] != "valid")
    df.to_csv(config["dataset"]["path"], index=False)
    cfg = write_cfg(tmp_path, config)
    assert "bad_partition" in [i.code for i in validate(cfg, load_measured(cfg)).issues]


def test_mark_column_must_exist_and_is_not_an_input(config, tmp_path):
    config["inputs"]["columns"] = ["S0", "part"]
    cfg = write_cfg(tmp_path, config)
    assert "group_as_input" in [i.code for i in validate(cfg, load_measured(cfg)).issues]
    config["split"]["partition_column"] = "nope"
    cfg = write_cfg(tmp_path, config)
    assert "missing_column" in [i.code for i in validate(cfg, load_measured(cfg)).issues]
    for split in ({"method": "predefined"}, {"method": "time", "partition_column": "part"}):
        with pytest.raises(ValidationError, match="partition_column"):
            CompanyConfig.model_validate({**config, "split": split})
