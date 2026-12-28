import hashlib
import json

import pandas as pd
import pytest

from osaf.process_prediction.dataset import DatasetConfig, load_config, prepare, read_inputs


def config(path, **overrides):
    params = dict(
        train_csv=str(path), numeric_inputs=["x"], categorical_inputs=["tool"],
        targets=["a", "b"], split={"strategy": "random"}, device="cpu",
    )
    return DatasetConfig(**(params | overrides))


def test_strict_config(tmp_path):
    path = tmp_path / "config.json"
    cfg = config("train.csv", units={"b": "nm"})
    path.write_text(cfg.model_dump_json(exclude_none=True), encoding="utf-8-sig")
    assert load_config(path) == cfg
    path.write_text('{"device":"cpu","device":"cuda"}')
    with pytest.raises(ValueError, match="device"):
        load_config(path)


@pytest.mark.parametrize("bad", [
    {"targets": ["x"]}, {"targets": ["is_prediction"]}, {"numeric_inputs": ["x", "x"]},
    {"numeric_inputs": [], "categorical_inputs": []}, {"targets": []}, {"typo": True},
    {"split": {"strategy": "group", "column": "a"}}, {"split": {"strategy": "time"}},
    {"split": {"strategy": "random", "column": "lot"}}, {"units": {"x": "nm"}},
    {"categorical_inputs": ["tool "]}, {"device": "gpu"},
])
def test_invalid_roles(bad):
    with pytest.raises(ValueError):
        config("train.csv", **bad)


def test_rows_and_prediction_order(tmp_path):
    path = tmp_path / "input.csv"
    raw = "tool,a,b,x,extra\n001,3,,9,C\n" + "".join(
        f"001,{i},{2*i},{i if i else ''},C\n" for i in range(100)
    )
    path.write_text(raw, encoding="utf-8-sig")
    cfg = config(path)
    frame, parts, summary = prepare(cfg)
    assert prepare(cfg)[1] == parts
    assert sorted(sum(parts.values(), [])) == list(range(3, 103))
    assert summary["split_counts"] == {"train": 64, "valid": 16, "test": 20}
    assert (summary["rows"], summary["valid_rows"], summary["excluded_rows"]) == (101, 100, 1)
    assert summary["missing"] == {"x": 1, "tool": 0, "a": 0, "b": 1}
    assert summary["ignored_columns"] == ["extra"]
    assert summary["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    json.dumps(summary)
    assert pd.isna(frame.loc[3, "x"])
    path.write_text("tool,a,x\n001,ignored,3\n1,unused,2\nNA,,4\n,,8\n")
    inputs, warnings = read_inputs(cfg, path)
    assert warnings and list(inputs) == ["x", "tool"]
    assert inputs["tool"].iloc[:3].tolist() == ["001", "1", "NA"]
    assert pd.isna(inputs.iloc[3]["tool"])
    assert inputs["x"].tolist() == [3, 2, 4, 8]


@pytest.mark.parametrize("strategy", ["group", "time"])
def test_no_overlap_across_partitions(tmp_path, strategy):
    path = tmp_path / "input.csv"
    path.write_text("x,tool,a,b,key\n" + "".join(
        f"{i},A,{i},{i},2026-01-{i % 10 + 1:02d}\n" for i in reversed(range(100))
    ))
    frame, parts, _ = prepare(config(path, split={"strategy": strategy, "column": "key"}))
    train, valid, test = [set(frame.loc[ids, "key"]) for ids in parts.values()]
    assert not (train & valid or train & test or valid & test)
    assert len(train | valid | test) == 10
    if strategy == "time":
        assert max(train) < min(valid) <= max(valid) < min(test)


@pytest.mark.parametrize("raw, reason", [
    ("x,tool,a,b,x", "중복.*x"), ("x,tool,a", "누락.*b"),
    ("x,tool,a,b", "입력 2열, 정답 2열, 데이터 0행"),
    ("x,tool,a,b\n1,A,2", "2행"), ("x,tool,a,b\ninf,A,2,3", "2행.*x"),
    ("x,tool,a,b\n4,A,3,no", "2행.*b"), ("x,tool,a,b,is_prediction", "is_prediction"),
    ("x,tool,a,b\n" + "1,,1,2\n" * 10, "tool.*결측"),
    ("x,tool,a,b\n" + "1,A,1,2\n" * 10, "a.*분산"),
])
def test_reject_bad_csv(tmp_path, raw, reason):
    path = tmp_path / "input.csv"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        prepare(config(path))
