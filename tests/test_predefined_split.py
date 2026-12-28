import pytest

from osaf.process_prediction.dataset import DatasetConfig, prepare, read_inputs


@pytest.fixture
def config(tmp_path):
    return DatasetConfig(
        train_csv=str(tmp_path / "train.csv"), numeric_inputs=["x"], categorical_inputs=[],
        targets=["y"], split={"strategy": "predefined", "column": "PARTITION"}, device="cpu",
    )


def test_preserve_predefined_rows(config, tmp_path):
    path = tmp_path / "train.csv"
    path.write_text("x,y,PARTITION\n1,2,test\n2,4,train\n3,6,valid\n4,8,train\n")
    _, parts, summary = prepare(config)
    assert parts == {"train": [3, 5], "valid": [4], "test": [2]}
    assert summary["split_fractions"] == {"train": 0.5, "valid": 0.25, "test": 0.25}
    assert "target_fractions" not in summary
    path.write_text("x\n2\n")
    assert list(read_inputs(config, path)[0].columns) == ["x"]


@pytest.mark.parametrize("row,reason", [
    ("2,4,", "3행.*PARTITION"),
    ("2,4,VALID", "3행.*PARTITION"),
    ("2,4,valid ", "3행.*PARTITION"),
    ("2,4,train", "valid"),
    ("2,,valid", "3행.*정답.*y"),
])
def test_predefined_rejects_incomplete_split(config, tmp_path, row, reason):
    (tmp_path / "train.csv").write_text(f"x,y,PARTITION\n1,2,train\n{row}\n3,6,train\n4,8,test\n")
    with pytest.raises(ValueError, match=reason):
        prepare(config)
