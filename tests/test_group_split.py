"""group(lot) 분할 + 교차검증."""
import pytest

from osaf import experiment
from osaf.loader import load_measured
from osaf.validator import validate
from ui import data

from .conftest import base_config, make_toy, write_cfg


def _setup(tmp_path, n_lots=6):
    df = make_toy(n=240)
    df["lot"] = [f"L{i * n_lots // len(df)}" for i in range(len(df))]
    path = tmp_path / "g.csv"
    df.to_csv(path, index=False)
    d = base_config(path, company="toy_g")
    d["split"] = {"method": "group", "group_column": "lot"}
    return df, d


def test_group_split_keeps_lots_apart(tmp_path, monkeypatch):
    df, d = _setup(tmp_path)
    lot_of = dict(zip(df["wid"], df["lot"]))
    calls = []
    real = experiment.fit_model

    def spy(name, algorithm, params, specs, X, Y):
        calls.append(set(df.loc[X.index, "lot"]))
        return real(name, algorithm, params, specs, X, Y)

    monkeypatch.setattr(experiment, "fit_model", spy)
    rd = experiment.run(write_cfg(tmp_path, d), tmp_path / "runs")
    meta = data.read_json(rd / "metadata.json")

    new_lots = {lot_of[w] for w in meta["split"]["new_ids"]}
    dev_lots = {lot_of[w] for w in meta["split"]["train_ids"]}
    assert new_lots == {"L5"} and not new_lots & dev_lots  # 시간상 마지막 lot
    assert "lot" not in meta["input_columns"]
    assert meta["split"]["cv"]["folds"] == 5
    assert all(not lots & new_lots for lots in calls)
    assert sum(len(lots) == 4 for lots in calls) == 5 * 3  # fold 마다 lot 하나를 빼고 모델 3개
    valid = data.load_valid_predictions(rd)
    assert set(valid["wid"]) == set(meta["split"]["train_ids"])
    assert "하나씩 빼고" in (rd / "pre_report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("change, code", [
    (lambda d: d["split"].update(group_column="nope"), "missing_column"),
    (lambda d: d["inputs"].update(columns=["S0", "lot"]), "group_as_input"),
])
def test_validator_rejects_bad_group(tmp_path, change, code):
    _, d = _setup(tmp_path)
    change(d)
    cfg = write_cfg(tmp_path, d)
    assert code in {i.code for i in validate(cfg, load_measured(cfg)).issues}


def test_group_needs_column_and_enough_groups(tmp_path):
    _, d = _setup(tmp_path, n_lots=2)
    cfg = write_cfg(tmp_path, d)
    assert "too_few_groups" in {i.code for i in validate(cfg, load_measured(cfg)).issues}
    d["split"] = {"method": "group"}
    with pytest.raises(ValueError):
        write_cfg(tmp_path, d)
