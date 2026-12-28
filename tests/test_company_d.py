"""PHM adapter and comparison tests without any PHM data files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from osaf.process_prediction import pipeline
from osaf.process_prediction.dataset import DatasetConfig, load_config, prepare
from scripts.prepare_company_d import KEYS, SIGNALS, TARGET, attach_targets, read_traces


def test_multifile_ties_chambers_and_stage(tmp_path):
    rows = []
    for stage, chamber, ts, v in [
        ("A", 1, 12, 6), ("A", 1, 10, 2), ("A", 1, 10, 2),
        ("A", 1, 10, 4), ("A", 2, 10, 0), ("B", 1, 10, 9), ("B", 1, 11, 7),
    ]:
        rows.append(dict(WAFER_ID="-4224160678", STAGE=stage, CHAMBER=chamber,
                         MACHINE_ID=2, MACHINE_DATA=chamber, TIMESTAMP=ts,
                         **dict.fromkeys(SIGNALS, v)))
    df = pd.DataFrame(rows)
    files = [tmp_path / f"s{i}.csv" for i in range(3)]
    for part, path in zip([df[:2], df[2:], df[:0]], files):
        part.to_csv(path, index=False)
    x, stats = read_traces(files)
    reverse, _ = read_traces(files[::-1])
    pd.testing.assert_frame_equal(x, reverse)
    assert stats["duplicate_rows"] == stats["merged_time_ties"] == stats["header_only"] == 1
    assert stats["samples"] == 5 and stats["examples"] == 2
    assert x.WAFER_ID.tolist() == ["-4224160678"] * 2
    assert x[SIGNALS[0] + "_mean"].tolist() == [3, 8]
    assert x.loc[0, "log_elapsed"] == pytest.approx(np.log1p(2))
    assert x.loc[0, "chamber_share_1"] == pytest.approx(2/3)
    cfg = load_config(Path(__file__).parents[1] / "configs/company_d_cmp.json")
    assert set(cfg.inputs) == set(x) - {"WAFER_ID"}
    assert cfg.targets == [TARGET] and cfg.split.strategy == "predefined"
    assert not {TARGET, "WAFER_ID", "TIMESTAMP", "PARTITION"}.intersection(cfg.inputs)


def test_answers_match_by_key_not_order(tmp_path):
    features = pd.DataFrame([["w", "B"], ["w", "A"]], columns=KEYS)
    path, answer = tmp_path / "rates.csv", tmp_path / "answers.csv"
    labels = features.assign(AVG_REMOVAL_RATE=[90, 70])
    labels.to_csv(path, index=False)
    labels[::-1].to_csv(answer, index=False)
    assert attach_targets(features, path, answer)[TARGET].tolist() == [90, 70]
    with pytest.raises(ValueError, match="1:1"):
        attach_targets(features.iloc[:1], path, None)
    labels.assign(AVG_REMOVAL_RATE=9).to_csv(answer, index=False)
    with pytest.raises(ValueError, match="다릅니다"):
        attach_targets(features, path, answer)
    pd.concat([labels, labels]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="중복"):
        attach_targets(features, path, None)


def test_four_candidates_same_scale_and_single_holdout(tmp_path, monkeypatch):
    cfg = DatasetConfig(train_csv=str(tmp_path / "all.csv"), numeric_inputs=["x"],
                        categorical_inputs=[], targets=["y"], compare_train_below=1000,
                        device="cpu", selection_folds=1, split={"strategy": "predefined", "column": "set"})
    path = tmp_path / "d.json"
    path.write_text(cfg.model_dump_json(exclude_none=True))
    pd.DataFrame({"set": ["train"]*3 + ["valid"]*2 + ["test"]*3,
                  "x": range(8), "y": [9,11,4200,10,12,10,11,4300]}).to_csv(cfg.train_csv, index=False)
    calls = []

    class Fake:
        info = {"warnings": [], "devices": ["cpu"]}
        def predict(self, x):
            calls.append(("predict", len(x)))
            return np.zeros((len(x), 1))
        def save(self, folder):
            pass

    def fit(name, x, y, device, holdout):
        calls.append((name, len(x)))
        return Fake()

    monkeypatch.setattr(pipeline, "fit_model", fit)
    run = pipeline.train(path, runs_dir=tmp_path)
    m = json.loads((run / "metrics.json").read_text(encoding="utf8"))
    assert m["selected"] == "mlp_below"
    assert m["validation"]["mlp_below"]["score"] == pytest.approx(np.sqrt(2)/np.std([9,11,4200]))
    assert m["test"]["per_target"]["y"]["rmse"] > 2000
    assert calls[::2] == [("mlp",3), ("xgboost",3), ("mlp",2), ("xgboost",2), ("mlp",4)]
    assert calls[1::2] == [("predict",2)]*4 + [("predict",3)]
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf8"))
    assert manifest["refit_excluded_csv_rows"] == [4]
    assert manifest["refit_rows"] == 4
    assert prepare(cfg)[2]["trial_excluded_rows"] == 1
