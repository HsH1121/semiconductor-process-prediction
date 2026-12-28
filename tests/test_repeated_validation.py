"""Repeated validation must choose candidates without ever reading test rows."""
import json

import numpy as np
import pandas as pd
import pytest

from osaf.process_prediction import pipeline, tuning
from osaf.process_prediction.dataset import DatasetConfig, prepare
from osaf.process_prediction.folds import selection_splits


def make(tmp_path, strategy="predefined", **overrides):
    column = {"predefined": "part", "group": "lot", "time": "ts"}.get(strategy)
    split = {"strategy": strategy, **({"column": column} if column else {})}
    cfg = DatasetConfig(**{**dict(train_csv=str(tmp_path/"all.csv"), numeric_inputs=["x"],
                                  categorical_inputs=[], targets=["y"], split=split, device="cpu"),
                           **overrides})
    n = 60
    pd.DataFrame({"x": np.arange(n, dtype=float), "y": np.arange(n)*2.0 + 1, "lot": np.arange(n)//3,
                  "ts": pd.date_range("2026-01-01", periods=n)[::-1],
                  "part": ["train"]*36 + ["valid"]*12 + ["test"]*12}).to_csv(cfg.train_csv, index=False)
    return cfg


@pytest.mark.parametrize("strategy", ["random", "group", "time", "predefined"])
def test_selection_folds_respect_the_split_strategy(tmp_path, strategy):
    cfg = make(tmp_path, strategy)
    frame, split, summary = prepare(cfg)
    development = frame.loc[split["train"] + split["valid"]]
    folds = selection_splits(cfg, development)
    assert summary["selection_folds"] == len(folds) == 5
    held_rows = np.concatenate([held for _, held in folds])
    assert len(held_rows) == len(set(held_rows))
    for fit, held in folds:
        assert not set(fit) & set(held)
        if strategy == "group":
            assert set(development.iloc[fit].lot).isdisjoint(development.iloc[held].lot)
        if strategy == "time":
            assert development.iloc[fit].ts.max() < development.iloc[held].ts.min()
            assert len(fit) >= len(development) / 2 - 1
    if strategy != "time":
        assert sorted(held_rows) == list(range(len(development)))


def test_tuning_group_is_kept_together_and_folds_shrink(tmp_path):
    cfg = make(tmp_path, tuning={"group_column": "lot"})
    frame, split, _ = prepare(cfg)
    development = frame.loc[split["train"] + split["valid"]]
    for fit, held in selection_splits(cfg, development):
        assert set(development.iloc[fit].lot).isdisjoint(development.iloc[held].lot)
    few = development.assign(lot=np.arange(len(development)) % 3)
    assert len(selection_splits(cfg, few)) == 3
    with pytest.raises(ValueError, match="selection_folds"):
        selection_splits(cfg, development.assign(lot=1))
    with pytest.raises(ValueError, match="train, valid"):
        selection_splits(cfg, frame)


def test_test_rows_reach_only_the_final_model_and_winner_searches_again(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    cfg = make(tmp_path, tuning={"trials": 1, "folds": 2, "max_steps": 4, "patience": 2,
                                 "group_column": "lot"}, selection_folds=3)
    path = tmp_path/"c.json"
    path.write_text(cfg.model_dump_json(exclude_none=True), encoding="utf-8")
    seen, searched = [], []
    real_transform, real_search = pipeline.transform, tuning.search

    def transform(settings, encoder, rows, label, notices):
        seen.append((label, set(rows.index)))
        return real_transform(settings, encoder, rows, label, notices)

    def search(settings, name, rows):
        searched.append((name, len(rows), set(rows.part)))
        return real_search(settings, name, rows)

    monkeypatch.setattr(pipeline, "transform", transform)
    monkeypatch.setattr(tuning, "search", search)
    monkeypatch.setattr(pipeline, "_winner", lambda *args: "mlp_tuned")
    run = pipeline.train(path, runs_dir=tmp_path)
    _, split, _ = prepare(cfg)
    test = set(split["test"])
    assert all(not rows & test for label, rows in seen if label == "검증")
    assert [rows for label, rows in seen if label == "테스트"] == [test]
    assert all("test" not in parts for *_, parts in searched)
    assert [name for name, *_ in searched] == ["mlp", "xgboost"]*3 + ["mlp"]
    assert all(n < 48 for _, n, _ in searched[:-1]) and searched[-1][1] == 48
    metrics = json.loads((run/"metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((run/"manifest.json").read_text(encoding="utf-8"))
    row = metrics["validation"]["mlp_tuned"]
    assert len(row["fold_scores"]) == len(row["fold_tuning"]) == 3
    assert row["score"] == pytest.approx(np.exp(np.mean(np.log(row["fold_scores"]))))
    assert manifest["refit"]["params"] == row["tuning"]["best_params"]
    assert "3개 분할" in metrics["selection"]


def _row(score, **extra):
    stats = {"y": {"mae": score, "rmse": score, "r2": None}}
    return {"score": score, "per_target": stats, "devices": ["cpu"], "seconds": 1.0, **extra}


def test_one_extreme_fold_does_not_outvote_the_others():
    def fold(a, b):
        common = dict(filtered=False, tuned=False, train_rows=10, warnings=[])
        return {"mean": _row(1.0), "mlp": _row(a, algorithm="mlp", **common),
                "xgboost": _row(b, algorithm="xgboost", **common)}
    folds = [fold(0.10, 0.20)]*4 + [fold(2.4, 1.9)]
    scores = pipeline._combine_folds(folds)
    assert np.mean(scores["mlp"]["fold_scores"]) > np.mean(scores["xgboost"]["fold_scores"])
    assert pipeline._winner(scores) == "mlp"
    assert scores["mlp"]["per_target"]["y"]["r2"] is None


def test_restricted_candidate_falls_back_when_a_fold_has_no_extremes():
    common = dict(algorithm="mlp", tuned=False, train_rows=10, warnings=[])
    full = _row(0.4, filtered=False, **common)
    scores = pipeline._combine_folds([
        {"mean": _row(1.0), "mlp": full, "mlp_below": _row(0.1, filtered=True, **common)},
        {"mean": _row(1.0), "mlp": full},
    ])
    assert scores["mlp_below"]["fold_scores"] == [0.1, 0.4]
    assert scores["mlp_below"]["filtered"]
