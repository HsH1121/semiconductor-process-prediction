"""Exercise selection, model persistence and training-only Optuna boundaries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from osaf.process_prediction import pipeline, tuning
from osaf.process_prediction.dataset import DatasetConfig, prepare
from osaf.process_prediction.folds import inner_splits


def fixture_cfg(tmp_path):
    return DatasetConfig(train_csv=str(tmp_path/"full.csv"),
                         numeric_inputs=["x"], categorical_inputs=["stage"], targets=["y"],
                         split={"strategy": "predefined", "column": "part"}, device="cpu",
                         selection_folds=1,
                         tuning={"trials": 2, "folds": 3, "max_steps": 6, "patience": 2,
                                 "group_column": "lot"})


def sample(cfg):
    df = pd.DataFrame({"x": np.arange(60, dtype=float), "stage": ["A", "B"] * 30,
                       "lot": np.arange(60)//2, "y": np.arange(60)*2 + 1,
                       "part": ["train"]*40 + ["valid"]*10 + ["test"]*10})
    df.to_csv(cfg.train_csv, index=False)
    return df


@pytest.mark.parametrize("settings", [
    {"trials": 0}, {"folds": 1}, {"max_steps": 5, "patience": 6},
    {"group_column": "y"}, {"group_column": "part"}, {"group_column": "x"},
    {"trials": True}, {"unknown": True},
])
def test_tuning_limits_and_column_roles(tmp_path, settings):
    cfg = fixture_cfg(tmp_path)
    with pytest.raises(ValueError):
        DatasetConfig.model_validate({**cfg.model_dump(), "tuning": settings})


def test_tuning_optional_and_validates_before_training(tmp_path):
    cfg = fixture_cfg(tmp_path)
    sample(cfg)
    p = tmp_path/"data.json"
    p.write_text(cfg.model_dump_json(exclude_none=True), encoding="utf-8")
    assert "tuning" not in pipeline.validate(p, tuning=None)
    assert pipeline.validate(p)["tuning"]["group_column"] == "lot"
    with pytest.raises(ValueError, match="missing"):
        pipeline.validate(p, tuning={"group_column":"missing"})
    with pytest.raises(ValueError, match="group_column"):
        DatasetConfig.model_validate({**cfg.model_dump(), "split":{"strategy":"time", "column":"time"}})


def test_overlapping_outer_groups_are_reported_without_changing_splits(tmp_path):
    cfg = fixture_cfg(tmp_path)
    df = sample(cfg)
    df.loc[40, "lot"] = df.loc[50, "lot"] = 0
    df.to_csv(cfg.train_csv, index=False)
    frame, sp, summary = prepare(cfg)
    assert summary["group_overlap"] == {"train_valid": 1, "train_test": 1, "valid_test": 1}
    assert [len(sp[k]) for k in ("train", "valid", "test")] == [40, 10, 10]
    assert frame.loc[sp["test"], "part"].eq("test").all()


@pytest.mark.parametrize("name", ["mlp", "xgboost"])
def test_fold_preprocessing_never_fits_other_rows(tmp_path, monkeypatch, name):
    cfg = fixture_cfg(tmp_path)
    sample(cfg)
    frame, sp, _ = prepare(cfg)
    training = frame.loc[sp["train"]]
    folds = inner_splits(cfg, training)
    calls = []
    real = tuning.fit_inputs
    def tracked(settings, fit, model):
        calls.append(list(fit.index))
        return real(settings, fit, model)
    monkeypatch.setattr(tuning, "fit_inputs", tracked)
    seen = []
    class Echo:
        info = dict(steps=[2], iterations=[4], devices=["cpu"], warnings=[])
        def predict(self, x):
            return np.zeros((len(x), 1))
    def fake(x, y, *args, validation, **kwargs):
        np.testing.assert_allclose(y.mean(), 0, atol=1e-10)
        np.testing.assert_allclose(y.std(), 1)
        seen.append(len(validation[0]))
        return Echo()
    monkeypatch.setattr(tuning.MODELS[name], "fit_tuned", fake)
    results = tuning.search(cfg, name, training)
    assert calls == [training.iloc[fit].index.tolist() for fit, _ in folds]
    assert seen == [len(stop) for _,stop in folds]*2
    assert results["best_steps"] == [2]


@pytest.mark.parametrize("preferred", ["mlp_tuned", "xgboost_tuned", "mlp", "xgboost"])
def test_tuned_pipeline_refits_once_and_loads_without_training(tmp_path, monkeypatch, preferred):
    pytest.importorskip("torch")
    cfg = fixture_cfg(tmp_path)
    df = sample(cfg)
    p = tmp_path/"tune.json"
    p.write_text(cfg.model_dump_json(exclude_none=True), encoding="utf-8")
    searches = []
    original = tuning.search
    def check_search(settings, model, training):
        assert set(training.part)=={"train"}
        assert list(training.x)==list(range(40))
        searches.append(model)
        return original(settings, model, training)
    monkeypatch.setattr(tuning, "search", check_search)
    original_compare = pipeline._compare
    def force_winner(*args):
        _, scores = original_compare(*args)
        return preferred, scores
    monkeypatch.setattr(pipeline, "_compare", force_winner)
    run = pipeline.train(p, runs_dir=tmp_path)
    assert searches == ["mlp", "xgboost"]
    manifest = json.loads((run/"manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((run/"metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["validation"]) == {"mean", "mlp", "xgboost", "mlp_tuned", "xgboost_tuned"}
    assert manifest["refit_rows"] == 50
    assert manifest["selected"] == preferred and manifest["winner"] == preferred.split("_")[0]
    assert manifest["tuned"] is preferred.endswith("_tuned")
    if manifest["tuned"]:
        best = metrics["validation"][preferred]["tuning"]
        assert manifest["refit"]["steps"] == best["best_steps"]
        assert manifest["refit"]["params"] == best["best_params"]
        assert best["completed_trials"] + best["pruned_trials"] == 2
        assert len(best["best_folds"])==3
    else:
        assert "tuning" not in metrics["validation"][preferred]
        assert ("early_stopping" in manifest["refit"]) is (preferred == "mlp")
    Path(cfg.train_csv).unlink()
    holdout = df.loc[df.part=="test"]
    holdout[cfg.inputs].to_csv(tmp_path/"predict.csv",index=False)
    result, _ = pipeline.predict(run,tmp_path/"predict.csv")
    restored = pipeline.evaluate(holdout[["y"]].values, result.values, ["y"])
    assert restored["y"] == pytest.approx(metrics["test"]["per_target"]["y"],rel=1e-5)
    if manifest["tuned"]:
        # Tuned runs saved before the flag existed must still load.
        del manifest["tuned"]
        (run/"manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        old, _ = pipeline.predict(run,tmp_path/"predict.csv")
        np.testing.assert_allclose(old.values, result.values)


@pytest.mark.parametrize("offsets, expected", [
    ({"mlp": 3, "xgboost": 1, "mlp_tuned": 2, "xgboost_tuned": 1.5}, "xgboost"),
    ({"mlp": 3, "xgboost": 2, "mlp_tuned": 1, "xgboost_tuned": 4}, "mlp_tuned"),
    ({"mlp": 3, "xgboost": 2, "mlp_tuned": 4, "xgboost_tuned": 1}, "xgboost_tuned"),
    ({"mlp": 2, "xgboost": 2, "mlp_tuned": 2, "xgboost_tuned": 2}, "mlp"),
])
def test_best_validation_candidate_wins_fixed_or_tuned(tmp_path, monkeypatch, offsets, expected):
    cfg = fixture_cfg(tmp_path)
    sample(cfg)
    frame, sp, _ = prepare(cfg)
    valid = frame.loc[sp["valid"]]

    def fit(settings, name, rows, y, *, frozen=None, tuned=True):
        key = name + ("_tuned" if tuned else "")
        info = {"warnings": [], "devices": ["cpu"]}
        return None, key, info

    monkeypatch.setattr(pipeline, "_fit", fit)
    monkeypatch.setattr(pipeline, "transform", lambda *args: None)
    monkeypatch.setattr(pipeline, "_original_units",
                        lambda scale, key, x: valid[["y"]].to_numpy(dtype=float) + offsets[key])
    winner, scores = pipeline._compare(cfg, frame.loc[sp["train"]], valid, [])
    assert winner == expected
    assert set(offsets) < set(scores)
    pairs = pipeline._setting_choices(scores)
    assert set(pairs) == {"mlp", "xgboost"}
    for name, pair in pairs.items():
        assert pair["adopted"] == (f"{name}_tuned" if offsets[f"{name}_tuned"] < offsets[name] else name)


def test_adoption_is_independent_per_subset_and_uses_unrounded_validation_scores():
    scores = {"mean": {"score": 0}}
    for key, base, trial in [("mlp", 1., 1.), ("xgboost", 1., 1.1),
                             ("mlp_below", 1., 0.99999999), ("xgboost_below", 4., 3.)]:
        model = key.split("_")[0]
        filtered = key.endswith("_below")
        tuned = model + "_tuned" + ("_below" if filtered else "")
        scores[key] = dict(score=base, algorithm=model, filtered=filtered, tuned=False)
        scores[tuned] = dict(score=trial, algorithm=model, filtered=filtered, tuned=True,
                             tuning={"best_score": 0.0})
    choices = pipeline._setting_choices(scores)
    assert {k: v["adopted"] for k,v in choices.items()} == {
        "mlp": "mlp", "xgboost": "xgboost",
        "mlp_below": "mlp_tuned_below", "xgboost_below": "xgboost_tuned_below",
    }
