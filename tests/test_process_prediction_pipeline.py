"""Checks for selection, refitting and inference across the JSON pipeline boundary."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from osaf.cli import main
from osaf.process_prediction import pipeline
from osaf.process_prediction.dataset import DatasetConfig
from osaf.process_prediction.preprocessing import fit_inputs, transform


def fixture_config(tmp_path):
    return DatasetConfig(
        train_csv=str(tmp_path / "train.csv"), predict_csv=str(tmp_path / "new.csv"),
        numeric_inputs=["x"], categorical_inputs=["tool"], targets=["a", "b"],
        split={"strategy": "time", "column": "ts"}, device="cpu",
    )


@pytest.mark.parametrize("kind", ["numeric", "categorical", "mixed"])
def test_preprocess_only_training(tmp_path, kind):
    cfg = fixture_config(tmp_path)
    if kind == "numeric":
        cfg.categorical_inputs = []
    if kind == "categorical":
        cfg.numeric_inputs = []
    training = pd.DataFrame({"x": [1.0, 5.0, np.nan], "tool": ["001", "001", "1"]}, dtype=object)
    new = pd.DataFrame({"x": [999., np.nan], "tool": ["other", np.nan]}, dtype=object)
    training["x"], new["x"] = training["x"].astype(float), new["x"].astype(float)
    for name in ("xgboost", "mlp"):
        enc = fit_inputs(cfg, training, name)
        notices = []
        x = transform(cfg, enc, new, "예측", notices).astype(float)
        if cfg.numeric_inputs:
            if name == "mlp":
                assert x[1, 0] == 0 and x[0, 0] > 100
            else:
                assert x[0, 0] == 999 and x[1, 0] == 3  # median of the training rows
        if cfg.categorical_inputs:
            assert len(notices) == 1 and "tool" in notices[0]
            # The MLP encoder fills a missing category with the mode. XGBoost keeps it all zero.
            np.testing.assert_array_equal(x[:, -2:], [[0, 0], [name == "mlp", 0]])


def test_standardized_score_and_undefined_r2(tmp_path):
    cfg = fixture_config(tmp_path)
    y = np.array([[1., 100.], [1., 300.]])
    scores = pipeline._validation_metrics(y, y + [1., 200.], cfg, [1., 100.])
    assert scores["score"] == pytest.approx(1.5)
    assert scores["per_target"]["a"]["r2"] is None
    assert pipeline.evaluate(y[:1], y[:1], cfg.targets)["b"]["r2"] is None


def test_inverse_scaling_preserves_small_variations():
    scale = pipeline.StandardScaler().fit([[1e9 - 1], [1e9 + 1]])
    model = type("Echo", (), {"predict": staticmethod(lambda x: x)})
    restored = pipeline._original_units(scale, model, np.array([[1.0]], dtype=np.float32))
    assert restored[0, 0] == 1e9 + 1


def test_only_the_refitted_model_sees_test_rows(tmp_path, monkeypatch):
    cfg = fixture_config(tmp_path)
    cfg_path = tmp_path / "data.json"
    cfg_path.write_text(cfg.model_dump_json(), encoding="utf-8")
    x = np.arange(100, dtype=float)
    pd.DataFrame({"x": x, "tool": ["A"]*64 + ["B"]*16 + ["C"]*20,
                  "ts": pd.date_range("2020-01-01", periods=100), "a": x, "b": 10*x}
                 ).to_csv(cfg.train_csv, index=False)
    calls = []

    class ConstantModel:
        info = {"warnings": [], "devices": ["cpu"]}

        def predict(self, X):
            calls.append(("predict", len(X)))
            return np.zeros((len(X), 2))

        def save(self, folder):
            pass

    def fit(X, y, device, holdout):
        assert set(holdout) == set(range(len(X)-len(holdout), len(X)))
        calls.append(("fit", X.shape))
        np.testing.assert_allclose(y.mean(axis=0), 0, atol=1e-10)
        return ConstantModel()

    monkeypatch.setattr(pipeline, "fit_mlp", fit)
    run = pipeline.train(cfg_path, runs_dir=tmp_path)
    assert calls == [("fit", (64, 2)), ("predict", 16), ("fit", (80, 3)), ("predict", 20)]
    _, scaler = joblib.load(run / "preprocess.joblib")
    np.testing.assert_allclose(scaler.mean_, [39.5, 395])
    assert pd.read_csv(run / "split.csv").csv_row.tolist() == list(range(2, 102))


def test_cli_and_saved_predictions_without_training_data(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path))
    cfg = fixture_config(tmp_path)
    cfg_path = tmp_path / "data.json"
    cfg_path.write_text(cfg.model_dump_json(), encoding="utf-8")
    x = np.random.default_rng(22).normal(size=60)
    pd.DataFrame({"x": x, "tool": ["A", "B"]*30,
                  "ts": pd.date_range("2020-01-01", periods=60), "a": 2*x, "b": 1-x}
                 ).to_csv(cfg.train_csv, index=False)
    assert main(["process-prediction", "validate", str(cfg_path)]) == 0
    assert main(["process-prediction", "train", str(cfg_path)]) == 0
    run, = (tmp_path / "process_prediction").iterdir()
    Path(cfg.train_csv).unlink()
    cfg_path.unlink()
    path = Path(cfg.predict_csv)
    path.write_text("tool,x\nA,0.5\nC,1\n")
    first, notices = pipeline.predict(run)
    assert list(first) == ["a", "b"] and first.shape == (2, 2)
    assert "tool" in notices[0]
    path.write_text("x,tool,b\n0.5,A,999\n1,C,999\n")
    second, _ = pipeline.predict(run, path)
    np.testing.assert_allclose(first.values, second.values, atol=1e-5)
    assert first.attrs["path"] != second.attrs["path"]
    assert pd.read_csv(first.attrs["path"]).is_prediction.all()
    path.write_text("x\n1\n")
    assert main(["process-prediction", "predict", str(run)]) == 1


@pytest.mark.parametrize("model", ["mlp", "xgboost"])
def test_each_model_can_be_tuned_and_reloaded(tmp_path, model):
    pytest.importorskip("torch")
    cfg = fixture_config(tmp_path)
    cfg_path = tmp_path / "data.json"
    cfg_path.write_text(cfg.model_dump_json(), encoding="utf-8")
    x = np.random.default_rng(22).normal(size=60)
    pd.DataFrame({"x": x, "tool": ["A", "B"]*30,
                  "ts": pd.date_range("2020-01-01", periods=60), "a": 2*x, "b": 1-x}
                 ).to_csv(cfg.train_csv, index=False)
    Path(cfg.predict_csv).write_text("tool,x\nA,0.5\n")
    tuning = {"trials": 2, "folds": 2, "max_steps": 6, "patience": 2}
    run = pipeline.train(cfg_path, model=model, runs_dir=tmp_path, tuning=tuning)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    best = metrics["validation"][model]["tuning"]
    assert manifest["tuned"] and manifest["winner"] == model
    # The refit reuses the settings found on the training rows.
    assert manifest["refit"]["params"] == best["best_params"]
    assert manifest["refit"]["steps"] == best["best_steps"]
    assert pipeline.predict(run)[0].shape == (1, 2)
