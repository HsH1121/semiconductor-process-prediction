"""YAML에서 algorithm: mlp 를 쓰는 학습."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from osaf.experiment import run
from osaf.loader import load_measured
from osaf.models.mlp import CLIP, MLPRegressor
from osaf.validator import validate

from .conftest import write_cfg

torch = pytest.importorskip("torch")


@pytest.fixture
def sample():
    X = np.random.default_rng(42).normal(size=(100, 3))
    return X, X[:, :2] * [0.5, -1.0] + 100


def test_yaml_mlp_end_to_end(toy, tmp_path):
    _, data, d = toy
    d["model"] = {"algorithm": "mlp", "params": {"device": "cpu", "max_epochs": 300}}
    rd = run(write_cfg(tmp_path, d), tmp_path / "runs")
    meta = json.loads((rd / "metadata.json").read_text(encoding="utf-8"))
    vm = meta["valid_metrics"]
    assert vm["model"]["overall"]["rmse"] < 0.5 * vm["mean"]["overall"]["rmse"]
    assert meta["model"]["training"]["device"] == "cpu" and "/mlp/" in meta["model_version"]
    assert "epoch" in (rd / "pre_report.md").read_text(encoding="utf-8")

    preds = pd.read_csv(rd / "predictions.csv").query("predictor == 'model'")
    new = pd.read_csv(data).set_index("wid").loc[preds["wid"], meta["input_columns"]]
    again = joblib.load(rd / "models.joblib")["model"].predict(new)
    np.testing.assert_allclose(again, preds.filter(like="pred__").to_numpy(), rtol=1e-6)


def test_last_rows_decide_epochs_then_all_rows_are_used(sample):
    X, Y = sample
    fitted = MLPRegressor(device="cpu").fit(X, Y)
    same = MLPRegressor(device="cpu", epochs=fitted.info_["epochs"]).fit(X, Y)
    np.testing.assert_array_equal(fitted.predict(X), same.predict(X))

    shuffled_end = Y.copy()
    shuffled_end[-15:] = 200 - shuffled_end[-15:]  # 뒤쪽 15행이 앞과 반대면 더 배울수록 나빠진다
    assert MLPRegressor(device="cpu").fit(X, shuffled_end).info_["epochs"] < fitted.info_["epochs"]


def test_best_epoch_is_kept_and_global_random_state_is_untouched(sample):
    X, Y = sample
    before = torch.random.get_rng_state()
    params = dict(device="cpu", learning_rate=0.01, dropout=0.2)
    stopped = MLPRegressor(**params, max_epochs=40, patience=3).fit(X, Y, (X, 200 - Y))
    assert stopped.info_["epochs"] < 40 and stopped.info_["stopped_early"]
    again = MLPRegressor(**params, epochs=stopped.info_["epochs"]).fit(X, Y)
    np.testing.assert_allclose(stopped.predict(X), again.predict(X), atol=1e-6)
    assert before.equal(torch.random.get_rng_state())


def test_far_out_of_range_input_is_clipped(sample):
    X, Y = sample
    m = MLPRegressor(device="cpu", activation="relu", epochs=100).fit(X, Y)
    edge = m.x_scale_.mean_ + CLIP * m.x_scale_.scale_
    np.testing.assert_allclose(m.predict([edge * 1e6]), m.predict([edge]))


def test_device_choice(sample, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert MLPRegressor(epochs=1).fit(*sample).info_["device"] == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        MLPRegressor(epochs=1, device="cuda").fit(*sample)


@pytest.mark.parametrize("model", [
    {"algorithm": "mlp", "params": {"hidden": 64}},
    {"algorithm": "mlp", "params": {"dropout": 1.5}},
    {"algorithm": "random_forest", "params": {"trees": 10}},
])
def test_bad_model_params_stop_before_training(toy, tmp_path, model):
    _, _, d = toy
    d["model"] = model
    cfg = write_cfg(tmp_path, d)
    assert "bad_model_params" in {i.code for i in validate(cfg, load_measured(cfg)).issues}


def test_mlp_needs_imputed_inputs(toy, tmp_path):
    _, _, d = toy
    d["model"] = {"algorithm": "mlp"}
    d["features"]["operators"] = [{"name": "one_hot", "params": {"columns": ["tool"]}}]
    with pytest.raises(ValueError, match="impute"):
        run(write_cfg(tmp_path, d), tmp_path / "runs")
