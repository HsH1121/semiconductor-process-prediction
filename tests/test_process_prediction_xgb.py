"""The JSON flow must train the same XGBoost as the company YAML flow."""
import json

import numpy as np
import pandas as pd
import pytest

from osaf import experiment
from osaf.config import OperatorSpec
from osaf.process_prediction.dataset import DatasetConfig
from osaf.process_prediction.tuning import search
from osaf.process_prediction.xgb import XGBInputs, default_params, fit_tuned, fit_xgb, load_xgb


@pytest.fixture
def sample():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    x["tool"] = np.where(np.arange(80) % 3, "A", "B")
    y = pd.DataFrame({"t1": x.a * 5 + 100, "t2": x.b - x.c})
    x.loc[::7, "a"] = np.nan
    x["constant"] = 1.0
    return x, y


def test_matches_company_flow_and_roundtrips(sample, tmp_path):
    x, y = sample
    specs = [OperatorSpec(name="drop_high_missing", params={"threshold": 0.5}), OperatorSpec(name="drop_constant"),
             OperatorSpec(name="missing_indicator", params={"min_fraction": 0.05}),
             OperatorSpec(name="impute", params={"strategy": "median"}),
             OperatorSpec(name="one_hot", params={"columns": ["tool"]})]
    params = {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6}
    expected = experiment.fit_model("model", "xgboost", params, specs, x[:60], y[:60]).predict(x[60:])
    encoder = XGBInputs(["tool"]).fit(x[:60])
    fitted = fit_xgb(encoder.transform(x[:60]), y[:60].to_numpy(), "cpu")
    pred = fitted.predict(encoder.transform(x[60:]))
    np.testing.assert_allclose(pred, expected, rtol=1e-6)
    json.dumps(fitted.info, allow_nan=False)
    assert fitted.info["params"]["n_estimators"] == 400
    fitted.save(tmp_path)
    np.testing.assert_array_equal(load_xgb(tmp_path).predict(encoder.transform(x[60:])), pred)


@pytest.mark.parametrize("width", [1, 2])
def test_output_width(sample, width):
    x, y = sample
    data = XGBInputs(["tool"]).fit(x).transform(x)
    assert fit_xgb(data, y.to_numpy()[:, :width], "cpu").predict(data[:1]).shape == (1, width)


def test_inputs_handle_constant_unseen_and_empty_columns(sample):
    x, _ = sample
    encoder = XGBInputs(["tool"]).fit(x.assign(tool="A"))
    assert encoder.categories_ == {"tool": ["A"]}
    assert encoder.transform(x).shape == (80, 4)
    new = x[:2].assign(tool=["other", None])
    np.testing.assert_array_equal(XGBInputs(["tool"]).fit(x).transform(new)[:, -2:], 0)
    with pytest.raises(ValueError, match="학습할 열"):
        XGBInputs([]).fit(x[["constant"]])


def test_device_note_and_old_runs(sample, tmp_path):
    x, y = sample
    fitted = fit_xgb(x[["b", "c"]].to_numpy(), y.to_numpy(), "cuda")
    assert fitted.info["devices"] == ["cpu"] and "CPU" in fitted.info["warnings"][0]
    (tmp_path / "xgb_000.ubj").write_bytes(b"")
    with pytest.raises(ValueError, match="다시 학습"):
        load_xgb(tmp_path)


def test_tuning_starts_from_shared_settings_and_stops_early(sample):
    x, y = sample
    data, target = x[["b", "c"]].to_numpy(), y.to_numpy()
    shared = fit_xgb(data, target, "cpu")
    # The first trial with all trees must be the fixed candidate itself.
    same = fit_tuned(data, target, "cpu", default_params(), max_steps=1, patience=1, steps=[400])
    np.testing.assert_array_equal(same.predict(data), shared.predict(data))
    noise = np.random.default_rng(0).normal(size=(20, 2))
    stopped = fit_tuned(data[:60], target[:60], "cpu", default_params(), max_steps=1, patience=5,
                        validation=(data[60:], noise))
    best, trained = stopped.info["steps"][0], stopped.info["iterations"][0]
    assert best < trained < 400
    refit = fit_tuned(data[:60], target[:60], "cpu", default_params(), max_steps=1, patience=5, steps=[best])
    np.testing.assert_allclose(refit.predict(data), stopped.predict(data), rtol=1e-5)
    with pytest.raises(ValueError, match="트리 수"):
        fit_tuned(data, target, "cpu", default_params(), max_steps=1, patience=1, steps=[401])


def test_search_tries_shared_settings_first(sample):
    x, y = sample
    cfg = DatasetConfig(train_csv="x.csv", numeric_inputs=["b", "c"], categorical_inputs=[], targets=["t1", "t2"],
                        split={"strategy": "random"}, device="cpu", tuning={"trials": 2, "folds": 2})
    result = search(cfg, "xgboost", x.join(y))
    assert result["history"][0]["params"] == default_params()
    json.dumps(result, allow_nan=False)
