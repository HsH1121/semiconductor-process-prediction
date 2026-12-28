"""Fixed and tuned MLP. The selected checkpoint, not the last patience epoch, must be saved."""
import json

import numpy as np
import pytest

from osaf.process_prediction.mlp import _legacy_network, default_params, fit_mlp, fit_tuned, load_legacy, load_tuned, suggest_params, MLP

PARAMS = dict(n_layers=2, hidden_size=32, activation="tanh", dropout=0.2,
              weight_decay=0.01, learning_rate=0.01, loss="huber")


@pytest.fixture
def sample():
    x = np.random.default_rng(42).normal(size=(96, 3))
    return x, x[:, :2] * [0.5, -1.0]


@pytest.mark.parametrize("width", [1, 2])
def test_fixed_roundtrip(sample, width, tmp_path):
    torch = pytest.importorskip("torch")
    state = torch.random.get_rng_state()
    x, y = sample[0], sample[1][:, :width]
    fitted = fit_mlp(x, y, "cpu")
    json.dumps(fitted.info, allow_nan=False)
    assert fitted.info["devices"] == ["cpu"]
    assert fitted.info["early_stopping"]["holdout_rows"] == 14
    assert fitted.info["iterations"] == fitted.info["steps"]
    pred = fitted.predict(x)
    assert pred.shape == y.shape
    assert np.mean((pred - y)**2) < np.var(y, axis=0).mean()
    fitted.save(tmp_path)
    np.testing.assert_allclose(load_tuned(tmp_path, 3, width, fitted.info["params"]).predict(x), pred, atol=1e-6)
    assert state.equal(torch.random.get_rng_state())


def test_fixed_settings_stop_on_the_given_rows(sample):
    pytest.importorskip("torch")
    x, y = sample
    held = np.arange(20)
    # Contradicting holdout targets make further training harmful, so training stops at once.
    flipped = y.copy()
    flipped[held] *= -1
    early = fit_mlp(x, flipped, "cpu", held)
    assert early.info["steps"][0] < fit_mlp(x, y, "cpu", held).info["steps"][0]
    assert early.info["early_stopping"]["fit_rows"] == 76


def test_runs_saved_with_the_previous_defaults_still_load(sample, tmp_path):
    pytest.importorskip("torch")
    old = MLP(_legacy_network(3, 2).eval(), {})
    old.save(tmp_path)
    np.testing.assert_array_equal(load_legacy(tmp_path, 3, 2).predict(sample[0]), old.predict(sample[0]))


def test_early_stop_refit_and_restore(sample, tmp_path):
    torch = pytest.importorskip("torch")
    state = torch.random.get_rng_state()
    x, y = sample
    opts = dict(max_steps=20, patience=3)
    # Negated targets make further training harmful on this artificial holdout.
    selected = fit_tuned(x, y, "cpu", PARAMS, **opts, validation=(x, -y))
    json.dumps(selected.info, allow_nan=False)
    steps = selected.info["steps"]
    assert len(steps) == 1 and 1 <= steps[0] < selected.info["iterations"][0] < 20
    refitted = fit_tuned(x, y, "cpu", PARAMS, **opts, steps=steps)
    assert refitted.info["iterations"] == steps
    assert refitted.info["devices"] == ["cpu"]
    pred = selected.predict(x)
    assert pred.shape == y.shape
    np.testing.assert_allclose(refitted.predict(x), pred, atol=1e-6)
    selected.save(tmp_path)
    np.testing.assert_allclose(load_tuned(tmp_path, 3, 2, PARAMS).predict(x), pred, atol=1e-6)
    assert state.equal(torch.random.get_rng_state())


def test_suggestions_are_replayable():
    optuna = pytest.importorskip("optuna")
    for expected in (PARAMS, default_params()):
        trial = optuna.trial.FixedTrial(expected)
        params = suggest_params(trial)
        assert params == trial.params == expected
        assert json.loads(json.dumps(params)) == params


def test_no_early_stopping_during_refit(sample):
    opts = dict(max_steps=10, patience=2)
    with pytest.raises(ValueError, match="하나만"):
        fit_tuned(*sample, "cpu", PARAMS, **opts, validation=sample, steps=[5])
    with pytest.raises(ValueError, match="재학습 횟수"):
        fit_tuned(*sample, "cpu", PARAMS, **opts, steps=[5, 5])


@pytest.mark.parametrize("fit", [
    fit_mlp, lambda x, y, device: fit_tuned(x, y, device, PARAMS, max_steps=5, patience=2, steps=[1]),
])
def test_device_policy(sample, monkeypatch, fit):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        fit(*sample, "cuda")
    fitted = fit(*sample, "auto")
    assert fitted.info["devices"] == ["cpu"]
    assert any("CPU" in note for note in fitted.info["warnings"])
