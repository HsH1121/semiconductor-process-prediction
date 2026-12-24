import copy

import pytest

from osaf.loader import load_measured
from osaf.validator import ConfigValidationError, validate

from .conftest import write_cfg


def _codes(tmp_path, d, df=None):
    cfg = write_cfg(tmp_path, d)
    df = load_measured(cfg) if df is None else df
    return {i.code for i in validate(cfg, df).issues if i.level == "error"}


def test_valid_config_passes(toy, tmp_path):
    _, _, d = toy
    assert _codes(tmp_path, d) == set()


@pytest.mark.parametrize(
    "mutate, code",
    [
        (lambda d: d["dataset"].update(id_column="nope"), "missing_column"),
        (lambda d: d["targets"].update(range=[1, 9]), "missing_column"),
        (lambda d: d["inputs"].update(columns=["S0", "T1"]), "target_leakage"),
        (lambda d: d["inputs"].update(columns=["S0", "METRO_AVG"]), "target_leakage"),
        (lambda d: d["inputs"].update(columns=["S0", "ghost"]), "missing_column"),
        (lambda d: d["features"]["operators"].append({"name": "ratio", "params": {"numerator": "S0", "denominator": "T2"}}), "target_leakage"),
        (lambda d: d["features"]["operators"].append({"name": "ratio", "params": {"numerator": "S0", "denominator": "METRO_AVG"}}), "target_leakage"),
        (lambda d: d["features"]["operators"].append({"name": "ratio", "params": {"numerator": "S0", "denominator": "ghost"}}), "missing_column"),
        (lambda d: d["features"]["operators"].append({"name": "made_up_op"}), "unknown_operator"),
        (lambda d: d["features"]["operators"].append({"name": "impute", "params": {"strategy": "mode"}}), "bad_operator_params"),
        (lambda d: d["features"]["operators"].append({"name": "impute", "params": {"typo": 1}}), "bad_operator_params"),
        (lambda d: d["model"].update(algorithm="deep_magic"), "unknown_algorithm"),
        (lambda d: d["inputs"].update(categorical_columns=[]), "bad_type"),
        (lambda d: d["dataset"].update(time_column=None), "no_time_column"),
    ],
)
def test_bad_configs_blocked(toy, tmp_path, mutate, code):
    _, _, d = toy
    d = copy.deepcopy(d)
    mutate(d)
    assert code in _codes(tmp_path, d)


def test_unlisted_leak_detected_by_correlation(toy, tmp_path):
    _, _, d = toy
    d["inputs"]["leakage_columns"] = ["qc"]  # METRO_AVG 를 누수로 등록하지 않음
    assert "suspected_leakage" in _codes(tmp_path, d)


def test_duplicate_ids(toy, tmp_path):
    df, _, d = toy
    cfg = write_cfg(tmp_path, d)
    bad = load_measured(cfg)
    bad.loc[1, "wid"] = bad.loc[0, "wid"]
    assert "duplicate_id" in _codes(tmp_path, d, bad)


def test_raise_if_failed(toy, tmp_path):
    _, _, d = toy
    d["model"]["algorithm"] = "nope"
    cfg = write_cfg(tmp_path, d)
    with pytest.raises(ConfigValidationError):
        validate(cfg, load_measured(cfg)).raise_if_failed()
