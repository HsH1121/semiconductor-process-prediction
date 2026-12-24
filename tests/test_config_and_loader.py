import pandas as pd
import pytest
from pydantic import ValidationError

from osaf.config import CompanyConfig
from osaf.loader import PredictionAsTrainingDataError, load_measured, resolve_inputs

from .conftest import write_cfg


def test_pattern_targets(toy, tmp_path):
    _, _, d = toy
    cfg = write_cfg(tmp_path, d)
    assert cfg.targets.resolve() == ["T1", "T2", "T3", "T4", "T5"]


def test_unknown_key_rejected(toy):
    _, _, d = toy
    d["modle"] = {"algorithm": "xgboost"}  # 오타
    with pytest.raises(ValidationError):
        CompanyConfig.model_validate(d)


def test_split_fractions_checked(toy):
    _, _, d = toy
    d["split"] = {"train_fraction": 0.8, "valid_fraction": 0.3}
    with pytest.raises(ValidationError):
        CompanyConfig.model_validate(d)


def test_resolve_inputs_excludes_targets_and_leakage(toy, tmp_path):
    df, _, d = toy
    cfg = write_cfg(tmp_path, d)
    cols = resolve_inputs(cfg, list(df.columns))
    assert "METRO_AVG" not in cols and "qc" not in cols
    assert not any(c.startswith("T") and c[1:].isdigit() for c in cols)
    assert "wid" not in cols and "ts" not in cols


def test_loader_refuses_prediction_file(toy, tmp_path):
    df, _, d = toy
    p = tmp_path / "preds.csv"
    df.assign(is_prediction=True).to_csv(p, index=False)
    cfg = write_cfg(tmp_path, d)
    with pytest.raises(PredictionAsTrainingDataError):
        load_measured(cfg, p)


def test_loader_read_options(tmp_path, toy):
    df, _, d = toy
    p = tmp_path / "semi.csv"
    with open(p, "w") as f:
        f.write("title line\n")
        df.to_csv(f, sep=";", index=False)
    d["dataset"]["path"] = str(p)
    d["dataset"]["read"] = {"sep": ";", "skiprows": 1}
    out = load_measured(write_cfg(tmp_path, d))
    assert out.shape == df.shape
    assert pd.api.types.is_datetime64_any_dtype(out["ts"])
