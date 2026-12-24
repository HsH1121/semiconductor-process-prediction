"""실제 데이터 없이 돌아가는 테스트용 합성 데이터와 설정."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from osaf.config import load_config


def make_toy(n=400, n_sensors=8, n_points=5, seed=0, prefix="S", tprefix="T", leak=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_sensors))
    df = pd.DataFrame(X, columns=[f"{prefix}{i}" for i in range(n_sensors)])
    df.loc[rng.random(n) < 0.2, f"{prefix}1"] = np.nan  # 결측
    df[f"{prefix}{n_sensors - 1}"] = np.where(rng.random(n) < 0.7, np.nan, df[f"{prefix}{n_sensors - 1}"])
    df["tool"] = rng.choice(["t1", "t2", "t3"], size=n)
    tool_eff = df["tool"].map({"t1": 0.0, "t2": 1.0, "t3": -1.0}).values
    base = 100 + 2 * X[:, 0] - 1.5 * X[:, 2] + tool_eff
    for j in range(1, n_points + 1):
        df[f"{tprefix}{j}"] = base + 0.3 * j * X[:, 3] + rng.normal(scale=0.3, size=n)
    df["wid"] = [f"W{i:05d}" for i in range(n)]
    df["ts"] = pd.date_range("2024-01-01", periods=n, freq="h").astype(str)
    df["qc"] = np.where(rng.random(n) < 0.02, "bad", "good")
    if leak:
        df["METRO_AVG"] = df[[f"{tprefix}{j}" for j in range(1, n_points + 1)]].mean(axis=1)
    return df


def base_config(data_path, n_points=5, prefix="S", tprefix="T", company="toy"):
    return {
        "company": company,
        "process": "TOY",
        "data_source": "합성 데이터 기준",
        "dataset": {"path": str(data_path), "id_column": "wid", "time_column": "ts"},
        "targets": {"pattern": tprefix + "{i}", "range": [1, n_points], "unit": "a.u."},
        "inputs": {"categorical_columns": ["tool"], "exclude_columns": [], "leakage_columns": ["METRO_AVG", "qc"]},
        "row_filters": [{"column": "qc", "not_equal": "bad"}],
        "features": {"operators": [
            {"name": "drop_high_missing", "params": {"threshold": 0.5}},
            {"name": "missing_indicator", "params": {"min_fraction": 0.05}},
            {"name": "impute"},
            {"name": "one_hot", "params": {"columns": ["tool"]}},
        ]},
        "model": {"algorithm": "random_forest", "params": {"n_estimators": 50}},
        "baselines": [
            {"name": "mean", "algorithm": "mean"},
            {"name": "linear", "algorithm": "linear", "operators": [
                {"name": "impute"}, {"name": "one_hot", "params": {"columns": ["tool"]}}, {"name": "standardize"}]},
        ],
    }


def write_cfg(tmp_path, d, name="cfg.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    return load_config(p)


@pytest.fixture
def toy(tmp_path):
    df = make_toy()
    data = tmp_path / "toy.csv"
    df.to_csv(data, index=False)
    return df, data, base_config(data)
