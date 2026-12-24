"""Data Profiler: 데이터 구조·품질 요약 (보고서와 LLM 제안기의 입력)."""
from __future__ import annotations

import pandas as pd

from .config import CompanyConfig


def profile(cfg: CompanyConfig, df: pd.DataFrame, input_columns: list[str]) -> dict:
    targets = cfg.targets.resolve()
    X = df[input_columns]
    miss = X.isna().mean()
    nun = X.nunique(dropna=True)
    num = X.select_dtypes("number")
    out = {
        "rows": int(len(df)),
        "columns_total": int(df.shape[1]),
        "input_columns": len(input_columns),
        "numeric_inputs": int(num.shape[1]),
        "categorical_inputs": [c for c in input_columns if c not in num.columns],
        "target_columns": len(targets),
        "target_unit": cfg.targets.unit,
        "rows_with_any_missing_input": int(X.isna().any(axis=1).sum()),
        "columns_with_missing": int((miss > 0).sum()),
        "columns_missing_ge_50pct": sorted(miss[miss >= 0.5].index),
        "constant_columns": sorted(nun[nun <= 1].index),
        "duplicate_rows": int(df.duplicated().sum()),
        "top_missing": {k: round(float(v), 3) for k, v in miss.sort_values(ascending=False).head(10).items() if v > 0},
    }
    T = df[targets]
    out["target_summary"] = {
        "mean": round(float(T.values.mean()), 4),
        "std": round(float(T.values.std()), 4),
        "min": round(float(T.values.min()), 4),
        "max": round(float(T.values.max()), 4),
    }
    tc = cfg.dataset.time_column
    if tc and tc in df:
        out["time_range"] = [str(df[tc].min()), str(df[tc].max())]
    for c in cfg.inputs.categorical_columns:
        if c in df:
            out.setdefault("categorical_levels", {})[c] = int(df[c].nunique())
    return out
