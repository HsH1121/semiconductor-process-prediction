"""Produce CSVs and input specifications for a downstream tabular service."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .phm import PARTS, TARGET, read_partitions
from .representatives import (
    C_SECONDS, FLOW, GAP_SECONDS, MIN_POINTS, PRESSURE, ROTATION, TOLERANCE, USAGE, read_traces,
)

CONTEXT = ["STAGE", "CHAMBER_ROUTE"]
WATER_FRACTION = "DRESSING_WATER_ON_FRACTION"
DEFAULT_INPUTS = USAGE + PRESSURE + FLOW + ROTATION + [WATER_FRACTION]


def comparison_inputs() -> dict[str, list[str]]:
    """One change per comparison against the four-usage, rotation-mode reference."""
    modes = [s + "_MODE" if s in ROTATION else s for s in DEFAULT_INPUTS]
    variants = {"rotation_mode": modes}
    for name in ("STAGE_ROTATION", "WAFER_ROTATION", "HEAD_ROTATION"):
        variants[name.lower() + "_median"] = [
            name if s == name + "_MODE" else s for s in modes
        ]
    for stat in ("MEAN", "MODE"):
        variants["c_" + stat.lower()] = [
            s + "_" + stat if s == "SLURRY_FLOW_LINE_C" else s for s in modes
        ]
    variants["c_duration"] = modes + [C_SECONDS]
    variants["pressure_main_on"] = [s + "_MAIN_ON" if s in PRESSURE else s for s in modes]
    # Also allow the two follow-up comparisons with all rotation medians enabled.
    variants["median_c_duration"] = DEFAULT_INPUTS + [C_SECONDS]
    variants["median_pressure_main_on"] = [
        s + "_MAIN_ON" if s in PRESSURE else s for s in DEFAULT_INPUTS
    ]
    return variants


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def service_config(out: Path, *, initial: bool = False, inputs: list[str] | None = None) -> dict:
    # Only plain tabular columns cross the company/service boundary.
    return {
        "train_csv": (out / "cmp.csv").as_posix(),
        "predict_csv": (out / "predict.csv").as_posix(),
        "numeric_inputs": USAGE if initial else (inputs or DEFAULT_INPUTS),
        "categorical_inputs": CONTEXT,
        "targets": [TARGET],
        "units": {TARGET: "공개 단위 미기재"},
        "split": {"strategy": "predefined", "column": "PARTITION"},
        "device": "auto",
    }


def variation(training: pd.DataFrame) -> pd.DataFrame:
    """Check between-run variation within each stage/route, using only training data."""
    records = []
    variables = list(dict.fromkeys(DEFAULT_INPUTS + [
        s for names in comparison_inputs().values() for s in names
    ]))
    for (stage, route), group in training.groupby(CONTEXT):
        for name in variables:
            values = group[name]
            freq = values.value_counts()
            records.append(dict(STAGE=stage, CHAMBER_ROUTE=route, variable=name, rows=len(group),
                                distinct=len(freq), zeros=int(values.eq(0).sum()),
                                most_common=freq.index[0], most_common_share=freq.iloc[0]/len(group),
                                positive_distinct=values[values > 0].nunique()))
    return pd.DataFrame(records)


def prepare(source: Path, out: Path) -> dict:
    data, audit = read_partitions(source, read_traces)
    audit["pressure_rule"] = dict(min_points=MIN_POINTS, max_gap_seconds=GAP_SECONDS,
                                  relative_tolerance=TOLERANCE)
    out.mkdir(parents=True, exist_ok=True)
    for name, partition in PARTS.items():
        rows = data[data.PARTITION == partition].drop(columns="PARTITION")
        rows.to_csv(out / f"{name}.csv", index=False)
        if partition == "test":
            # Replay with the target and partition stripped, keeping the same row order.
            rows.drop(columns=TARGET).to_csv(out / "predict.csv", index=False)
    data.to_csv(out / "cmp.csv", index=False)
    variation(data[data.PARTITION == "train"]).to_csv(out / "training_variation.csv", index=False)
    write_json(out / "initial_state.json", service_config(out, initial=True))
    write_json(out / "dataset.json", service_config(out))
    folder = out / "comparisons"
    folder.mkdir(exist_ok=True)
    for name, inputs in comparison_inputs().items():
        write_json(folder / f"{name}.json", service_config(out, inputs=inputs))
    audit["default_numeric_inputs"] = DEFAULT_INPUTS
    audit["comparison_configs"] = list(comparison_inputs())
    write_json(out / "audit.json", audit)
    return audit


def prepare_inputs(source: Path, out: Path) -> dict:
    x, audit = read_traces(sorted(source.glob("*.csv")))
    out.mkdir(parents=True, exist_ok=True)
    x.to_csv(out / "new_inputs.csv", index=False)
    write_json(out / "new_inputs_audit.json", audit)
    return audit
