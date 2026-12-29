"""대표값 CSV와, 그 CSV를 학습하는 YAML 설정을 만든다."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from .phm import add_row_id, read_partitions
from .representatives import (
    C_SECONDS, FLOW, GAP_SECONDS, MIN_POINTS, PRESSURE, ROTATION, TOLERANCE, USAGE, read_traces,
)

CONTEXT = ["STAGE", "CHAMBER_ROUTE"]
WATER_FRACTION = "DRESSING_WATER_ON_FRACTION"
DEFAULT_INPUTS = USAGE + PRESSURE + FLOW + ROTATION + [WATER_FRACTION]
DATA = "wafer_stages.csv"
BASE_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "company_d.yaml"


def input_sets() -> dict[str, list[str]]:
    """설정 이름 -> 수치 입력. 비교용 설정은 회전속도 최빈값(rotation_mode) 기준에서 한 가지씩만 바꾼다."""
    modes = [s + "_MODE" if s in ROTATION else s for s in DEFAULT_INPUTS]
    sets = {"representatives": DEFAULT_INPUTS, "initial_state": USAGE, "rotation_mode": modes}
    for name in ("STAGE_ROTATION", "WAFER_ROTATION", "HEAD_ROTATION"):
        sets[name.lower() + "_median"] = [name if s == name + "_MODE" else s for s in modes]
    for stat in ("MEAN", "MODE"):
        sets["c_" + stat.lower()] = [s + "_" + stat if s == "SLURRY_FLOW_LINE_C" else s for s in modes]
    sets["c_duration"] = modes + [C_SECONDS]
    sets["pressure_main_on"] = [s + "_MAIN_ON" if s in PRESSURE else s for s in modes]
    # 회전속도를 모두 중앙값으로 둔 기본 입력에서도 두 가지를 비교한다.
    sets["median_c_duration"] = DEFAULT_INPUTS + [C_SECONDS]
    sets["median_pressure_main_on"] = [s + "_MAIN_ON" if s in PRESSURE else s for s in DEFAULT_INPUTS]
    return sets


def make_config(name: str, inputs: list[str]) -> dict:
    """configs/company_d.yaml에서 데이터와 입력만 바꾼다. 분할·모델·기준선은 같다."""
    cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    cfg["company"] += f"_{name}"
    cfg["dataset"]["path"] = DATA  # 설정 폴더의 부모(출력 폴더) 기준
    cfg["inputs"] = {"columns": inputs + CONTEXT, "categorical_columns": list(CONTEXT)}
    for part in [cfg["features"], *cfg["baselines"]]:
        for op in part.get("operators", []):
            if op["name"] == "one_hot":
                op["params"]["columns"] = list(CONTEXT)
    return cfg


def variation(training: pd.DataFrame) -> pd.DataFrame:
    """단계·챔버 경로별로 변수가 얼마나 달라지는지 학습 데이터로만 확인한다."""
    records = []
    variables = list(dict.fromkeys(s for names in input_sets().values() for s in names))
    for (stage, route), group in training.groupby(CONTEXT):
        for name in variables:
            values = group[name]
            freq = values.value_counts()
            records.append(dict(STAGE=stage, CHAMBER_ROUTE=route, variable=name, rows=len(group),
                                distinct=len(freq), zeros=int(values.eq(0).sum()),
                                most_common=freq.index[0], most_common_share=freq.iloc[0]/len(group),
                                positive_distinct=values[values > 0].nunique()))
    return pd.DataFrame(records)


def write_audit(path: Path, audit: dict) -> None:
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(source: Path, out: Path) -> dict:
    data, audit = read_partitions(source, read_traces)
    audit["pressure_rule"] = dict(min_points=MIN_POINTS, max_gap_seconds=GAP_SECONDS,
                                  relative_tolerance=TOLERANCE)
    configs = out / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / DATA, index=False)
    variation(data[data.PARTITION == "train"]).to_csv(out / "training_variation.csv", index=False)
    for name, inputs in input_sets().items():
        text = yaml.safe_dump(make_config(name, inputs), allow_unicode=True, sort_keys=False,
                              default_flow_style=None, width=110)
        (configs / f"{name}.yaml").write_text(text, encoding="utf-8")
    write_audit(out / "audit.json", audit)
    return audit


def prepare_inputs(source: Path, out: Path) -> dict:
    x, audit = read_traces(sorted(source.glob("*.csv")))
    out.mkdir(parents=True, exist_ok=True)
    add_row_id(x).to_csv(out / "new_inputs.csv", index=False)
    write_audit(out / "new_inputs_audit.json", audit)
    return audit
