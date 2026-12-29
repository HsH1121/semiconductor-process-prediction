"""사용자가 입력한 웨이퍼를 저장된 모델로 예측해 새 사전 보고서를 만든다.

학습은 하지 않는다. 예측은 새 run 폴더의 predictions.csv(is_prediction=True)에만 저장하고
실측 데이터 파일에는 쓰지 않는다. 보고서는 osaf.reports 로 만든다 (수치는 run 파일에서만).
모델 파일(models.joblib)은 이 PC에서 osaf run 이 만든 것만 읽는다. 업로드 파일은 CSV 글자로만 다룬다.
"""
from __future__ import annotations

import io
import json
import re
import secrets
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from osaf.config import CompanyConfig
from osaf.experiment import PRED_PREFIX, load_plugins, out_of_range_counts
from osaf.loader import PREDICTION_FLAG, load_measured
from osaf.reports import write_pre_report

from .db import ROOT

MAX_ROWS = 2000
BAD_ID = re.compile(r"[|`\r\n]")  # 보고서 표를 깨뜨리는 글자


def can_predict(path: Path, meta: dict) -> bool:
    """학습 결과 폴더만 모델로 쓸 수 있다 (입력으로 만든 보고서는 제외)."""
    return "parent_run_id" not in meta and (path / "models.joblib").exists()


def input_spec(meta: dict) -> dict:
    d = meta["config"]["dataset"]
    return {
        "id_column": d["id_column"],
        "time_column": d.get("time_column"),
        "inputs": meta["input_columns"],
        "categorical": (meta.get("profile") or {}).get("categorical_inputs") or [],
    }


def _parse(text: str, spec: dict) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.StringIO(text.lstrip("\ufeff")), dtype=str, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        raise ValueError("CSV를 읽을 수 없습니다. 첫 줄은 컬럼 이름, 구분자는 쉼표여야 합니다.")
    if PREDICTION_FLAG in df.columns:
        raise ValueError("예측 결과 파일은 입력으로 쓸 수 없습니다.")
    idc = spec["id_column"]
    missing = [c for c in [idc, *spec["inputs"]] if c not in df.columns]
    if missing:
        more = f" 외 {len(missing) - 10}개" if len(missing) > 10 else ""
        raise ValueError(f"없는 컬럼: {', '.join(missing[:10])}{more}")
    if not 0 < len(df) <= MAX_ROWS:
        raise ValueError(f"웨이퍼는 1~{MAX_ROWS}장까지 입력할 수 있습니다.")
    ids = df[idc]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{idc} 값은 비어 있거나 겹치면 안 됩니다.")
    if any(len(i) > 64 or BAD_ID.search(i) for i in ids):
        raise ValueError(f"{idc} 값은 64자 이내이고 | ` 문자를 쓸 수 없습니다.")
    return df


def create_pre_report(base: Path, meta: dict, csv_text: str, runs_root: Path) -> str:
    """새 run 폴더를 만들고 run_id를 돌려준다. 입력 오류는 ValueError, 학습 데이터가 없으면 FileNotFoundError."""
    spec = input_spec(meta)
    idc, tc, inputs = spec["id_column"], spec["time_column"], spec["inputs"]
    raw = _parse(csv_text, spec)

    cfg = CompanyConfig.model_validate(meta["config"])
    load_plugins(cfg)
    data = Path(meta["data_file"])
    train = load_measured(cfg, data if data.is_absolute() else ROOT / data)  # 범위 밖 입력 경고의 기준
    learned = meta["split"].get("refit_ids") or meta["split"]["train_ids"]
    X_tr = train.loc[train[idc].isin(learned), inputs]
    if X_tr.empty:
        raise FileNotFoundError("학습 데이터에서 학습 구간 행을 찾을 수 없습니다.")

    values: dict[str, pd.Series] = {}
    for c in inputs:
        if pd.api.types.is_numeric_dtype(X_tr[c]):
            values[c] = pd.to_numeric(raw[c], errors="coerce")
            bad = raw[c].notna() & values[c].isna()
            if bad.any():
                raise ValueError(f"{c}: 숫자가 아닌 값이 있습니다 ({raw.loc[bad, c].iloc[0][:20]})")
        else:
            values[c] = raw[c]
    X = pd.DataFrame(values, index=raw.index)

    # 이전에 학습한 파일에는 기준선도 들어 있으므로 본 모델만 꺼낸다.
    m = joblib.load(base / "models.joblib")["model"]
    now = datetime.now(timezone.utc)
    run_id = f"{cfg.company}-{now:%Y%m%dT%H%M%SZ}-input{secrets.token_hex(3)}"
    targets = meta["targets"]
    ood = out_of_range_counts(X_tr, X)
    P = pd.DataFrame(m.predict(X), columns=[PRED_PREFIX + t for t in targets], index=X.index)
    P.insert(0, idc, raw[idc])
    if tc:
        P.insert(1, tc, raw[tc].fillna("") if tc in raw.columns else "")
    P["predictor"] = "model"
    P["model_version"] = meta["model_version"]
    P["ood_input_count"] = ood.values
    P[PREDICTION_FLAG] = True
    P["run_id"] = run_id

    new_meta = {
        **meta,
        "run_id": run_id,
        "created_at": now.isoformat(),
        "parent_run_id": meta["run_id"],
        # 예측한 값은 사용자가 넣은 것이다. 학습 데이터의 출처(저작자·라이선스 표기)는 뒤에 남긴다.
        "config": {**meta["config"], "data_source": f"웹에서 사용자가 입력한 값 (모델 학습 데이터: {meta['config']['data_source']})"},
        "split": {**meta["split"], "new_rows": len(raw), "new_ids": raw[idc].tolist(), "new_time": None,
                  **({"new_groups": 0} if "new_groups" in meta["split"] else {})},
    }
    # 다 만든 뒤에 runs/로 옮긴다. 중간에 실패해도 반쯤 만든 폴더가 목록에 보이지 않는다.
    tmp = Path(tempfile.mkdtemp(dir=runs_root.parent, prefix=".predict-"))
    try:
        P.to_csv(tmp / "predictions.csv", index=False)
        (tmp / "metadata.json").write_text(json.dumps(new_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        report = write_pre_report(tmp)
        report.write_text(
            report.read_text(encoding="utf-8").replace("- 데이터 파일 MD5:", "- 학습 데이터 파일 MD5:")
            + f"\n## 입력 정보\n\n- 웹에서 입력한 웨이퍼 {len(raw)}장을 `{meta['run_id']}`의 모델로 예측했다. 다시 학습하지 않았다."
            + "\n- 성능 수치와 데이터 요약은 그 모델을 학습·검증할 때의 값이다.\n",
            encoding="utf-8")
        tmp.rename(runs_root / run_id)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return run_id
