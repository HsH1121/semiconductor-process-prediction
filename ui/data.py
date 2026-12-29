"""UI가 쓰는 run 결과 읽기 함수.

화면의 수치는 run 폴더의 파일과 실측 데이터(읽기 전용)에서만 가져온다.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from osaf.config import CompanyConfig
from osaf.experiment import PRED_PREFIX
from osaf.loader import apply_row_filters, load_measured

ROOT = Path(__file__).resolve().parent.parent


def runs_dir() -> Path:
    return Path(os.environ.get("OSAF_RUNS_DIR") or ROOT / "runs")


def list_runs() -> list[Path]:
    """최신 실행이 앞에 온다. 저장소의 example_run은 맨 뒤 (예측 파일 없음)."""
    found = [p.parent for p in runs_dir().glob("*/metadata.json")]
    found.sort(key=lambda p: read_json(p / "metadata.json")["created_at"], reverse=True)
    example = ROOT / "example_run"
    if (example / "metadata.json").exists():
        found.append(example)
    return found


def list_configs() -> list[Path]:
    return sorted((ROOT / "configs").glob("*.yaml"))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_text(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.exists() else None


def data_path(meta: dict) -> Path:
    p = Path(meta["data_file"])
    return p if p.is_absolute() else ROOT / p


def load_predictions(run_dir: Path) -> pd.DataFrame | None:
    p = run_dir / "predictions.csv"
    return pd.read_csv(p) if p.exists() else None


def load_run_measured(meta: dict) -> pd.DataFrame | None:
    """run에 쓴 실측 데이터. 파일이 없으면 None."""
    p = data_path(meta)
    if not p.exists():
        return None
    return load_measured(CompanyConfig.model_validate(meta["config"]), p)


def metrics_frame(metrics: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"모델": n, "MAE": m["overall"]["mae"], "RMSE": m["overall"]["rmse"], "R²": m["overall"]["r2"]}
         for n, m in metrics.items()]
    )


def selection_frame(sel: dict) -> pd.DataFrame:
    """모델 후보 비교 표. 점수가 좋은 순서다."""
    rows = [{"후보": name, "선택": "✅" if name == sel["selected"] else "", "점수": r["score"],
             "RMSE 평균": sum(r["fold_rmse"]) / len(r["fold_rmse"]),
             **{f"분할 {i}": v for i, v in enumerate(r["fold_scores"], 1)}, "시간(초)": r["seconds"]}
            for name, r in sel["candidates"].items()]
    return pd.DataFrame(rows).sort_values("점수", ignore_index=True)


def per_target_frame(metrics: dict[str, dict], targets: list[str], key: str) -> pd.DataFrame:
    """긴 형식: 모델 × 지점."""
    return pd.DataFrame(
        [{"모델": n, "지점": i, "타깃": t, "값": m["per_target"][t][key]}
         for n, m in metrics.items() for i, t in enumerate(targets, 1)]
    )


def wafer_profile(preds: pd.DataFrame, measured: pd.DataFrame | None, meta: dict, wafer_id) -> pd.DataFrame:
    """웨이퍼 한 장의 지점별 예측(본 모델)과 실측(있으면)."""
    idc = meta["config"]["dataset"]["id_column"]
    targets = meta["targets"]
    row = preds[(preds["predictor"] == "model") & (preds[idc] == wafer_id)].iloc[0]
    out = pd.DataFrame({
        "지점": range(1, len(targets) + 1),
        "타깃": targets,
        "예측": [float(row[PRED_PREFIX + t]) for t in targets],
    })
    if measured is not None:
        m = measured[measured[idc] == wafer_id]
        if len(m):
            out["실측"] = m.iloc[0][targets].astype(float).values
    return out


def wafer_profile_from(pred: pd.Series, actual: pd.Series | None, targets: list[str]) -> pd.DataFrame:
    out = pd.DataFrame({"예측": pred[targets].astype(float).values})
    if actual is not None:
        out["실측"] = actual[targets].astype(float).values
    return out


# 판정 가능 기준 (모든 회사·항목 공통, 검증 구간에서 평가)
MIN_PRECISION = 0.5  # "주의" 중 실제 이상인 비율이 이 이상이면 "주의"를 신뢰한다
MIN_RECALL = 0.5     # 여기에 더해 실제 이상 중 잡은 비율이 이 이상이면 "정상"이라고 말한다


def companies() -> dict[str, dict[str, str]]:
    """기업 이름 -> {설정의 company 값: 요소 이름}."""
    return yaml.safe_load((ROOT / "ui" / "labels.yaml").read_text(encoding="utf-8"))


def labels() -> dict[str, str]:
    return {c: item for items in companies().values() for c, item in items.items()}


def related_runs(selected: Path, runs: list[Path]) -> list[tuple[str, Path, dict]]:
    """선택한 run과 같은 데이터·같은 신규 웨이퍼를 예측한 항목별 최신 run. (이름, 폴더, metadata)"""
    base = read_json(selected / "metadata.json")
    company = base["config"]["company"]
    # 같은 기업의 요소만 묶는다.
    names = next((items for items in companies().values() if company in items), None)
    if names is None:
        return [(company, selected, base)]
    found = {company: (selected, base)}
    for p in runs:  # 최신 순
        if not (p / "predictions.csv").exists():
            continue
        m = read_json(p / "metadata.json")
        c = m["config"]["company"]
        if (c in names and c not in found and m["data_md5"] == base["data_md5"]
                and m["split"]["new_ids"] == base["split"]["new_ids"]):
            found[c] = (p, m)
    return [(label, *found[c]) for c, label in names.items() if c in found]


def pred_matrix(preds: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """본 모델 예측: 웨이퍼 × 지점."""
    mp = preds[preds["predictor"] == "model"].set_index(meta["config"]["dataset"]["id_column"])
    out = mp[[PRED_PREFIX + t for t in meta["targets"]]]
    out.columns = meta["targets"]
    return out


def load_valid_predictions(run_dir: Path) -> pd.DataFrame | None:
    p = run_dir / "valid_predictions.csv"
    return pd.read_csv(p) if p.exists() else None


def train_range(measured: pd.DataFrame, meta: dict) -> tuple[pd.Series, pd.Series]:
    """기본 정상 범위: 지점별 학습 구간 실측의 5~95%. 공정 규격이 아니다."""
    idc = meta["config"]["dataset"]["id_column"]
    tr = measured[measured[idc].isin(meta["split"]["train_ids"])][meta["targets"]]
    return tr.quantile(0.05), tr.quantile(0.95)


def measured_matrix(measured: pd.DataFrame, meta: dict, ids) -> pd.DataFrame:
    """실측: 웨이퍼 × 지점. 계측 품질 필터를 통과한 것만."""
    cfg = CompanyConfig.model_validate(meta["config"])
    idc = cfg.dataset.id_column
    good, _ = apply_row_filters(cfg, measured[measured[idc].isin(set(ids))])
    return good.dropna(subset=meta["targets"]).set_index(idc)[meta["targets"]]


def out_of_range(values: pd.DataFrame, lo: pd.Series, hi: pd.Series) -> pd.DataFrame:
    return values.lt(lo, axis=1) | values.gt(hi, axis=1)


def detection(pred: pd.DataFrame, actual: pd.DataFrame, lo: pd.Series, hi: pd.Series) -> dict:
    """웨이퍼×지점 단위로 범위 밖을 얼마나 맞혔는지. 분모가 0이면 비율은 None."""
    ids = actual.index.intersection(pred.index)
    a, p = out_of_range(actual.loc[ids], lo, hi), out_of_range(pred.loc[ids], lo, hi)
    out, flagged, hit = int(a.values.sum()), int(p.values.sum()), int((a & p).values.sum())
    return {"out": out, "flagged": flagged, "hit": hit,
            "recall": hit / out if out else None, "precision": hit / flagged if flagged else None}


def trust(d: dict | None) -> tuple[bool, bool]:
    """(주의를 신뢰할 수 있는가, 정상이라고 말할 수 있는가)."""
    if not d or d["precision"] is None or d["recall"] is None:
        return False, False
    caution = d["precision"] >= MIN_PRECISION
    return caution, caution and d["recall"] >= MIN_RECALL


def run_cli(*args: str) -> tuple[int, str]:
    """`python -m osaf ...` 를 저장소 루트에서 실행한다."""
    env = {**os.environ, "PYTHONUTF8": "1"}
    r = subprocess.run(
        [sys.executable, "-m", "osaf", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return r.returncode, (r.stdout + r.stderr).strip()
