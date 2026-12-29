"""D사 PHM 2016 원본 읽기와 분할·정답 검증. 학습 서비스와 독립적이다."""
from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

KEYS = ["WAFER_ID", "STAGE"]
ROW_ID = "WAFER_STAGE"  # WAFER_ID만으로는 행이 겹친다. 설정의 id_column에 쓴다
TARGET = "AVG_REMOVAL_RATE"
SIGNALS = [
    "USAGE_OF_BACKING_FILM",
    "USAGE_OF_DRESSER",
    "USAGE_OF_POLISHING_TABLE",
    "USAGE_OF_DRESSER_TABLE",
    "PRESSURIZED_CHAMBER_PRESSURE",
    "MAIN_OUTER_AIR_BAG_PRESSURE",
    "CENTER_AIR_BAG_PRESSURE",
    "RETAINER_RING_PRESSURE",
    "RIPPLE_AIR_BAG_PRESSURE",
    "USAGE_OF_MEMBRANE",
    "USAGE_OF_PRESSURIZED_SHEET",
    "SLURRY_FLOW_LINE_A",
    "SLURRY_FLOW_LINE_B",
    "SLURRY_FLOW_LINE_C",
    "WAFER_ROTATION",
    "STAGE_ROTATION",
    "HEAD_ROTATION",
    "DRESSING_WATER_STATUS",
    "EDGE_AIR_BAG_PRESSURE",
]
# Competition "test" was for interim scoring. "validation" was the final set.
PARTS = {"training": "train", "test": "valid", "validation": "test"}


def read_raw(files: list[Path]) -> tuple[pd.DataFrame, dict]:
    frames = []
    required = set(KEYS + SIGNALS + ["TIMESTAMP", "CHAMBER", "MACHINE_ID", "MACHINE_DATA"])
    for path in files:
        df = pd.read_csv(path, dtype={"WAFER_ID": "string", "STAGE": "string"},
                         index_col=False)
        if set(df.columns) != required:
            raise ValueError(f"{path.name} 센서 헤더 불일치")
        if not df.empty:
            frames.append(df)
    if not frames:
        raise ValueError("센서 데이터가 없습니다.")
    raw = pd.concat(frames, ignore_index=True)
    if (not raw.STAGE.isin(["A", "B"]).all() or raw.WAFER_ID.isna().any()
            or raw.WAFER_ID.str.strip().eq("").any()):
        raise ValueError("잘못된 PHM 웨이퍼 또는 단계 코드입니다.")
    for name in ["MACHINE_ID", "MACHINE_DATA", "TIMESTAMP", "CHAMBER", *SIGNALS]:
        raw[name] = pd.to_numeric(raw[name], errors="raise")
        if not np.isfinite(raw[name]).all():
            raise ValueError(f"{name}에 결측 또는 무한값이 있습니다.")
    if not raw.CHAMBER.isin(range(1, 7)).all():
        raise ValueError("미등록 챔버입니다.")
    if raw.MACHINE_ID.nunique() != 1 or not (raw.MACHINE_DATA == raw.CHAMBER).all():
        raise ValueError("장비 또는 챔버 매핑이 달라졌습니다.")
    return raw, dict(files=len(files), header_only=len(files)-len(frames), wafers=raw.WAFER_ID.nunique())


def add_row_id(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(**{ROW_ID: rows.WAFER_ID + "_" + rows.STAGE})[[ROW_ID, *rows.columns]]


def reference_answer(root: Path, label: str) -> Path | BytesIO | None:
    """Read the optional reference copy without extracting or modifying the archive."""
    folder = root / "PHM16TestValidationAnswers"
    path = folder / ("orig_" + label)
    if path.is_file():
        return path
    archive = folder.with_suffix(".zip")
    if archive.is_file():
        try:
            with ZipFile(archive) as answers:
                return BytesIO(answers.read(f"{folder.name}/{path.name}"))
        except (KeyError, BadZipFile) as exc:
            raise ValueError(f"{archive.name}에서 {path.name}을 읽을 수 없습니다.") from exc
    if folder.exists():
        raise ValueError(f"{path} 정답 파일이 없습니다.")
    return None


def attach_targets(features: pd.DataFrame, path: Path, answer: Path | BytesIO | None) -> pd.DataFrame:
    def load(source):
        name = source.name if isinstance(source, Path) else "orig_" + path.name
        df = pd.read_csv(source, dtype={"WAFER_ID": "string", "STAGE": "string"})
        if set(df) != set(KEYS + [TARGET]) or df.isna().any().any() or df.duplicated(KEYS).any():
            raise ValueError(f"{name} 정답 열·결측·중복 확인 필요")
        df[TARGET] = pd.to_numeric(df[TARGET], errors="raise")
        if not np.isfinite(df[TARGET]).all():
            raise ValueError(f"{name} 유한하지 않은 정답")
        return df.set_index(KEYS)[TARGET].sort_index()

    y = load(path)
    if answer is not None and not y.equals(load(answer)):
        raise ValueError(f"{path.name}과 별도 정답 파일이 다릅니다.")
    x = features.set_index(KEYS)
    if not x.index.is_unique or not x.index.sort_values().equals(y.index):
        raise ValueError(f"{path.name}의 웨이퍼·단계가 센서 기록과 1:1로 맞지 않습니다.")
    return x.join(y, validate="one_to_one").reset_index()


def read_partitions(root: Path, read_traces: Callable) -> tuple[pd.DataFrame, dict]:
    main = root / "2016 PHM DATA CHALLENGE CMP DATA SET"
    final = root / "2016 PHM DATA CHALLENGE CMP VALIDATION DATA SET"
    frames, audit, wafers = [], {}, {}
    for name, partition in PARTS.items():
        base = final if name == "validation" else main
        folder = final / name if name == "validation" else main / "CMP-data" / name
        files = [folder / f"CMP-{name}-{i:03d}.csv" for i in range(185)]
        x, report = read_traces(files)
        label = f"CMP-{name}-removalrate.csv"
        answer = reference_answer(root, label) if name != "training" else None
        frame = attach_targets(x, base / label, answer)
        frame["PARTITION"] = partition
        frames.append(frame)
        wafers[name] = set(frame.WAFER_ID)
        audit[name] = dict(report, partition=partition, answer_verified=answer is not None)
    data = add_row_id(pd.concat(frames, ignore_index=True))
    if data.duplicated(KEYS).any():
        raise ValueError("같은 웨이퍼·단계가 서로 다른 세트에 있습니다.")
    audit["wafer_overlap"] = {f"{a}_{b}": len(wafers[a] & wafers[b])
                              for a, b in combinations(PARTS, 2)}
    return data, audit
