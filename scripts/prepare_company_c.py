"""C사 데이터(BOSCH 플라즈마 식각, Zenodo 17122442, CC BY 4.0) 전처리.

5 Hz 센서 시계열을 웨이퍼(experiment_key)당 한 행으로 요약하고 89지점 si_etch 를 붙인다.

  python scripts/prepare_company_c.py [데이터폴더]   (기본: data/company_c)

원본은 https://zenodo.org/records/17122442 에서 직접 받아 데이터 폴더에 둔다:
Process_data.nc, Dictionary_process.nc, Si_Oxide_etch_89_points.csv, Lot_status.xlsx
출력: wafers.csv (학습용), points.csv (지점 번호 -> 좌표 um). 원본 파일은 읽기만 한다.

식각 후에만 알 수 있는 값(stepheight, oxide_etch, postox_thickness)은 출력에 넣지 않는다.
"""
from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# 2026-12-18 에 브라우저로 받은 파일의 MD5. 다르면 다른 판본이므로 멈춘다.
MD5 = {
    "Process_data.nc": "4567d24ec2125102a2e5129203ba31fa",
    "Dictionary_process.nc": "0dde5a3a913eb1fa8512ef2f8748fb34",
    "Si_Oxide_etch_89_points.csv": "446e75b040eea37b634eeb8f763a62fc",
    "Lot_status.xlsx": "339beca13f321dc3af244bf2d2ce284c",
}
PREFIX = "Stat3_Etch_MV_"
STATS = ("mean", "std", "min", "max")


def check_files(folder: Path) -> None:
    for name, want in MD5.items():
        got = hashlib.md5((folder / name).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"MD5 불일치: {name} {got} != {want}")


def trace_features(folder: Path) -> pd.DataFrame:
    """웨이퍼별 시계열 요약. 센서 순서가 웨이퍼마다 달라 이름으로 정렬해 쓴다."""
    with h5py.File(folder / "Dictionary_process.nc", "r") as f:
        decode = f["data"][:]
    rows = {}
    with h5py.File(folder / "Process_data.nc", "r") as f:
        for group in f:
            m = re.fullmatch(r"Day_(\d{4})_(\d{2})_(\d{2})_Wafer_(\d{2})", group)
            if not m:
                continue
            g = f[group]
            names = [n.decode() if isinstance(n, bytes) else str(n) for n in g["feature"][:]]
            values = decode[g["data"][:]].astype(float)
            row = {"run_start": pd.to_datetime(float(g["times"][0]), unit="s"), "n_samples": len(values)}
            for i in np.argsort(names):
                col, v = names[i].removeprefix(PREFIX), values[:, i]
                row.update({f"{col}_{s}": float(getattr(v, s)()) for s in STATS})
            rows["{}-{}-{}_{}".format(*m.groups())] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "experiment_key"
    return out


def lot_conditioning(path: Path) -> pd.DataFrame:
    """Lot_status.xlsx 의 Type(예: '3C - SiO2') -> 컨디셔닝 횟수와 대상. 식각 전에 정해지는 값."""
    with zipfile.ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            xml = z.read("xl/sharedStrings.xml").decode("utf-8")
            strings = ["".join(re.findall(r"<t[^>]*>([^<]*)</t>", s)) for s in re.findall(r"<si>(.*?)</si>", xml, re.S)]
        sheet = z.read("xl/worksheets/sheet1.xml").decode("utf-8")
    found = {}
    for row in re.findall(r"<row[^>]*>(.*?)</row>", sheet, re.S):
        cells = []
        for attrs, body in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
            v = re.search(r"<v>(.*?)</v>", body or "")
            if v:
                cells.append(strings[int(v.group(1))] if 't="s"' in attrs else v.group(1))
        lot = re.fullmatch(r"Lot (\d+)", cells[0].strip()) if cells else None
        kind = re.fullmatch(r"(\d+)C(?:\s*-\s*(Si|SiO2))?", cells[-1].strip()) if cells else None
        if lot and kind:
            found[int(lot.group(1))] = {"cond_count": int(kind.group(1)), "cond_target": kind.group(2) or "chuck"}
    return pd.DataFrame.from_dict(found, orient="index")


def build(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    etch = pd.read_csv(folder / "Si_Oxide_etch_89_points.csv")
    points = etch[["Y", "X"]].drop_duplicates().sort_values(["Y", "X"]).reset_index(drop=True)
    points.insert(0, "point", range(1, len(points) + 1))
    etch = etch.merge(points, on=["Y", "X"], how="left")
    depth = etch.pivot(index="experiment_key", columns="point", values="si_etch")
    depth.columns = [f"si_etch_{i}" for i in depth.columns]

    meta = etch.groupby("experiment_key")[["lot_number", "wafer_number"]].first()
    meta.columns = ["lot", "wafer_order"]
    cond = lot_conditioning(folder / "Lot_status.xlsx")
    missing = sorted(set(meta["lot"]) - set(cond.index))
    if missing:
        raise SystemExit(f"Lot_status.xlsx 에 없는 lot: {missing}")
    meta = meta.join(cond, on="lot")

    feats = trace_features(folder)
    lost = sorted(set(meta.index) - set(feats.index))
    if lost:
        raise SystemExit(f"센서 시계열이 없는 웨이퍼: {lost}")
    wafers = meta.join(feats).join(depth).sort_values("run_start").reset_index()
    return wafers, points


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "company_c")
    check_files(folder)
    wafers, points = build(folder)
    wafers.to_csv(folder / "wafers.csv", index=False)
    points.to_csv(folder / "points.csv", index=False)
    print(f"완료: {folder / 'wafers.csv'} (웨이퍼 {len(wafers)}장, lot {wafers['lot'].nunique()}개, 지점 {len(points)}개)")


if __name__ == "__main__":
    main()
