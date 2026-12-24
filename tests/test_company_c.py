"""C사 전처리: 센서 순서가 달라도 이름으로 맞추고, 식각 결과는 입력에 남기지 않는다."""
import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

h5py = pytest.importorskip("h5py")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "prepare_company_c.py"


def _module():
    spec = importlib.util.spec_from_file_location("prepare_company_c", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _xlsx(path, rows):
    cells = "".join(
        "<row>" + "".join(f'<c r="A{i}" t="s"><v>{2 * i + j}</v></c>' for j in range(2)) + "</row>"
        for i in range(len(rows)))
    strings = "".join(f"<si><t>{v}</t></si>" for row in rows for v in row)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f"<sst>{strings}</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet><sheetData>{cells}</sheetData></worksheet>")


def test_build_matches_sensors_by_name(tmp_path):
    with h5py.File(tmp_path / "Dictionary_process.nc", "w") as f:
        f["data"] = np.array([0.0, 1.0, 2.0, 30.0], dtype="float32")
    with h5py.File(tmp_path / "Process_data.nc", "w") as f:
        for wafer, names, codes in ((1, [b"A", b"B"], [[1, 3], [2, 3]]), (2, [b"B", b"A"], [[3, 1], [3, 2]])):
            g = f.create_group(f"Day_2024_07_02_Wafer_{wafer:02d}")
            g["feature"] = names
            g["data"] = np.array(codes, dtype="uint16")
            g["times"] = np.array([wafer * 100.0, wafer * 100.0 + 1])
    etch = pd.DataFrame([
        {"experiment_key": f"2024-07-02_{w:02d}", "lot_number": 1, "wafer_number": w,
         "X": x, "Y": 0, "si_etch": 40 + w + x, "stepheight": 99.0}
        for w in (1, 2) for x in (1, 0)])
    etch.to_csv(tmp_path / "Si_Oxide_etch_89_points.csv", index=False)
    _xlsx(tmp_path / "Lot_status.xlsx", [("Lot No.", "Type"), ("Lot 1", "3C - SiO2 ")])

    wafers, points = _module().build(tmp_path)

    assert wafers["A_mean"].tolist() == [1.5, 1.5] and wafers["B_max"].tolist() == [30.0, 30.0]
    assert wafers[["si_etch_1", "si_etch_2"]].values.tolist() == [[41, 42], [42, 43]]
    assert points["X"].tolist() == [0, 1]
    assert wafers[["cond_count", "cond_target"]].values.tolist() == [[3, "SiO2"]] * 2
    assert not {"stepheight", "oxide_etch", "postox_thickness"} & set(wafers.columns)
