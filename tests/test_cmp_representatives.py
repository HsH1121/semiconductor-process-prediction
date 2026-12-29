"""D사 대표값 추출. 합성 센서 기록만 쓰고 PHM 원본 파일은 읽지 않는다."""
from zipfile import ZipFile

import pandas as pd
import pytest

from data_preparation.company_d.cmp import prepare
from data_preparation.company_d.cmp.phm import KEYS, PARTS, ROW_ID, SIGNALS, TARGET
from data_preparation.company_d.cmp.representatives import C_SECONDS, PRESSURE, ROTATION, USAGE, read_traces
from osaf.config import load_config
from osaf.features import FeaturePipeline
from osaf.loader import load_measured, resolve_inputs


def sample(t, chamber=4, pressure=0, stage="A", **values):
    row = dict.fromkeys(SIGNALS, 0)
    for name in SIGNALS:
        if name.endswith("_PRESSURE"):
            row[name] = pressure
        if name.startswith("USAGE_OF_"):
            row[name] = 100 + t
    row.update(WAFER_ID="-4224160678", STAGE=stage, TIMESTAMP=t, CHAMBER=chamber,
               MACHINE_ID=2, MACHINE_DATA=chamber, **values)
    return row


def test_sorted_trace_revisits_and_stage_boundaries(tmp_path):
    rows = [sample(t, c) for t, c in enumerate([4, 4, 5, 6, 4])]
    rows += [sample(0, stage="B"), sample(0, USAGE_OF_DRESSER=104), rows[0]]
    df = pd.DataFrame(rows[::-1])
    paths = [tmp_path / f"{i}.csv" for i in range(3)]
    for path, chunk in zip(paths, [df[:4], df[4:], df[:0]]):
        chunk.to_csv(path, index=False)
    x, audit = read_traces(paths)
    pd.testing.assert_frame_equal(x, read_traces(paths[::-1])[0])
    assert audit["duplicate_rows"] == audit["merged_time_ties"] == audit["header_only"] == 1
    assert audit["samples"] == 6 and audit["examples"] == 2
    assert not x.duplicated(KEYS).any() and TARGET not in x
    assert set(x.WAFER_ID) == {"-4224160678"}
    a, b = (x.set_index("STAGE").loc[s] for s in ("A", "B"))
    assert a.CHAMBER_ROUTE == "4>5>6>4"
    assert a.USAGE_OF_DRESSER == 102 and b.USAGE_OF_DRESSER == 100
    assert a.USAGE_OF_BACKING_FILM == 100
    assert a.PRESSURE_SOURCE == "off"
    assert a.WAFER_ROTATION == a.SLURRY_FLOW_LINE_C == 0


def test_longest_stable_block_ignores_transients(tmp_path):
    pressures = [20]*5 + [0, 70, 99, 100, 100, 101, 102, 102, 40, 0]
    path = tmp_path / "trace.csv"
    pd.DataFrame([sample(i, pressure=p) for i, p in enumerate(pressures)]).to_csv(path, index=False)
    row = read_traces([path])[0].iloc[0]
    assert row.PRESSURE_SOURCE == "stable" and row.PRESSURE_SAMPLES == 6
    assert row.PRESSURIZED_CHAMBER_PRESSURE == row.EDGE_AIR_BAG_PRESSURE == 100.5


@pytest.mark.parametrize("split", ["time_gap", "chamber", "pressure_jump"])
def test_short_plateaus_cannot_be_stitched(tmp_path, split):
    path = tmp_path / "trace.csv"
    rows = [sample(i, pressure=50) for i in range(3)]
    rows += [sample(i + (10 if split == "time_gap" else 0),
                    chamber=5 if split == "chamber" else 4,
                    pressure=100 if split == "pressure_jump" else 50) for i in range(3, 6)]
    pd.DataFrame(rows).to_csv(path, index=False)
    assert read_traces([path])[0].iloc[0].PRESSURE_SOURCE == "fallback"


def test_positive_medians_modes_and_water_fraction(tmp_path):
    path = tmp_path / "trace.csv"
    rows = [sample(t, SLURRY_FLOW_LINE_A=flow, SLURRY_FLOW_LINE_B=speed,
                   SLURRY_FLOW_LINE_C=flow, WAFER_ROTATION=speed, STAGE_ROTATION=speed,
                   HEAD_ROTATION=speed, DRESSING_WATER_STATUS=int(t < 3))
            for t, (flow, speed) in enumerate([(0, 0)]*5 + [(1, 8), (4, 6), (6, 6), (30, 8)])]
    pd.DataFrame(rows).to_csv(path, index=False)
    row = read_traces([path])[0].iloc[0]
    assert row.SLURRY_FLOW_LINE_A == row.SLURRY_FLOW_LINE_C == 5
    assert row.SLURRY_FLOW_LINE_B == 6
    assert all(row[name] == 7 and row[name + "_MODE"] == 6 for name in ROTATION)
    assert row.SLURRY_FLOW_LINE_C_MEAN == 10.25 and row.SLURRY_FLOW_LINE_C_MODE == 1
    assert row.DRESSING_WATER_ON_FRACTION == pytest.approx(1/3)


def test_c_time_excludes_gaps_revisits_and_unobserved_tail(tmp_path):
    path = tmp_path / "trace.csv"
    rows = [sample(t, ch, SLURRY_FLOW_LINE_C=flow) for t, ch, flow in [
        (0, 4, 0), (1, 4, 8), (1.25, 4, 0), (2, 4, 8), (20, 4, 6),
        (21, 5, 8), (23, 5, 5), (24, 4, 5), (24.5, 4, 4),
    ]]
    pd.DataFrame(rows[::-1] + [rows[1]]).to_csv(path, index=False)
    result, audit = read_traces([path])
    row = result.iloc[0]
    assert row[C_SECONDS] == pytest.approx(0.25 + 2.0 + 0.5)
    assert row.C_SKIPPED_INTERVALS == audit["c_skipped_intervals"] == 3


def test_pressure_comparison_uses_one_active_mask_and_preserves_stable_metadata(tmp_path):
    path = tmp_path / "trace.csv"
    rows = [sample(i, 4 if i < 5 else 5, pressure=p, CENTER_AIR_BAG_PRESSURE=center)
            for i, (p, center) in enumerate([(10, 20)]*5 + [(40, 0)]*3 + [(80, 0)]*3 + [(0, 90)]*6)]
    pd.DataFrame(rows + [sample(0, stage="B", CENTER_AIR_BAG_PRESSURE=1)]).to_csv(path, index=False)
    result, _ = read_traces([path])
    a, b = result.iloc[0], result.iloc[1]
    assert a.PRESSURE_SOURCE == "stable" and a.PRESSURE_CHAMBER == 4 and a.PRESSURE_SAMPLES == 5
    assert a.PRESSURE_MAIN_ON_SAMPLES == 11
    assert a.PRESSURIZED_CHAMBER_PRESSURE == 10 and a.PRESSURIZED_CHAMBER_PRESSURE_MAIN_ON == 40
    assert a.CENTER_AIR_BAG_PRESSURE == 20 and a.CENTER_AIR_BAG_PRESSURE_MAIN_ON == 0
    assert b.PRESSURE_MAIN_ON_SAMPLES == 0 and b.CENTER_AIR_BAG_PRESSURE_MAIN_ON == 0
    assert b.PRESSURE_SOURCE == "fallback" and b.CENTER_AIR_BAG_PRESSURE == 1


def test_usage_and_alternative_inputs(tmp_path):
    path = tmp_path / "trace.csv"
    pd.DataFrame([sample(i, USAGE_OF_MEMBRANE=(100+i)*0.1, USAGE_OF_PRESSURIZED_SHEET=(100+i)*0.3)
                  for i in range(2)]).to_csv(path, index=False)
    x, audit = read_traces([path])
    assert [s for s in x if s.startswith("USAGE_")] == USAGE
    assert len(USAGE) == 4 and x.loc[0, USAGE].eq(100).all()
    assert audit["usage_checks"]["USAGE_OF_PRESSURIZED_SHEET"]["backing_ratio"] == pytest.approx(0.3)
    assert x.loc[0, C_SECONDS] == 0 and x.loc[0, "STAGE_ROTATION_MODE"] == 0
    assert len(prepare.DEFAULT_INPUTS) == 17
    assert C_SECONDS not in prepare.DEFAULT_INPUTS
    variants = prepare.input_sets()
    assert variants["initial_state"] == USAGE and variants["representatives"] == prepare.DEFAULT_INPUTS
    control = set(variants["rotation_mode"])
    assert set(variants["stage_rotation_median"]) ^ control == {"STAGE_ROTATION", "STAGE_ROTATION_MODE"}
    assert set(variants["c_duration"]) ^ control == {C_SECONDS}
    assert set(variants["pressure_main_on"]) ^ control == set(PRESSURE + [s+"_MAIN_ON" for s in PRESSURE])
    for inputs in variants.values():
        assert len(inputs) == len(set(inputs)) and set(inputs) <= set(x)
        assert set(s for s in inputs if s.startswith("USAGE_")) == set(USAGE)


def test_batch_and_unlabelled_inputs_match(tmp_path, monkeypatch):
    main = tmp_path / "2016 PHM DATA CHALLENGE CMP DATA SET"
    final = tmp_path / "2016 PHM DATA CHALLENGE CMP VALIDATION DATA SET"
    out = tmp_path / "derived"
    with ZipFile(tmp_path / "PHM16TestValidationAnswers.zip", "w") as archive:
        for i, name in enumerate(PARTS):
            base = final if name == "validation" else main
            traces = final / name if base == final else main / "CMP-data" / name
            traces.mkdir(parents=True)
            row = sample(i, pressure=30)
            row["WAFER_ID"] = f"00{i}"
            pd.DataFrame([row]).to_csv(traces / f"CMP-{name}-000.csv", index=False)
            labels = pd.DataFrame([dict(WAFER_ID=f"00{i}", STAGE="A", AVG_REMOVAL_RATE=i+1)])
            label = base / f"CMP-{name}-removalrate.csv"
            labels.to_csv(label, index=False)
            if name != "training":
                archive.write(label, "PHM16TestValidationAnswers/orig_" + label.name)

    # One sensor file per partition suffices for this small fixture.
    monkeypatch.setattr(prepare, "read_traces", lambda files: read_traces(files[:1]))
    audit = prepare.prepare(tmp_path, out)
    assert audit["test"]["answer_verified"] and audit["validation"]["answer_verified"]
    combined = pd.read_csv(out / "wafer_stages.csv", dtype={"WAFER_ID": str})
    assert combined[ROW_ID].tolist() == ["000_A", "001_A", "002_A"]
    assert combined.PARTITION.tolist() == ["train", "valid", "test"]
    assert combined[TARGET].tolist() == [1, 2, 3]
    assert set(pd.read_csv(out / "training_variation.csv").rows) == {1}
    paths = list((out / "configs").glob("*.yaml"))
    assert {p.stem for p in paths} == set(prepare.input_sets())
    for path in paths:
        cfg = load_config(path)
        df = load_measured(cfg)  # 설정에 적힌 상대 경로로 같은 폴더의 CSV를 찾는다
        inputs = resolve_inputs(cfg, list(df))
        assert inputs == prepare.input_sets()[path.stem] + prepare.CONTEXT and set(inputs) <= set(df)
        for part in [cfg.features, *(b for b in cfg.baselines if b.operators is not None)]:
            Z = FeaturePipeline(part.operators).fit_transform(df[inputs])
            assert all(pd.api.types.is_numeric_dtype(Z[c]) for c in Z)
    prepare.prepare_inputs(final / "validation", out)
    new = pd.read_csv(out / "new_inputs.csv", dtype={"WAFER_ID": str})
    assert not {TARGET, "PARTITION"} & set(new)
    pd.testing.assert_frame_equal(new, combined.iloc[2:][list(new)].reset_index(drop=True))
    labels.assign(AVG_REMOVAL_RATE=999).to_csv(label, index=False)
    with pytest.raises(ValueError, match="다릅니다"):
        prepare.prepare(tmp_path, out)
