"""D사 원본 읽기와 통계값 집계, configs/company_d.yaml 검사. PHM 원본 파일 없이 실행한다."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_preparation.company_d.cmp.phm import KEYS, ROW_ID, SIGNALS, TARGET, add_row_id, attach_targets
from osaf.config import load_config
from osaf.loader import resolve_inputs
from scripts.prepare_company_d import read_traces


def test_multifile_ties_chambers_and_stage(tmp_path):
    rows = []
    for stage, chamber, ts, v in [
        ("A", 1, 12, 6), ("A", 1, 10, 2), ("A", 1, 10, 2),
        ("A", 1, 10, 4), ("A", 2, 10, 0), ("B", 1, 10, 9), ("B", 1, 11, 7),
    ]:
        rows.append(dict(WAFER_ID="-4224160678", STAGE=stage, CHAMBER=chamber,
                         MACHINE_ID=2, MACHINE_DATA=chamber, TIMESTAMP=ts,
                         **dict.fromkeys(SIGNALS, v)))
    df = pd.DataFrame(rows)
    files = [tmp_path / f"s{i}.csv" for i in range(3)]
    for part, path in zip([df[:2], df[2:], df[:0]], files):
        part.to_csv(path, index=False)
    x, stats = read_traces(files)
    reverse, _ = read_traces(files[::-1])
    pd.testing.assert_frame_equal(x, reverse)
    assert stats["duplicate_rows"] == stats["merged_time_ties"] == stats["header_only"] == 1
    assert stats["samples"] == 5 and stats["examples"] == 2
    assert x.WAFER_ID.tolist() == ["-4224160678"] * 2
    assert x[SIGNALS[0] + "_mean"].tolist() == [3, 8]
    assert x.loc[0, "log_elapsed"] == pytest.approx(np.log1p(2))
    assert x.loc[0, "chamber_share_1"] == pytest.approx(2/3)
    rows = add_row_id(x)
    assert rows[ROW_ID].tolist() == ["-4224160678_A", "-4224160678_B"]
    cfg = load_config(Path(__file__).parents[1] / "configs/company_d.yaml")
    assert cfg.dataset.id_column == ROW_ID and cfg.targets.resolve() == [TARGET]
    assert resolve_inputs(cfg, [*rows, TARGET, "PARTITION"]) == [c for c in x if c != "WAFER_ID"]


def test_answers_match_by_key_not_order(tmp_path):
    features = pd.DataFrame([["w", "B"], ["w", "A"]], columns=KEYS)
    path, answer = tmp_path / "rates.csv", tmp_path / "answers.csv"
    labels = features.assign(AVG_REMOVAL_RATE=[90, 70])
    labels.to_csv(path, index=False)
    labels[::-1].to_csv(answer, index=False)
    assert attach_targets(features, path, answer)[TARGET].tolist() == [90, 70]
    with pytest.raises(ValueError, match="1:1"):
        attach_targets(features.iloc[:1], path, None)
    labels.assign(AVG_REMOVAL_RATE=9).to_csv(answer, index=False)
    with pytest.raises(ValueError, match="다릅니다"):
        attach_targets(features, path, answer)
    pd.concat([labels, labels]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="중복"):
        attach_targets(features, path, None)
