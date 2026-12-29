"""D사 데이터(PHM Society 2016 Data Challenge, CMP) 전처리.

센서 시계열을 웨이퍼·단계당 한 행의 통계값으로 요약하고 평균 제거율(AVG_REMOVAL_RATE)을 붙인다.

  python -m scripts.prepare_company_d <원본폴더>   (출력: data/company_d)

원본폴더에는 압축을 푼 "2016 PHM DATA CHALLENGE CMP DATA SET"과 "… CMP VALIDATION DATA SET"을 둔다.
출력: wafer_stages.csv (학습용), audit.json (행 수, 중복, 정답 대조 결과). 원본 파일은 읽기만 한다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data_preparation.company_d.cmp.phm import KEYS, SIGNALS, add_row_id, read_partitions, read_raw
from data_preparation.company_d.cmp.timeseries import summarize_traces


def read_traces(files: list[Path]) -> tuple[pd.DataFrame, dict]:
    raw, metadata = read_raw(files)
    x, audit = summarize_traces(
        raw, keys=KEYS, timestamp="TIMESTAMP", channel="CHAMBER",
        channels=list(range(1, 7)), signals=SIGNALS, share_prefix="chamber_share_",
    )
    return x, {**audit, **metadata}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="압축을 푼 PHM 폴더들의 상위 폴더")
    parser.add_argument("--out", type=Path, default=Path("data/company_d"))
    parser.add_argument("--predict-only", action="store_true",
                        help="source 폴더 안의 새 센서 CSV만 집계해 정답 없이 new_inputs.csv로 저장")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.predict_only:
        x, audit = read_traces(sorted(args.source.glob("*.csv")))
        add_row_id(x).to_csv(args.out / "new_inputs.csv", index=False)
    else:
        data, audit = read_partitions(args.source, read_traces)
        data.to_csv(args.out / "wafer_stages.csv", index=False)
        (args.out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
