"""Compatibility entry point for the original 66-feature CMP experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data_preparation.company_d.cmp.phm import (
    KEYS, SIGNALS, TARGET, attach_targets, read_partitions, read_raw,
)
from osaf.process_prediction.timeseries import summarize_traces


def read_traces(files: list[Path]) -> tuple[pd.DataFrame, dict]:
    raw, metadata = read_raw(files)
    x, audit = summarize_traces(
        raw, keys=KEYS, timestamp="TIMESTAMP", channel="CHAMBER",
        channels=list(range(1, 7)), signals=SIGNALS, share_prefix="chamber_share_",
    )
    return x, {**audit, **metadata}


def prepare(root: Path, out: Path) -> dict:
    data, audit = read_partitions(root, read_traces)
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "cmp.csv", index=False)
    data.loc[data.PARTITION == "test"].drop(columns=[TARGET, "PARTITION"]).to_csv(
        out / "predict.csv", index=False
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="압축을 푼 PHM 폴더들의 상위 폴더")
    parser.add_argument("--out", type=Path, default=Path("data/company_d"))
    parser.add_argument("--predict-only", action="store_true",
                        help="source 폴더 안의 신규 센서 CSV만 집계해 new_inputs.csv로 저장")
    args = parser.parse_args()
    if args.predict_only:
        x, report = read_traces(sorted(args.source.glob("*.csv")))
        args.out.mkdir(parents=True, exist_ok=True)
        x.to_csv(args.out / "new_inputs.csv", index=False)
        print(json.dumps(report, indent=2))
        return
    print(json.dumps(prepare(args.source, args.out), indent=2))


if __name__ == "__main__":
    main()
