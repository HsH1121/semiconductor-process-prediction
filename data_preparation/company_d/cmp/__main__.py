"""D사 CMP 센서 기록을 공정 회차별 대표값으로 변환한다."""
import argparse
import json
from pathlib import Path

from .prepare import prepare, prepare_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="PHM 압축 해제 상위 경로 또는 새 센서 CSV 전용 폴더")
    parser.add_argument("--out", type=Path, default=Path("data/company_d/representatives"))
    parser.add_argument("--predict-only", action="store_true", help="정답 없이 새 센서 기록만 변환")
    args = parser.parse_args()
    process = prepare_inputs if args.predict_only else prepare
    try:
        audit = process(args.source, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(f"저장 폴더 {args.out.resolve()}")


if __name__ == "__main__":
    main()
