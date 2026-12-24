"""A사 데이터(Zenodo 23442538) 다운로드 + MD5 확인. 원본은 저장소에 올리지 않는다.

  python scripts/download_company_a.py [저장폴더]   (기본: data/company_a)
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/23442538/files/apc_spc_AlCu_inputs_outputs.csv/content"
MD5 = "e62fe8e15a1fa330588ef1b30765c5fa"
NAME = "apc_spc_AlCu_inputs_outputs.csv"


def main() -> None:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "company_a")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / NAME
    if not dst.exists():
        print(f"다운로드: {URL}")
        urllib.request.urlretrieve(URL, dst)
    md5 = hashlib.md5(dst.read_bytes()).hexdigest()
    if md5 != MD5:
        raise SystemExit(f"MD5 불일치: {md5} != {MD5}")
    print(f"완료: {dst} (MD5 확인)")


if __name__ == "__main__":
    main()
