"""환경 변수 설정. 값은 호출 시점에 읽는다 (테스트에서 바꿀 수 있게)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COOKIE_SECURE = os.environ.get("OSAF_COOKIE_SECURE", "0") == "1"  # HTTPS 배포 시 1


def delete_wait_hours() -> float:
    """기업 정지 후 삭제할 수 있게 되기까지 기다리는 시간. 테스트·개발에서는 OSAF_DELETE_WAIT_HOURS=0."""
    return float(os.environ.get("OSAF_DELETE_WAIT_HOURS", "24"))


def audit_log_path() -> Path:
    return Path(os.environ.get("OSAF_AUDIT_LOG") or ROOT / "data" / "audit.log")


def runs_dir() -> Path:
    return Path(os.environ.get("OSAF_RUNS_DIR") or ROOT / "runs")
