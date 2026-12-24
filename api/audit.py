"""감사 기록: 기업 정지·복구·삭제·코드 재발급을 누가 언제 했는지 한 줄씩(JSON) 덧붙인다.
비밀번호·인증 코드 같은 비밀값은 기록하지 않는다."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .config import audit_log_path


def log(action: str, actor: str, **fields: object) -> None:
    path = audit_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "action": action, "actor": actor, **fields}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
