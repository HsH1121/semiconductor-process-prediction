"""비밀번호 해시, 기업 인증 코드, 세션 토큰(JWT), 로그인 시도 제한."""
from __future__ import annotations

import os
import secrets
import time

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

_ph = PasswordHasher()
# 없는 계정도 같은 시간이 걸리게 하려고 쓰는 더미 해시 (계정 존재 여부 노출 방지)
_DUMMY_HASH = _ph.hash("dummy-password-for-timing")

SESSION_COOKIE = "osaf_session"
SESSION_MINUTES = 30
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # 헷갈리는 문자(0/O, 1/I) 제외

_secret = os.environ.get("OSAF_JWT_SECRET") or secrets.token_urlsafe(48)  # 미설정 시 재시작마다 로그아웃


def hash_password(password: str) -> str:
    return _ph.hash(password)


def verify_password(password: str, hashed: str | None) -> bool:
    """hashed가 None이면 더미 해시로 검증해 시간을 맞추고 항상 False."""
    try:
        _ph.verify(hashed or _DUMMY_HASH, password)
    except (VerifyMismatchError, InvalidHashError):
        return False
    return hashed is not None


SUPER_CODE = "ADMIN"  # 예약된 기업 코드: 프로젝트 어드민 로그인용. 기업은 이 코드를 쓸 수 없다.
CODE_LENGTH = 5  # 외우기 쉽게 5자. 코드는 아이디·비밀번호와 함께 쓰는 식별 정보이고, 틀려도 응답이 같으며 시도 제한이 걸려 있다.


def new_company_code() -> str:
    while True:
        code = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(CODE_LENGTH))
        if code != SUPER_CODE:
            return code


_PW_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789"


def new_password(length: int = 16) -> str:
    return "".join(secrets.choice(_PW_ALPHABET) for _ in range(length))


def normalize_code(code: str) -> str:
    """대소문자·공백·하이픈을 무시한다 (ABCD-1234 = abcd1234)."""
    return code.upper().replace(" ", "").replace("-", "")


def make_token(user_id: int, company_id: int) -> str:
    now = int(time.time())
    return jwt.encode(
        {"sub": str(user_id), "cid": company_id, "iat": now, "exp": now + SESSION_MINUTES * 60},
        _secret, algorithm="HS256",
    )


def read_token(token: str) -> dict | None:
    try:
        return jwt.decode(token, _secret, algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


class LoginLimiter:
    """키(IP+계정)별 실패 횟수 제한. 프로세스 메모리 기준의 간단한 버전."""

    def __init__(self, max_fails: int = 5, window_sec: int = 300) -> None:
        self.max_fails, self.window = max_fails, window_sec
        self._fails: dict[str, list[float]] = {}

    def _recent(self, key: str) -> list[float]:
        cutoff = time.time() - self.window
        self._fails[key] = [t for t in self._fails.get(key, []) if t > cutoff]
        return self._fails[key]

    def blocked(self, key: str) -> bool:
        return len(self._recent(key)) >= self.max_fails

    def fail(self, key: str) -> None:
        self._recent(key).append(time.time())

    def reset(self, key: str) -> None:
        self._fails.pop(key, None)
