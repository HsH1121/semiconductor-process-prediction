"""계정 관리 CLI. 발급 순서: 프로젝트 어드민(super) -> 기업 어드민 -> 기업 사용자(가입 후 기업 어드민 승인).

python -m api.manage seed                              # 개발용 프로젝트 어드민 admin/admin (첫 로그인에서 비밀번호 변경 강제)
python -m api.manage add-super me                      # 프로젝트 어드민 직접 생성
python -m api.manage add-company company_a "A사"       # 인증 코드를 한 번만 출력
python -m api.manage add-admin company_a alice         # 기업 어드민 (첫 로그인에서 비밀번호 변경 강제)
python -m api.manage list
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
from datetime import datetime, timedelta, timezone
import re
import shutil
import sqlite3
import sys

from . import db, files, security

SLUG_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
CODE_RE = re.compile(r"^[A-Z0-9]{5,32}$")  # normalize_code(하이픈 제거) 이후 기준
MIN_PASSWORD = 10
SEED_USERNAME = SEED_PASSWORD = "admin"  # 모두가 아는 값이므로 must_change_password=1로만 만든다


class DuplicateError(Exception):
    """이미 있는 값. what: name | slug | code"""

    MESSAGES = {"name": "이미 있는 기업명입니다.", "slug": "이미 있는 식별자입니다.",
                "code": "이미 사용 중인 기업 코드입니다. 다른 코드를 쓰세요.",
                "deleted_name": "삭제된 기업의 이름은 다시 쓸 수 없습니다.",
                "deleted_slug": "삭제된 기업의 식별자는 다시 쓸 수 없습니다."}

    def __init__(self, what: str, detail: str = "") -> None:
        super().__init__(f"{self.MESSAGES[what]} {detail}".strip())
        self.what = what


def clean_name(name: str) -> str:
    """앞뒤·중복 공백을 정리한다."""
    name = " ".join(name.split())
    if not name:
        raise ValueError("기업명을 입력하세요.")
    return name


def name_taken(conn: sqlite3.Connection, name: str) -> bool:
    """대소문자·공백 차이를 무시하고 같은 기업명이 있는지."""
    return conn.execute("SELECT 1 FROM companies WHERE lower(name) = lower(?)", (clean_name(name),)).fetchone() is not None


def auto_slug(conn: sqlite3.Connection, name: str) -> str:
    """기업명의 SHA-256 앞부분으로 식별자를 만든다 (c + 16진수 8자). 겹치면 길이를 늘린다."""
    digest = hashlib.sha256(clean_name(name).casefold().encode()).hexdigest()
    for n in (8, 12, 16, 24):
        slug = "c" + digest[:n]
        if not conn.execute("SELECT 1 FROM companies WHERE slug = ?", (slug,)).fetchone():
            return slug
    raise DuplicateError("slug")


def _check_free(conn: sqlite3.Connection, name: str, slug: str, code: str) -> None:
    if name_taken(conn, name):
        raise DuplicateError("name")
    if conn.execute("SELECT 1 FROM deleted_companies WHERE lower(name) = lower(?)", (name,)).fetchone():
        raise DuplicateError("deleted_name")
    if conn.execute("SELECT 1 FROM deleted_companies WHERE slug = ?", (slug,)).fetchone():
        raise DuplicateError("deleted_slug")
    if conn.execute("SELECT 1 FROM companies WHERE slug = ?", (slug,)).fetchone():
        raise DuplicateError("slug")
    if conn.execute("SELECT 1 FROM companies WHERE code = ?", (security.normalize_code(code),)).fetchone():
        raise DuplicateError("code")


def _validate(slug: str | None, code: str) -> None:
    if slug is not None and not SLUG_RE.match(slug):
        raise ValueError("식별자는 영문 소문자로 시작하는 소문자·숫자·밑줄 32자 이내여야 합니다.")
    if not CODE_RE.match(security.normalize_code(code)):
        raise ValueError("인증 코드는 영문·숫자 5자 이상이어야 합니다. (하이픈은 무시)")
    if security.normalize_code(code) == security.SUPER_CODE:
        raise ValueError("admin은 프로젝트 어드민 로그인용으로 예약된 코드입니다.")


class StateError(Exception):
    """지금 상태에서는 할 수 없는 작업 (이미 정지됨, 정지 전 삭제, 대기 시간 미경과 등)."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


NO_REASON = "사유 없음"
MAX_REASON = 10  # 목록의 상태 배지 한 줄에 들어가는 길이


def clean_reason(reason: str | None) -> str:
    """정지 사유를 한 줄로 정리한다. 비어 있으면 '사유 없음'. 10자를 넘으면 잘라 저장하지 않고 ValueError."""
    cleaned = " ".join((reason or "").split())
    if len(cleaned) > MAX_REASON:
        raise ValueError(f"정지 사유는 {MAX_REASON}자까지 쓸 수 있습니다.")
    return cleaned or NO_REASON


def suspend_company(slug: str, reason: str | None = None) -> str:
    """기업을 정지한다. 그 기업의 로그인과 이미 발급된 세션이 바로 막힌다 (되돌릴 수 있음). 저장한 사유를 돌려준다."""
    with db.connect() as conn:
        row = conn.execute("SELECT is_active FROM companies WHERE slug = ?", (slug,)).fetchone()
        if row is None:
            raise ValueError(f"기업이 없습니다: {slug}")
        if not row["is_active"]:
            raise StateError("이미 정지된 기업입니다.")
        reason = clean_reason(reason)
        conn.execute("UPDATE companies SET is_active = 0, suspended_at = ?, suspend_reason = ? WHERE slug = ?",
                     (_now().isoformat(timespec="seconds"), reason, slug))
    return reason


def restore_company(slug: str) -> None:
    with db.connect() as conn:
        row = conn.execute("SELECT is_active FROM companies WHERE slug = ?", (slug,)).fetchone()
        if row is None:
            raise ValueError(f"기업이 없습니다: {slug}")
        if row["is_active"]:
            raise StateError("정지 상태가 아닙니다.")
        conn.execute("UPDATE companies SET is_active = 1, suspended_at = NULL, suspend_reason = NULL WHERE slug = ?", (slug,))


def delete_available_at(suspended_at: str | None, wait_hours: float) -> datetime | None:
    return None if not suspended_at else datetime.fromisoformat(suspended_at) + timedelta(hours=wait_hours)


def delete_company(slug: str, wait_hours: float) -> dict:
    """정지된 기업을 삭제한다 (되돌릴 수 없음). 정지 후 wait_hours가 지나야 하며, 기업과 소속 계정이 함께 지워진다.
    이름·식별자는 삭제 기록에 남겨 다시 쓰지 못하게 한다. 기업이 올린 데이터셋·데이터 설명 문서도 지운다.
    run 결과 파일은 지우지 않는다. 파일을 못 지우면 계정은 그대로 두므로 다시 시도하면 된다."""
    with db.connect() as conn:
        row = conn.execute("SELECT id, name, is_active, suspended_at FROM companies WHERE slug = ?", (slug,)).fetchone()
        if row is None:
            raise ValueError(f"기업이 없습니다: {slug}")
        if row["is_active"]:
            raise StateError("먼저 기업을 정지해야 삭제할 수 있습니다.")
        ready = delete_available_at(row["suspended_at"], wait_hours)
        if ready is not None and _now() < ready:
            raise StateError(f"정지 후 {wait_hours:g}시간이 지나야 삭제할 수 있습니다. ({ready.astimezone().strftime('%Y-%m-%d %H:%M')} 이후)")
        files_deleted = _delete_files(slug)
        users = conn.execute("DELETE FROM users WHERE company_id = ?", (row["id"],)).rowcount
        conn.execute("DELETE FROM companies WHERE id = ?", (row["id"],))
        conn.execute("INSERT INTO deleted_companies (slug, name, deleted_at) VALUES (?, ?, ?)",
                     (slug, row["name"], _now().isoformat(timespec="seconds")))
    return {"name": row["name"], "users_deleted": users, "files_deleted": files_deleted}


def _delete_files(slug: str) -> int:
    """기업의 파일 보관함 폴더를 지우고 지운 파일 수를 돌려준다."""
    folder = files.files_dir() / slug
    if not folder.exists():
        return 0
    count = sum(1 for p in folder.rglob("*") if p.is_file())
    try:
        shutil.rmtree(folder)
    except OSError:
        raise StateError("기업 파일을 지우지 못해 삭제를 중단했습니다. 파일을 연 프로그램을 닫고 다시 시도하세요.")
    return count


def reissue_code(slug: str) -> str:
    """기업 코드를 새로 발급한다. 이전 코드는 바로 쓸 수 없게 된다. 새 코드를 돌려준다."""
    with db.connect() as conn:
        if conn.execute("SELECT 1 FROM companies WHERE slug = ?", (slug,)).fetchone() is None:
            raise ValueError(f"기업이 없습니다: {slug}")
        while True:
            code = security.new_company_code()
            if conn.execute("SELECT 1 FROM companies WHERE code = ?", (code,)).fetchone() is None:
                break
        conn.execute("UPDATE companies SET code = ? WHERE slug = ?", (code, slug))
    return code


def add_company(slug: str, name: str, code: str | None = None) -> str:
    code = code or security.new_company_code()  # 입력 원본(하이픈 포함)으로 중복을 확인한다
    _validate(slug, code)
    with db.connect() as conn:
        name = clean_name(name)
        _check_free(conn, name, slug, code)
        conn.execute("INSERT INTO companies (slug, name, code, created_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
                     (slug, name, security.normalize_code(code)))
    return code


def _insert_user(conn: sqlite3.Connection, company_id: int | None, username: str, password: str,
                 role: str, status: str, must_change: bool) -> None:
    conn.execute(
        "INSERT INTO users (company_id, username, password_hash, role, status, must_change_password) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (company_id, username, security.hash_password(password), role, status, int(must_change)))


def add_user(slug: str | None, username: str, password: str, role: str = "member",
             status: str = "active", must_change: bool = False) -> None:
    """slug가 None이면 프로젝트 어드민(super). 가입 신청은 role=member, status=pending으로 호출한다."""
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"비밀번호는 {MIN_PASSWORD}자 이상이어야 합니다.")
    with db.connect() as conn:
        company_id = None
        if slug is not None:
            row = conn.execute("SELECT id FROM companies WHERE slug = ?", (slug,)).fetchone()
            if row is None:
                raise ValueError(f"기업이 없습니다: {slug}")
            company_id = row["id"]
        _insert_user(conn, company_id, username, password, role, status, must_change)


def add_company_with_admin(slug: str | None, name: str, code: str, admin_username: str, admin_password: str) -> str:
    """기업과 기업 어드민을 한 번에 만든다 (둘 다 되거나 둘 다 안 된다). 어드민은 첫 로그인에서 비밀번호를 바꿔야 한다.

    slug가 None이면 기업명 해시로 식별자를 만든다. 만들어진 식별자를 돌려준다."""
    _validate(slug, code)
    if len(admin_password) < MIN_PASSWORD:
        raise ValueError(f"비밀번호는 {MIN_PASSWORD}자 이상이어야 합니다.")
    with db.connect() as conn:
        name = clean_name(name)
        slug = slug or auto_slug(conn, name)
        _check_free(conn, name, slug, code)
        cur = conn.execute("INSERT INTO companies (slug, name, code, created_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
                           (slug, name, security.normalize_code(code)))
        _insert_user(conn, cur.lastrowid, admin_username, admin_password, "admin", "active", True)
    return slug


def seed_super() -> bool:
    """개발용 프로젝트 어드민 admin/admin. 프로젝트 어드민이 이미 있으면 아무것도 하지 않는다."""
    with db.connect() as conn:
        if conn.execute("SELECT 1 FROM users WHERE role = 'super'").fetchone():
            return False
        _insert_user(conn, None, SEED_USERNAME, SEED_PASSWORD, "super", "active", True)
    return True


def _ask_password() -> str:
    pw = getpass.getpass("비밀번호: ")
    if pw != getpass.getpass("비밀번호 확인: "):
        raise ValueError("비밀번호가 일치하지 않습니다.")
    return pw


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m api.manage")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed")
    s = sub.add_parser("add-super"); s.add_argument("username")
    c = sub.add_parser("add-company"); c.add_argument("slug"); c.add_argument("name")
    a_ = sub.add_parser("add-admin"); a_.add_argument("slug"); a_.add_argument("username")
    sub.add_parser("list")
    a = p.parse_args(argv)
    try:
        if a.cmd == "seed":
            if seed_super():
                print("프로젝트 어드민 admin/admin을 만들었습니다. 첫 로그인에서 비밀번호를 바꿔야 합니다.")
                print("공개 서버에서는 만들고 바로 로그인해 비밀번호를 바꾸세요.")
            else:
                print("프로젝트 어드민이 이미 있어 아무것도 하지 않았습니다.")
        elif a.cmd == "add-super":
            add_user(None, a.username, _ask_password(), "super")
            print("프로젝트 어드민을 만들었습니다.")
        elif a.cmd == "add-company":
            print(f"기업 인증 코드 (다시 볼 수 없으니 지금 전달): {add_company(a.slug, a.name)}")
        elif a.cmd == "add-admin":
            add_user(a.slug, a.username, _ask_password(), "admin", must_change=True)
            print("기업 어드민을 만들었습니다. 첫 로그인에서 비밀번호를 바꿔야 합니다.")
        else:
            with db.connect() as conn:
                for r in conn.execute(
                        "SELECT c.slug, u.username, u.role, u.status, u.must_change_password FROM users u "
                        "LEFT JOIN companies c ON c.id = u.company_id ORDER BY c.slug, u.role, u.username"):
                    print(dict(r))
    except (ValueError, DuplicateError, StateError, sqlite3.IntegrityError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
