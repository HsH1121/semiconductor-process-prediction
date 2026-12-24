"""계정 DB (SQLite). 기업·사용자 같은 작은 정보만 저장하고, 데이터·모델·보고서는 파일로 둔다."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    id          INTEGER PRIMARY KEY,
    slug        TEXT NOT NULL UNIQUE,      -- configs의 company 값 접두어 (예: company_a)
    name        TEXT NOT NULL,
    code        TEXT NOT NULL UNIQUE,      -- 기업 코드 원문(대문자, 공백·하이픈 제거). 코드가 없는 기업은 없다
    is_active   INTEGER NOT NULL DEFAULT 1,
    suspended_at TEXT,                     -- 정지한 시각(UTC). 정지 중일 때만 값이 있다
    suspend_reason TEXT,                   -- 정지 사유. 정지 중일 때만 값이 있다 (비우면 '사유 없음')
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP  -- 등록 시각(UTC, users.created_at 과 같은 형식)
);
-- 삭제된 기업의 이름·식별자. 같은 이름으로 다시 만들면 같은 식별자가 나와 예전 실행 결과가 새 기업에 보이므로 재사용을 막는다.
CREATE TABLE IF NOT EXISTS deleted_companies (
    slug       TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    deleted_at TEXT NOT NULL
);
-- 권한 계층: super(프로젝트 어드민, company_id 없음) > admin(기업 어드민) > member(기업 사용자)
-- super·admin은 상위 권한자가 발급하고, 회원가입은 member만 가능하며 pending -> 기업 어드민이 승인해야 active.
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY,
    company_id    INTEGER REFERENCES companies(id),
    username      TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'member' CHECK (role IN ('super', 'admin', 'member')),
    status        TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'active', 'disabled')),
    must_change_password INTEGER NOT NULL DEFAULT 0,  -- 발급받은 초기 비밀번호는 첫 로그인에서 바꿔야 한다
    created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (company_id, username),
    CHECK ((role = 'super') = (company_id IS NULL))
);
CREATE UNIQUE INDEX IF NOT EXISTS users_super_name ON users (username) WHERE company_id IS NULL;
"""


def db_path() -> Path:
    return Path(os.environ.get("OSAF_AUTH_DB") or ROOT / "data" / "auth.sqlite")


def _migrate_companies(conn: sqlite3.Connection) -> None:
    """이전 버전의 companies(code_digest / legacy_digest 열, 또는 코드가 비어 있을 수 있는 구조)를
    '코드 원문 필수' 구조로 옮긴다. 코드가 없는 기업이 있으면 임의로 만들지 않고 멈춘다."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(companies)")}
    if "code_digest" not in cols and "legacy_digest" not in cols:
        return
    missing = [r["slug"] for r in conn.execute("SELECT slug FROM companies" + (" WHERE code IS NULL" if "code" in cols else ""))]
    if missing:
        raise RuntimeError(f"기업 코드가 없는 기업이 있어 DB를 옮길 수 없습니다: {', '.join(missing)}. "
                           "이전 버전에서 먼저 코드를 발급하세요(총 어드민 > 코드 재발급).")
    suspended = "suspended_at" if "suspended_at" in cols else "NULL"
    created = "created_at" if "created_at" in cols else "NULL"
    conn.execute("PRAGMA foreign_keys = OFF")  # users가 companies를 참조하므로 표를 바꾸는 동안만 끈다
    conn.executescript(f"""
        BEGIN;
        CREATE TABLE companies_new (
            id INTEGER PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
            code TEXT NOT NULL UNIQUE, is_active INTEGER NOT NULL DEFAULT 1, suspended_at TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        INSERT INTO companies_new (id, slug, name, code, is_active, suspended_at, created_at)
            SELECT id, slug, name, code, is_active, {suspended}, {created} FROM companies;
        DROP TABLE companies;
        ALTER TABLE companies_new RENAME TO companies;
        COMMIT;
    """)
    conn.execute("PRAGMA foreign_keys = ON")


def connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _migrate_companies(conn)
    if "suspended_at" not in {r["name"] for r in conn.execute("PRAGMA table_info(companies)")}:  # 이전 버전 DB 이전
        conn.execute("ALTER TABLE companies ADD COLUMN suspended_at TEXT")
    if "suspend_reason" not in {r["name"] for r in conn.execute("PRAGMA table_info(companies)")}:
        conn.execute("ALTER TABLE companies ADD COLUMN suspend_reason TEXT")
    if "created_at" not in {r["name"] for r in conn.execute("PRAGMA table_info(companies)")}:
        # 등록 시각이 기록되기 전에 만든 기업: 그 기업에서 가장 먼저 만들어진 계정의 시각으로 채운다
        # (기업 어드민이 기업과 함께 만들어지므로 몇 초 이내의 차이). 계정이 없으면 비워 둔다.
        conn.execute("ALTER TABLE companies ADD COLUMN created_at TEXT")
        conn.execute("UPDATE companies SET created_at = (SELECT MIN(created_at) FROM users WHERE company_id = companies.id)")
    try:  # 기업명은 대소문자 무시하고 하나만. 이미 겹치는 데이터가 있으면 인덱스는 만들지 않고 코드에서 검사한다.
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS companies_name ON companies (lower(name))")
    except sqlite3.IntegrityError:
        pass
    conn.execute("DROP TABLE IF EXISTS company_runs")  # 삭제된 '실행 결과 연결' 기능의 테이블
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)")}
    if "must_change_password" not in cols:  # 이전 버전 DB 이전(migration)
        conn.execute("ALTER TABLE users ADD COLUMN must_change_password INTEGER NOT NULL DEFAULT 0")
    return conn
