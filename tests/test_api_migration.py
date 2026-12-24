"""이전 버전 DB(code_digest / legacy_digest 열)를 '코드 원문 필수' 구조로 옮기는 작업."""
from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from api import db, manage, security

PW = "correct-horse-1"
OLD_COMPANIES = """
CREATE TABLE companies (
    id INTEGER PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
    code_digest TEXT NOT NULL UNIQUE, code TEXT, legacy_digest TEXT, is_active INTEGER NOT NULL DEFAULT 1, suspended_at TEXT);
"""


def _old_db(path, *, with_codeless: bool = False):
    conn = sqlite3.connect(path)
    conn.executescript(OLD_COMPANIES)
    conn.execute("INSERT INTO companies (slug, name, code_digest, code) VALUES ('a', 'A사', 'x1', 'AAAAA')")
    conn.execute("INSERT INTO companies (slug, name, code_digest, code, is_active, suspended_at) "
                 "VALUES ('b', 'B사', 'x2', 'BBBBB', 0, '2026-12-01T00:00:00+00:00')")
    if with_codeless:
        conn.execute("INSERT INTO companies (slug, name, code_digest) VALUES ('hhs', '한화 시스템', 'x3')")
    conn.commit()
    conn.close()


def test_old_database_is_migrated_and_users_survive(tmp_path, monkeypatch):
    monkeypatch.setenv("OSAF_AUTH_DB", str(tmp_path / "auth.sqlite"))
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "runs"))
    _old_db(tmp_path / "auth.sqlite")
    with db.connect() as conn:  # 옮기기
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(companies)")}
        assert cols == {"id", "slug", "name", "code", "is_active", "suspended_at", "suspend_reason", "created_at"}
        rows = {r["slug"]: dict(r) for r in conn.execute("SELECT * FROM companies")}
    assert rows["a"]["code"] == "AAAAA"
    assert rows["b"]["is_active"] == 0 and rows["b"]["suspended_at"]                # 정지 상태도 그대로
    manage.add_user("a", "alice", PW, "admin")                                      # 외래 키가 새 표를 가리킨다
    with db.connect() as conn:                                                      # 두 번 연결해도 안전
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("SELECT count(*) FROM users").fetchone()[0] == 1

    from api import main
    main.limiter = security.LoginLimiter()
    c = TestClient(main.app)
    login = lambda code, user: c.post("/api/auth/login", json={"company_code": code, "username": user, "password": PW})  # noqa: E731
    assert login("aaaaa", "alice").status_code == 200
    assert login("bbbbb", "alice").status_code == 401


def test_old_database_with_a_company_without_code_is_refused(tmp_path, monkeypatch):
    """코드가 없는 기업은 있을 수 없다. 코드를 임의로 만들어 채우지 않고, 어떤 기업인지 알리며 멈춘다."""
    monkeypatch.setenv("OSAF_AUTH_DB", str(tmp_path / "auth.sqlite"))
    _old_db(tmp_path / "auth.sqlite", with_codeless=True)
    with pytest.raises(RuntimeError, match="hhs"):
        db.connect()
    conn = sqlite3.connect(tmp_path / "auth.sqlite")                               # DB는 그대로 남아 있다
    assert conn.execute("SELECT count(*) FROM companies").fetchone()[0] == 3


def test_registration_time_is_filled_from_first_account_for_existing_companies(tmp_path, monkeypatch):
    monkeypatch.setenv("OSAF_AUTH_DB", str(tmp_path / "auth.sqlite"))
    conn = sqlite3.connect(tmp_path / "auth.sqlite")  # 등록 시각 열이 없던 시절의 DB
    conn.executescript("""
        CREATE TABLE companies (id INTEGER PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
            code TEXT NOT NULL UNIQUE, is_active INTEGER NOT NULL DEFAULT 1, suspended_at TEXT);
        INSERT INTO companies (id, slug, name, code) VALUES (1, 'a', 'A사', 'AAAAA'), (2, 'b', 'B사', 'BBBBB');
        CREATE TABLE users (id INTEGER PRIMARY KEY, company_id INTEGER, username TEXT NOT NULL, password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'member', status TEXT NOT NULL DEFAULT 'pending',
            must_change_password INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        INSERT INTO users (company_id, username, password_hash, created_at) VALUES
            (1, 'late', 'x', '2026-12-20 10:00:00'), (1, 'first', 'x', '2026-12-01 09:00:00');
    """)
    conn.commit(); conn.close()
    with db.connect() as c:
        rows = {r["slug"]: r["created_at"] for r in c.execute("SELECT slug, created_at FROM companies")}
    assert rows["a"] == "2026-12-01 09:00:00"      # 가장 먼저 만들어진 계정의 시각
    assert rows["b"] is None                       # 계정이 없으면 비워 둔다 (지어내지 않는다)
    assert manage.add_company("c", "C사", "CCCCC") and db.connect().execute(
        "SELECT created_at FROM companies WHERE slug='c'").fetchone()[0]    # 새 기업은 생성 시각이 기록된다


def test_new_database_stores_plain_code_only(tmp_path, monkeypatch):
    monkeypatch.setenv("OSAF_AUTH_DB", str(tmp_path / "auth.sqlite"))
    code = manage.add_company("a", "A사", "ab-cde")
    with db.connect() as conn:
        row = dict(conn.execute("SELECT * FROM companies").fetchone())
    assert code == "ab-cde" and row["code"] == "ABCDE"
    assert "code_digest" not in row and "legacy_digest" not in row
