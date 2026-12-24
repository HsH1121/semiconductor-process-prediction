"""로컬 앱 API.

실행: uvicorn api.main:app --port 8000   (저장소 루트에서)

권한 계층: 프로젝트 어드민(super) -> 기업 어드민(admin) -> 기업 사용자(member)
- 로그인: 기업 인증 코드 + 아이디 + 비밀번호 -> HttpOnly 세션 쿠키. 프로젝트 어드민도 같은 화면에서 기업 코드에 `admin`을 넣어 로그인한다.
- 회원가입은 기업 사용자만. 가입하면 pending이고 기업 어드민이 승인해야 로그인된다.
- 기업 어드민은 프로젝트 어드민이, 기업은 프로젝트 어드민이 만든다.
- run 조회는 토큰의 company_id로 서버에서 제한한다 (요청 파라미터로 기업을 받지 않음). 타 기업 run은 404.
- 프로젝트 어드민은 기업 데이터(run)를 볼 수 없다 (지적자산 보호). 계정·기업 관리만 한다.
"""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from pathlib import Path
from typing import Literal

import yaml
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import predict, audit, db, drafts, files, manage, security, train
from .config import COOKIE_SECURE, delete_wait_hours, runs_dir

app = FastAPI(title="OSAF", docs_url=None, redoc_url=None)
limiter = security.LoginLimiter()
check_limiter = security.LoginLimiter(max_fails=30, window_sec=300)  # 중복 확인은 넉넉하게
WEB_DIST = db.ROOT / "web" / "dist"
BAD_LOGIN = "인증 정보가 올바르지 않습니다."


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginBody(Strict):
    company_code: str = Field(min_length=1, max_length=64)
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class SignupBody(Strict):
    company_code: str = Field(min_length=1, max_length=64)
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    password: str = Field(min_length=manage.MIN_PASSWORD, max_length=256)


class User(BaseModel):
    id: int
    username: str
    role: Literal["super", "admin", "member"]
    company_id: int | None
    company_slug: str | None
    company_name: str | None
    must_change_password: bool


# ---- 세션 -------------------------------------------------------------------------------------

USER_SQL = ("SELECT u.id, u.username, u.role, u.status, u.password_hash, u.company_id, u.must_change_password, "
            "c.slug AS company_slug, c.name AS company_name FROM users u "
            "LEFT JOIN companies c ON c.id = u.company_id ")


def current_user(request: Request) -> User:
    claims = security.read_token(request.cookies.get(security.SESSION_COOKIE, ""))
    if claims is None:
        raise HTTPException(401, "로그인이 필요합니다.")
    with db.connect() as conn:
        row = conn.execute(
            USER_SQL + "WHERE u.id = ? AND u.company_id IS ? AND u.status = 'active' "
            "AND (u.company_id IS NULL OR c.is_active = 1)",
            (int(claims["sub"]), claims["cid"])).fetchone()
    if row is None:
        raise HTTPException(401, "로그인이 필요합니다.")
    return User(**{k: row[k] for k in User.model_fields})


def active_user(user: User = Depends(current_user)) -> User:
    """초기 비밀번호를 바꾸기 전에는 /me, 비밀번호 변경, 로그아웃 외에 아무것도 쓸 수 없다."""
    if user.must_change_password:
        raise HTTPException(403, "먼저 비밀번호를 변경하세요.")
    return user


def company_user(user: User = Depends(active_user)) -> User:
    if user.role == "super":
        raise HTTPException(403, "프로젝트 어드민은 기업 데이터에 접근할 수 없습니다.")
    return user


def company_admin(user: User = Depends(company_user)) -> User:
    if user.role != "admin":
        raise HTTPException(403, "기업 어드민만 사용할 수 있습니다.")
    return user


def super_user(user: User = Depends(active_user)) -> User:
    if user.role != "super":
        raise HTTPException(403, "프로젝트 어드민만 사용할 수 있습니다.")
    return user


def _start_session(response: Response, row: sqlite3.Row) -> User:
    response.set_cookie(
        security.SESSION_COOKIE, security.make_token(row["id"], row["company_id"]),
        max_age=security.SESSION_MINUTES * 60, httponly=True, samesite="lax", secure=COOKIE_SECURE, path="/")
    return User(**{k: row[k] for k in User.model_fields})


def _finish_login(row: sqlite3.Row | None, password: str, key: str, response: Response) -> User:
    """비밀번호를 먼저 확인한다. 상태(승인 대기 등)는 비밀번호가 맞은 사람에게만 알려 준다."""
    if not security.verify_password(password, row["password_hash"] if row is not None and row["id"] else None):
        limiter.fail(key)
        raise HTTPException(401, BAD_LOGIN)  # 코드·아이디·비밀번호 중 무엇이 틀렸는지 알려 주지 않는다.
    if row["status"] == "pending":
        raise HTTPException(403, "기업 어드민의 승인을 기다리는 중입니다.")
    if row["status"] == "disabled":
        raise HTTPException(403, "사용할 수 없는 계정입니다. 기업 어드민에게 문의하세요.")
    limiter.reset(key)
    return _start_session(response, row)


# 기업 코드 확인: 저장된 코드 원문과 비교한다 (대소문자·공백·하이픈 무시)
CODE_MATCH = "c.code = ?"


def _code_args(code: str) -> tuple[str]:
    return (security.normalize_code(code),)


def _key(request: Request, *parts: str) -> str:
    return "|".join([request.client.host if request.client else "-", *parts])


@app.post("/api/auth/login")
def login(body: LoginBody, request: Request, response: Response) -> User:
    key = _key(request, security.normalize_code(body.company_code), body.username)
    if limiter.blocked(key):
        raise HTTPException(429, "시도가 너무 많습니다. 잠시 후 다시 시도하세요.")
    with db.connect() as conn:
        if security.normalize_code(body.company_code) == security.SUPER_CODE:
            # 예약된 코드: 프로젝트 어드민. 코드는 공개된 값이라 아이디·비밀번호와 시도 제한으로 지킨다.
            row = conn.execute(USER_SQL + "WHERE u.role = 'super' AND u.username = ?", (body.username,)).fetchone()
        else:
            row = conn.execute(
                USER_SQL + f"WHERE {CODE_MATCH} AND c.is_active = 1 AND u.username = ?",
                (*_code_args(body.company_code), body.username)).fetchone()
    return _finish_login(row, body.password, key, response)


@app.post("/api/auth/signup", status_code=202)
def signup(body: SignupBody, request: Request) -> dict:
    """기업 사용자 가입 신청. 코드·아이디 중복 여부와 무관하게 같은 응답을 준다 (코드 추측·아이디 조회 방지)."""
    key = _key(request, "signup")
    if limiter.blocked(key):
        raise HTTPException(429, "시도가 너무 많습니다. 잠시 후 다시 시도하세요.")
    limiter.fail(key)  # 가입 신청도 시도 횟수로 센다 (성공해도 초기화하지 않는다)
    with db.connect() as conn:
        co = conn.execute(f"SELECT slug FROM companies c WHERE {CODE_MATCH} AND c.is_active = 1",
                          _code_args(body.company_code)).fetchone()
    if co is None:
        security.hash_password(body.password)  # 유효한 코드와 응답 시간을 맞춘다
    else:
        try:
            manage.add_user(co["slug"], body.username, body.password, "member", "pending")
        except sqlite3.IntegrityError:
            pass
    return {"message": "가입 신청이 접수되었습니다. 기업 어드민의 승인 후 로그인할 수 있습니다."}


class CheckUsernameBody(Strict):
    company_code: str = Field(min_length=1, max_length=64)
    username: str = Field(min_length=1, max_length=32)


@app.post("/api/auth/check-username")
def check_username(body: CheckUsernameBody, request: Request) -> dict:
    """가입 화면의 아이디 중복 확인. 코드가 틀려도 '사용 가능'으로 답해 코드가 맞는지는 알 수 없게 한다.
    코드를 아는 사람만 그 기업의 아이디 사용 여부를 볼 수 있고, 횟수를 제한한다."""
    key = _key(request, "check-username")
    if check_limiter.blocked(key):
        raise HTTPException(429, "시도가 너무 많습니다. 잠시 후 다시 시도하세요.")
    check_limiter.fail(key)
    with db.connect() as conn:
        taken = conn.execute(
            "SELECT 1 FROM users u JOIN companies c ON c.id = u.company_id "
            f"WHERE {CODE_MATCH} AND c.is_active = 1 AND lower(u.username) = lower(?)",
            (*_code_args(body.company_code), body.username)).fetchone()
    return {"available": taken is None}


@app.post("/api/auth/logout", status_code=204)
def logout(response: Response) -> None:
    response.delete_cookie(security.SESSION_COOKIE, path="/")


@app.get("/api/auth/me")
def me(user: User = Depends(current_user)) -> User:
    return user


class ChangePasswordBody(Strict):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=manage.MIN_PASSWORD, max_length=256)
    new_username: str | None = Field(default=None, min_length=3, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")


@app.post("/api/auth/change-password")
def change_password(body: ChangePasswordBody, request: Request, user: User = Depends(current_user)) -> User:
    """비밀번호 변경. 발급받은 초기 비밀번호를 쓰는 첫 로그인에서는 아이디도 함께 바꿀 수 있다."""
    key = _key(request, "chpw", str(user.id))
    if limiter.blocked(key):
        raise HTTPException(429, "시도가 너무 많습니다. 잠시 후 다시 시도하세요.")
    if body.new_username is not None and not user.must_change_password:
        raise HTTPException(400, "아이디는 첫 로그인에서만 바꿀 수 있습니다.")
    with db.connect() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user.id,)).fetchone()
        if not security.verify_password(body.current_password, row["password_hash"]):
            limiter.fail(key)
            raise HTTPException(400, "현재 비밀번호가 올바르지 않습니다.")
        if body.new_password == body.current_password:
            raise HTTPException(400, "새 비밀번호는 현재 비밀번호와 달라야 합니다.")
        try:
            conn.execute("UPDATE users SET password_hash = ?, username = ?, must_change_password = 0 WHERE id = ?",
                         (security.hash_password(body.new_password), body.new_username or user.username, user.id))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "이미 있는 아이디입니다.")
        row = conn.execute(USER_SQL + "WHERE u.id = ?", (user.id,)).fetchone()
    limiter.reset(key)
    return User(**{k: row[k] for k in User.model_fields})


# ---- 기업 어드민: 자기 기업 사용자 승인 ----------------------------------------------------------

class StatusBody(Strict):
    status: Literal["active", "disabled"]


@app.get("/api/admin/users")
def admin_users(user: User = Depends(company_admin)) -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute("SELECT id, username, role, status, created_at FROM users "
                            "WHERE company_id = ? ORDER BY status = 'pending' DESC, created_at DESC",
                            (user.company_id,)).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/admin/users/{user_id}/status")
def admin_set_status(user_id: int, body: StatusBody, user: User = Depends(company_admin)) -> dict:
    """승인(pending/disabled -> active), 거절·정지(-> disabled). 자기 기업의 member만 다룰 수 있다."""
    with db.connect() as conn:
        cur = conn.execute("UPDATE users SET status = ? WHERE id = ? AND company_id = ? AND role = 'member'",
                           (body.status, user_id, user.company_id))
    if cur.rowcount == 0:
        raise HTTPException(404, "사용자를 찾을 수 없습니다.")
    return {"id": user_id, "status": body.status}


# ---- 프로젝트 어드민: 기업·기업 어드민 발급 -------------------------------------------------------

class CompanyBody(Strict):
    """기업 + 기업 어드민을 한 번에 만든다. 코드·비밀번호는 /api/super/generate의 난수를 쓰는 것을 권장."""
    # 비우면 기업명 해시로 자동 생성. 기존 run(config의 company 값)과 연결하려면 그 값을 직접 입력한다.
    slug: str | None = Field(default=None, pattern=manage.SLUG_RE.pattern)
    name: str = Field(min_length=1, max_length=64)
    company_code: str = Field(min_length=5, max_length=64)
    admin_username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    admin_password: str = Field(min_length=manage.MIN_PASSWORD, max_length=256)


class AdminBody(Strict):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    password: str = Field(min_length=manage.MIN_PASSWORD, max_length=256)


@app.get("/api/super/companies")
def super_companies(_: User = Depends(super_user)) -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT c.id, c.slug, c.name, c.is_active, c.suspended_at, c.suspend_reason, c.created_at, c.code, "
            "(SELECT COUNT(*) FROM users u WHERE u.company_id = c.id AND u.role = 'admin') AS admins, "
            "(SELECT COUNT(*) FROM users u WHERE u.company_id = c.id AND u.role = 'member') AS members "
            "FROM companies c ORDER BY c.slug").fetchall()
    out = []
    for r in rows:
        ready = manage.delete_available_at(r["suspended_at"], delete_wait_hours())
        row = dict(r)
        if row["created_at"]:  # DB는 UTC를 'YYYY-MM-DD HH:MM:SS'로 저장한다. 화면이 시간대를 바르게 해석하도록 ISO(+00:00)로 낸다.
            row["created_at"] = row["created_at"].replace(" ", "T") + "+00:00"
        out.append({**row, "delete_available_at": ready.isoformat(timespec="seconds") if ready else None})
    return out


# ---- 기업 정지·복구·삭제·코드 재발급: 비밀번호를 다시 확인하고, 정지·삭제는 기업명도 정확히 입력해야 한다 ----

class ConfirmBody(Strict):
    password: str = Field(min_length=1, max_length=256)


class NameConfirmBody(ConfirmBody):
    name: str = Field(min_length=1, max_length=64)


class SuspendBody(NameConfirmBody):
    reason: str | None = Field(default=None, max_length=200)  # 비우면 '사유 없음'


def _reconfirm(user: User, password: str, request: Request) -> None:
    """세션이 열려 있어도 위험한 작업은 비밀번호를 다시 확인한다 (틀리면 횟수 제한)."""
    key = _key(request, "super-confirm", str(user.id))
    if limiter.blocked(key):
        raise HTTPException(429, "시도가 너무 많습니다. 잠시 후 다시 시도하세요.")
    with db.connect() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user.id,)).fetchone()
    if not security.verify_password(password, row["password_hash"]):
        limiter.fail(key)
        raise HTTPException(400, "비밀번호가 올바르지 않습니다.")
    limiter.reset(key)


def _company_name(slug: str) -> str:
    with db.connect() as conn:
        row = conn.execute("SELECT name FROM companies WHERE slug = ?", (slug,)).fetchone()
    if row is None:
        raise HTTPException(404, "기업을 찾을 수 없습니다.")
    return row["name"]


def _require_name(slug: str, typed: str) -> str:
    name = _company_name(slug)
    if " ".join(typed.split()) != name:
        raise HTTPException(400, "기업명이 일치하지 않습니다.")
    return name


def _act(fn, *args):  # type: ignore[no-untyped-def]
    try:
        return fn(*args)
    except ValueError:
        raise HTTPException(404, "기업을 찾을 수 없습니다.")
    except manage.StateError as e:
        raise HTTPException(409, str(e))


@app.post("/api/super/companies/{slug}/suspend")
def super_suspend(slug: str, body: SuspendBody, request: Request, user: User = Depends(super_user)) -> dict:
    try:
        reason = manage.clean_reason(body.reason)  # 비밀번호 확인 전에 먼저 거른다
    except ValueError as e:
        raise HTTPException(422, str(e))
    name = _require_name(slug, body.name)
    _reconfirm(user, body.password, request)
    reason = _act(manage.suspend_company, slug, reason)
    audit.log("company.suspend", user.username, slug=slug, name=name, reason=reason)
    return {"slug": slug, "suspended": True, "reason": reason}


@app.post("/api/super/companies/{slug}/restore")
def super_restore(slug: str, body: ConfirmBody, request: Request, user: User = Depends(super_user)) -> dict:
    name = _company_name(slug)
    _reconfirm(user, body.password, request)
    _act(manage.restore_company, slug)
    audit.log("company.restore", user.username, slug=slug, name=name)
    return {"slug": slug, "suspended": False}


@app.post("/api/super/companies/{slug}/delete")
def super_delete(slug: str, body: NameConfirmBody, request: Request, user: User = Depends(super_user)) -> dict:
    """정지된 기업만, 정지 후 대기 시간(기본 24시간)이 지나야 삭제할 수 있다. 되돌릴 수 없다."""
    name = _require_name(slug, body.name)
    _reconfirm(user, body.password, request)
    result = _act(manage.delete_company, slug, delete_wait_hours())
    audit.log("company.delete", user.username, slug=slug, name=name, users_deleted=result["users_deleted"],
              files_deleted=result["files_deleted"])
    return {"slug": slug, "deleted": True, **result}


@app.post("/api/super/companies/{slug}/reissue-code")
def super_reissue_code(slug: str, body: ConfirmBody, request: Request, user: User = Depends(super_user)) -> dict:
    """기업 코드를 새로 발급한다. 이전 코드는 바로 막힌다."""
    name = _company_name(slug)
    _reconfirm(user, body.password, request)
    code = _act(manage.reissue_code, slug)
    audit.log("company.reissue_code", user.username, slug=slug, name=name)  # 코드 자체는 기록하지 않는다
    return {"slug": slug, "code": code}


@app.post("/api/super/generate")
def super_generate(response: Response, _: User = Depends(super_user)) -> dict:
    """기업 인증 코드와 초기 비밀번호용 난수 (암호학적 난수). 서버에 저장하지 않는다."""
    response.headers["Cache-Control"] = "no-store"
    return {"company_code": security.new_company_code(), "password": security.new_password()}


@app.post("/api/super/companies", status_code=201)
def super_add_company(body: CompanyBody, _: User = Depends(super_user)) -> dict:
    """응답에 비밀번호·코드를 되돌려주지 않는다 (입력한 값을 기업 어드민에게 전달하는 것은 화면에서 처리)."""
    try:
        slug = manage.add_company_with_admin(body.slug, body.name, body.company_code,
                                             body.admin_username, body.admin_password)
    except manage.DuplicateError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "이미 있는 기업입니다.")
    return {"slug": slug, "name": manage.clean_name(body.name), "admin_username": body.admin_username}


@app.get("/api/super/check-company")
def super_check_company(name: str = Query(min_length=1, max_length=64), _: User = Depends(super_user)) -> dict:
    """기업명 중복 확인 (대소문자·공백 차이 무시)."""
    with db.connect() as conn:
        return {"available": not manage.name_taken(conn, name)}


@app.post("/api/super/companies/{slug}/admins", status_code=201)
def super_add_admin(slug: str, body: AdminBody, _: User = Depends(super_user)) -> dict:
    try:
        manage.add_user(slug, body.username, body.password, "admin", "active", must_change=True)
    except ValueError:
        raise HTTPException(404, "기업을 찾을 수 없습니다.")
    except sqlite3.IntegrityError:
        raise HTTPException(409, "이미 있는 아이디입니다.")
    return {"slug": slug, "username": body.username}


# ---- run 조회 (기업별 제한) ---------------------------------------------------------------------

def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.exists() else None


def _owned(meta: dict, user: User) -> bool:
    """run 설정의 company 값이 기업 식별자(slug) 또는 그 하위(slug_*)인지. 폴더 이름이 아니라 metadata로 판단한다."""
    c = meta.get("config", {}).get("company", "")
    return c == user.company_slug or c.startswith(f"{user.company_slug}_")


def _my_runs(user: User) -> list[tuple[Path, dict]]:
    out = []
    for f in runs_dir().glob("*/metadata.json"):
        meta = json.loads(f.read_text(encoding="utf-8"))
        if _owned(meta, user):
            out.append((f.parent, meta))
    return sorted(out, key=lambda t: t[1]["created_at"], reverse=True)


METRIC_LABELS = {"mae": "MAE", "rmse": "RMSE", "r2": "R²"}  # 없는 이름은 그대로 보인다
STAT_LABELS = {"mean": "평균", "min": "최소", "max": "최대"}


def _target_label(company: str) -> str:
    """무엇을 예측한 run인지 (두께, 비저항 등). ui/labels.yaml에 없으면 company 값을 그대로 보인다."""
    path = db.ROOT / "ui" / "labels.yaml"
    groups = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None
    for names in (groups or {}).values():
        if company in names:
            return names[company]
    return company


def _fields(meta: dict) -> list[dict]:
    """목록 표에 그릴 항목을 run의 metadata에 있는 값으로 만든다. 기업별 분기는 두지 않는다.

    kind=info(데이터 설명)는 화면에서 모든 실행이 같으면 표 위에 한 번만 보인다. metric은 항상 열이다.
    """
    profile, split = meta.get("profile") or {}, meta.get("split") or {}
    metrics = meta.get("valid_metrics") or {}
    out: list[dict] = []

    def add(kind: str, key: str, label: str, value: object) -> None:
        if value not in (None, "", 0):
            out.append({"kind": kind, "key": key, "label": label, "value": value})

    def metric(key: str, label: str, value: object) -> None:
        if value is not None:  # 지표는 0도 값이다
            out.append({"kind": "metric", "key": key, "label": label, "value": value})

    add("info", "process", "공정", meta.get("config", {}).get("process"))
    add("info", "targets", "타깃 수", len(meta.get("targets", [])))
    add("info", "inputs", "입력 수", profile.get("input_columns"))
    add("info", "categorical", "범주 인자", ", ".join(profile.get("categorical_inputs") or []))

    for name, v in ((metrics.get("model") or {}).get("overall") or {}).items():
        metric(f"model.{name}", METRIC_LABELS.get(name, name), v)
    # 그룹 단위 교차검증을 한 run만 가진 값
    group = split.get("group_column") or "그룹"
    for stat, v in ((((split.get("cv") or {}).get("group_rmse") or {}).get("model")) or {}).items():
        metric(f"cv.{stat}", f"{group} RMSE {STAT_LABELS.get(stat, stat)}", v)
    baselines = [r for n, m in metrics.items() if n != "model"
                 if (r := (m.get("overall") or {}).get("rmse")) is not None]
    metric("baseline.rmse", "기준선 최저 RMSE", min(baselines, default=None))
    return out


def _summary(path: Path, meta: dict) -> dict:
    overall = (meta.get("valid_metrics", {}).get("model") or {}).get("overall", {})
    return {
        "run_id": meta["run_id"], "company": meta["config"]["company"], "process": meta["config"].get("process"),
        "created_at": meta["created_at"], "model_version": meta.get("model_version"),
        "targets": len(meta.get("targets", [])),
        "target": _target_label(meta["config"]["company"]),
        "fields": _fields(meta),
        "valid": {k: overall.get(k) for k in ("mae", "rmse", "r2")},
        "has_predictions": (path / "predictions.csv").exists(),
        "has_pre_report": (path / "pre_report.md").exists(),
        "has_post_report": (path / "post_report.md").exists(),
        "can_predict": predict.can_predict(path, meta),
    }


@app.get("/api/runs")
def list_runs(user: User = Depends(company_user)) -> list[dict]:
    return [_summary(p, m) for p, m in _my_runs(user)]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str, user: User = Depends(company_user)) -> dict:
    # 폴더를 경로로 열지 않고 목록에서 run_id를 찾는다 (경로 탈출 방지).
    for p, meta in _my_runs(user):
        if meta["run_id"] == run_id:
            # 보고서가 참조하는 웨이퍼 맵. 파일 이름은 고정 목록만 읽는다.
            maps = {n: _read(p / n) for n in ("wafer_map_pre.svg", "wafer_map_post.svg")}
            return {**_summary(p, meta), "pre_report": _read(p / "pre_report.md"),
                    "post_report": _read(p / "post_report.md"),
                    "wafer_maps": {n: svg for n, svg in maps.items() if svg is not None}}
    raise HTTPException(404, "run을 찾을 수 없습니다.")


@app.get("/api/runs/{run_id}/predictions.csv")
def download_predictions(run_id: str, user: User = Depends(company_user)) -> Response:
    """예측 결과 전체. 비교 기준선 행은 빼고 본 모델의 예측만 준다."""
    for p, meta in _my_runs(user):
        if meta["run_id"] == run_id and (p / "predictions.csv").is_file():
            with (p / "predictions.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            columns = [c for c in (rows[0] if rows else {}) if c != "predictor"]
            out = io.StringIO()
            writer = csv.DictWriter(out, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(r for r in rows if r.get("predictor", "model") == "model")
            return Response("\ufeff" + out.getvalue(), media_type="text/csv; charset=utf-8",
                            headers={"Content-Disposition": 'attachment; filename="predictions.csv"'})
    raise HTTPException(404, "예측 결과를 찾을 수 없습니다.")


class InputBody(Strict):
    csv: str = Field(min_length=1, max_length=5_000_000)


def _model_run(run_id: str, user: User) -> tuple[Path, dict]:
    for p, meta in _my_runs(user):  # 타 기업 run은 존재 여부도 숨긴다
        if meta["run_id"] == run_id and predict.can_predict(p, meta):
            return p, meta
    raise HTTPException(404, "예측에 쓸 수 있는 모델을 찾을 수 없습니다.")


@app.get("/api/runs/{run_id}/input-spec")
def input_spec(run_id: str, user: User = Depends(company_user)) -> dict:
    return predict.input_spec(_model_run(run_id, user)[1])


@app.post("/api/runs/{run_id}/predictions", status_code=201)
def create_prediction_report(run_id: str, body: InputBody, user: User = Depends(company_user)) -> dict:
    base, meta = _model_run(run_id, user)
    try:
        return {"run_id": predict.create_pre_report(base, meta, body.csv, runs_dir())}
    except ValueError as e:
        raise HTTPException(422, str(e))
    except FileNotFoundError:
        raise HTTPException(409, "학습 데이터 파일이 없어 보고서를 만들 수 없습니다. 관리자에게 문의하세요.")


app.include_router(files.make_router(company_admin))  # 기업 어드민의 데이터셋·데이터 설명 문서. 정적 서빙보다 먼저

app.include_router(drafts.make_router(company_admin))  # 기업 어드민의 설정(YAML) 초안

app.include_router(train.make_router(company_admin))  # 저장한 설정으로 학습

class SpaFiles(StaticFiles):
    """없는 경로(/login 등 React 라우트)는 index.html로 돌려 새로고침해도 화면이 열리게 한다."""

    async def get_response(self, path: str, scope):  # type: ignore[no-untyped-def]
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            # /api/* 와 파일 확장자가 있는 경로(assets 등)는 진짜 404로 둔다. 화면 경로만 index.html.
            # path는 StaticFiles가 ../ 를 정규화한 값이라, /api 여부는 원래 요청 경로(scope)로 본다.
            raw = scope["path"]
            is_page = not (raw == "/api" or raw.startswith("/api/")) and "." not in raw.rsplit("/", 1)[-1]
            if e.status_code == 404 and is_page:
                return await super().get_response("index.html", scope)
            raise


if WEB_DIST.is_dir():  # 빌드 결과가 있으면 같이 서빙 (배포용). 개발 중에는 Vite 서버를 쓴다.
    app.mount("/", SpaFiles(directory=WEB_DIST, html=True), name="web")  # /api 라우트가 먼저 매칭된다
