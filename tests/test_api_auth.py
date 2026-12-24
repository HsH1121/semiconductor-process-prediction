"""로컬 API: 기업 인증 코드 + 아이디 + 비밀번호 로그인, 권한 계층(프로젝트 어드민 > 기업 어드민 > 사용자), 가입 승인, 기업별 run 제한."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api import manage, security

PW = "correct-horse-1"


def _run(root, run_id: str, company: str) -> None:
    d = root / run_id
    d.mkdir(parents=True)
    meta = {"run_id": run_id, "created_at": "2026-01-01T00:00:00+00:00", "model_version": f"{company}/x/1",
            "config": {"company": company, "process": "PVD"}, "targets": ["t1"],
            "valid_metrics": {"model": {"overall": {"mae": 1.0, "rmse": 2.0, "r2": 0.5}}}}
    (d / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "pre_report.md").write_text("보고서", encoding="utf-8")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("OSAF_AUTH_DB", str(tmp_path / "auth.sqlite"))
    monkeypatch.setenv("OSAF_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("OSAF_AUDIT_LOG", str(tmp_path / "audit.log"))   # 테스트가 저장소 data/에 쓰지 않게
    monkeypatch.setenv("OSAF_DELETE_WAIT_HOURS", "0")                    # 대기 시간은 해당 테스트에서만 켠다
    monkeypatch.setenv("OSAF_FILES_DIR", str(tmp_path / "files"))        # 기업 삭제가 실제 파일을 지우지 않게
    for rid, co in [("company_a-1", "company_a"), ("company_a_rho-1", "company_a_rho"), ("company_b-1", "company_b")]:
        _run(tmp_path / "runs", rid, co)
    code_a, code_b = manage.add_company("company_a", "A사"), manage.add_company("company_b", "B사")
    manage.add_user(None, "root", PW, "super")
    manage.add_user("company_a", "alice", PW, "admin")
    manage.add_user("company_b", "bob", PW, "admin")
    from api import main
    main.limiter = security.LoginLimiter()
    main.check_limiter = security.LoginLimiter(max_fails=30, window_sec=300)
    return SimpleNamespace(client=lambda: TestClient(main.app), a=code_a, b=code_b)


def login(c, code, user, pw=PW):
    return c.post("/api/auth/login", json={"company_code": code, "username": user, "password": pw})


def signup(c, code, user, pw=PW):
    return c.post("/api/auth/signup", json={"company_code": code, "username": user, "password": pw})


def user_id(c_admin, name):
    return next(u["id"] for u in c_admin.get("/api/admin/users").json() if u["username"] == name)


def test_login_ok_and_me(env):
    c = env.client()
    r = login(c, env.a.lower(), "alice")  # 코드는 대소문자 무관
    assert r.status_code == 200 and r.json()["company_slug"] == "company_a" and r.json()["role"] == "admin"
    assert "httponly" in r.headers["set-cookie"].lower()
    assert c.get("/api/auth/me").json()["username"] == "alice"


@pytest.mark.parametrize("code_attr,user,pw", [
    ("a", "alice", "wrong-password-1"),  # 비밀번호 오류
    ("a", "nobody", PW),                 # 없는 아이디
    ("b", "alice", PW),                  # 다른 기업 코드 + 우리 기업 계정
    (None, "alice", PW),                 # 없는 코드
])
def test_login_fail_is_uniform(env, code_attr, user, pw):
    c = env.client()
    r = login(c, getattr(env, code_attr) if code_attr else "AAAA-AAAA-AAAA", user, pw)
    assert r.status_code == 401 and r.json()["detail"] == "인증 정보가 올바르지 않습니다."
    assert c.get("/api/auth/me").status_code == 401


def test_signup_pending_then_approved(env):
    admin, user = env.client(), env.client()
    login(admin, env.a, "alice")
    r = signup(user, env.a, "mike")
    assert r.status_code == 202
    # 승인 전: 비밀번호가 맞으면 대기 중임을 알리고, 틀리면 일반 오류
    assert login(user, env.a, "mike").status_code == 403
    assert login(user, env.a, "mike", "wrong-password-1").status_code == 401
    assert user.get("/api/auth/me").status_code == 401
    pending = [u for u in admin.get("/api/admin/users").json() if u["status"] == "pending"]
    assert [u["username"] for u in pending] == ["mike"] and pending[0]["role"] == "member"
    assert admin.post(f"/api/admin/users/{pending[0]['id']}/status", json={"status": "active"}).status_code == 200
    assert login(user, env.a, "mike").status_code == 200
    assert len(user.get("/api/runs").json()) == 2


def test_signup_invalid_code_looks_same_and_creates_nothing(env):
    c = env.client()
    ok = signup(c, env.a, "mike").json()
    bad = signup(c, "AAAA-AAAA-AAAA", "zed").json()
    assert ok == bad
    admin = env.client(); login(admin, env.a, "alice")
    assert {u["username"] for u in admin.get("/api/admin/users").json()} == {"alice", "mike"}


def test_signup_cannot_choose_role(env):
    r = env.client().post("/api/auth/signup", json={"company_code": env.a, "username": "evil", "password": PW,
                                                    "role": "admin"})
    assert r.status_code == 422


def test_signup_duplicate_username_same_response(env):
    assert signup(env.client(), env.a, "alice").status_code == 202  # 기존 admin 아이디여도 같은 응답
    admin = env.client(); login(admin, env.a, "alice")
    assert [u["role"] for u in admin.get("/api/admin/users").json()] == ["admin"]  # 덮어쓰지 않음


def test_member_cannot_use_admin_endpoints(env):
    admin, member = env.client(), env.client()
    login(admin, env.a, "alice"); signup(member, env.a, "mike")
    admin.post(f"/api/admin/users/{user_id(admin, 'mike')}/status", json={"status": "active"})
    login(member, env.a, "mike")
    assert member.get("/api/admin/users").status_code == 403
    assert member.post("/api/admin/users/1/status", json={"status": "active"}).status_code == 403
    assert member.get("/api/super/companies").status_code == 403


def test_admin_scope_is_own_company_members_only(env):
    a, b = env.client(), env.client()
    login(a, env.a, "alice"); login(b, env.b, "bob"); signup(env.client(), env.b, "zoe")
    zoe = user_id(b, "zoe")
    assert a.post(f"/api/admin/users/{zoe}/status", json={"status": "active"}).status_code == 404  # 타 기업
    assert a.post(f"/api/admin/users/{user_id(a, 'alice')}/status", json={"status": "disabled"}).status_code == 404  # admin 자신
    assert {u["username"] for u in a.get("/api/admin/users").json()} == {"alice"}


def test_disabled_user_session_stops_working(env):
    admin, member = env.client(), env.client()
    login(admin, env.a, "alice"); signup(member, env.a, "mike")
    mid = user_id(admin, "mike")
    admin.post(f"/api/admin/users/{mid}/status", json={"status": "active"})
    login(member, env.a, "mike")
    assert member.get("/api/auth/me").status_code == 200
    admin.post(f"/api/admin/users/{mid}/status", json={"status": "disabled"})
    assert member.get("/api/auth/me").status_code == 401
    assert login(env.client(), env.a, "mike").status_code == 403


def super_client(env):
    s = env.client()
    assert login(s, "admin", "root").status_code == 200  # 기업 코드 admin = 프로젝트 어드민
    return s


def new_company(s, slug="company_c", code="ABCD-EFGH-JKLM", admin="carol", pw="initial-pass-9", name=None):
    body = {"name": name or f"기업 {slug or 'auto'}", "company_code": code, "admin_username": admin, "admin_password": pw}
    if slug is not None:
        body["slug"] = slug
    return s.post("/api/super/companies", json=body)


def test_super_login_wrong_password(env):
    assert login(env.client(), "admin", "root", "wrong-password-1").status_code == 401


def test_super_creates_company_with_admin_in_one_step(env):
    s = super_client(env)
    r = new_company(s)
    assert r.status_code == 201 and "initial-pass-9" not in r.text and "ABCD" not in r.text  # 비밀값은 되돌려주지 않는다
    assert new_company(s).status_code == 409                                   # 같은 식별자·코드
    assert new_company(s, slug="company_d", code="abcd-efgh-jklm").status_code == 409  # 같은 코드(대소문자 무관)
    assert new_company(s, slug="company_e", code="abcd").status_code == 422
    assert new_company(s, slug="company_f", code="ABCD EFGH 123!").status_code == 422
    assert new_company(s, slug="company_g", code="QRST-UVWX-2345", pw="short").status_code == 422
    assert login(env.client(), "abcd-efgh-jklm", "carol", "initial-pass-9").status_code == 200  # 코드는 대소문자 무관
    assert {c["slug"] for c in s.get("/api/super/companies").json()} == {"company_a", "company_b", "company_c"}


def test_failed_company_creation_leaves_nothing_behind(env):
    s = super_client(env)
    assert new_company(s, slug="company_c", code="ABCD-EFGH-JKLM").status_code == 201
    assert new_company(s, slug="company_h", code="WXYZ-2345-6789", admin="carol").status_code == 201  # 다른 기업의 같은 아이디는 가능
    assert new_company(s, slug="company_c", code="NEWC-ODE2-3456").status_code == 409  # 식별자 중복
    assert login(env.client(), "NEWC-ODE2-3456", "carol", "initial-pass-9").status_code == 401  # 코드도 남지 않음


def test_super_generate_random_values(env):
    s = super_client(env)
    a, b = s.post("/api/super/generate").json(), s.post("/api/super/generate").json()
    assert a != b and a["company_code"] != b["company_code"] and a["password"] != b["password"]
    assert len(a["password"]) >= 16 and len(a["company_code"]) == 5 and "-" not in a["company_code"]
    assert s.post("/api/super/generate").headers["cache-control"] == "no-store"
    assert new_company(s, code=a["company_code"], pw=a["password"]).status_code == 201  # 생성값을 그대로 쓸 수 있다
    a_ = env.client(); login(a_, env.a, "alice")
    assert a_.post("/api/super/generate").status_code == 403


def test_company_admin_must_change_password_on_first_login(env):
    s = super_client(env)
    new_company(s)
    c = env.client()
    r = login(c, "ABCD-EFGH-JKLM", "carol", "initial-pass-9")
    assert r.status_code == 200 and r.json()["must_change_password"] is True
    assert c.get("/api/auth/me").json()["must_change_password"] is True
    # 변경 전에는 다른 기능을 쓸 수 없다
    assert c.get("/api/runs").status_code == 403 and c.get("/api/admin/users").status_code == 403
    chpw = lambda **kw: c.post("/api/auth/change-password", json=kw)  # noqa: E731
    assert chpw(current_password="wrong-password-1", new_password="brand-new-pass-1").status_code == 400
    assert chpw(current_password="initial-pass-9", new_password="initial-pass-9").status_code == 400
    assert chpw(current_password="initial-pass-9", new_password="short").status_code == 422
    r = chpw(current_password="initial-pass-9", new_password="brand-new-pass-1", new_username="carol.kim")
    assert r.status_code == 200 and r.json()["username"] == "carol.kim" and r.json()["must_change_password"] is False
    assert c.get("/api/admin/users").status_code == 200 and c.get("/api/runs").status_code == 200
    # 이후에는 새 아이디·비밀번호만 통한다
    assert login(env.client(), "ABCD-EFGH-JKLM", "carol", "initial-pass-9").status_code == 401
    assert login(env.client(), "ABCD-EFGH-JKLM", "carol.kim", "initial-pass-9").status_code == 401
    assert login(env.client(), "ABCD-EFGH-JKLM", "carol.kim", "brand-new-pass-1").json()["must_change_password"] is False
    # 아이디 변경은 첫 로그인에서만
    assert chpw(current_password="brand-new-pass-1", new_password="another-pass-22",
                new_username="other").status_code == 400
    assert chpw(current_password="brand-new-pass-1", new_password="another-pass-22").status_code == 200


def test_change_password_username_conflict_and_login_required(env):
    s = super_client(env)
    new_company(s)
    s.post("/api/super/companies/company_c/admins", json={"username": "dave", "password": "initial-pass-9"})
    c = env.client(); login(c, "ABCD-EFGH-JKLM", "dave", "initial-pass-9")
    assert c.post("/api/auth/change-password", json={"current_password": "initial-pass-9", "new_password": "brand-new-pass-1",
                                                     "new_username": "carol"}).status_code == 409
    assert env.client().post("/api/auth/change-password", json={"current_password": "x", "new_password": "y" * 12}).status_code == 401


def test_super_admin_extra_admin_endpoint(env):
    s = super_client(env)
    new_company(s)
    assert s.post("/api/super/companies/company_c/admins", json={"username": "dave", "password": PW}).status_code == 201
    assert s.post("/api/super/companies/company_c/admins", json={"username": "dave", "password": PW}).status_code == 409
    assert s.post("/api/super/companies/nope/admins", json={"username": "erin", "password": PW}).status_code == 404
    assert login(env.client(), "ABCD-EFGH-JKLM", "dave").json()["must_change_password"] is True


def test_seed_admin_admin_forces_password_change(env):
    from api import main
    s = TestClient(main.app)
    assert manage.seed_super() is False  # 프로젝트 어드민(root)이 이미 있으면 만들지 않는다
    with main.db.connect() as conn:
        conn.execute("DELETE FROM users WHERE role = 'super'")
    assert manage.seed_super() is True and manage.seed_super() is False
    r = login(s, "admin", "admin", "admin")
    assert r.status_code == 200 and r.json()["must_change_password"] is True
    assert s.get("/api/super/companies").status_code == 403  # 바꾸기 전에는 아무것도 못 한다
    assert s.post("/api/auth/change-password", json={"current_password": "admin", "new_password": "admin"}).status_code == 422
    assert s.post("/api/auth/change-password", json={"current_password": "admin",
                                                     "new_password": "S3cure-pass-xyz"}).status_code == 200
    assert s.get("/api/super/companies").status_code == 200
    assert login(env.client(), "admin", "admin", "admin").status_code == 401


def test_super_cannot_see_company_data_and_company_users_cannot_super(env):
    s = env.client()
    login(s, "admin", "root")
    assert s.get("/api/runs").status_code == 403 and s.get("/api/admin/users").status_code == 403
    a = env.client(); login(a, env.a, "alice")
    assert a.post("/api/super/companies", json={"slug": "company_x", "name": "X"}).status_code == 403
    # 기업 로그인 화면으로는 프로젝트 어드민으로 들어올 수 없다
    assert login(env.client(), env.a, "root").status_code == 401


def test_requires_login(env):
    c = env.client()
    assert c.get("/api/runs").status_code == 401 and c.get("/api/admin/users").status_code == 401


def test_runs_scoped_to_company(env):
    c = env.client(); login(c, env.a, "alice")
    assert {r["run_id"] for r in c.get("/api/runs").json()} == {"company_a-1", "company_a_rho-1"}
    assert c.get("/api/runs/company_a-1").json()["pre_report"] == "보고서"
    assert c.get("/api/runs/company_b-1").status_code == 404  # 타 기업은 존재 여부도 숨긴다
    assert c.get("/api/runs/..%2F..%2Fetc").status_code == 404


def test_run_list_fields_follow_each_run_metadata(env, tmp_path):
    f = tmp_path / "runs" / "company_a-1" / "metadata.json"
    meta = json.loads(f.read_text(encoding="utf-8"))
    meta["profile"] = {"input_columns": 7, "categorical_inputs": ["equipment"]}
    meta["split"] = {"group_column": "lot", "cv": {"group_rmse": {"model": {"mean": 0.2}}}}
    meta["valid_metrics"] = {"model": {"overall": {"f1": 0.0}}, "mean": {"overall": {"rmse": 3.0}},
                             "other": {"overall": {"rmse": 1.5}}}
    f.write_text(json.dumps(meta), encoding="utf-8")
    c = env.client(); login(c, env.a, "alice")
    rows = {r["run_id"]: {x["label"]: x["value"] for x in r["fields"]} for r in c.get("/api/runs").json()}
    assert rows["company_a-1"] == {"공정": "PVD", "타깃 수": 1, "입력 수": 7, "범주 인자": "equipment",
                                   "f1": 0.0, "lot RMSE 평균": 0.2, "기준선 최저 RMSE": 1.5}
    assert rows["company_a_rho-1"] == {"공정": "PVD", "타깃 수": 1, "MAE": 1.0, "RMSE": 2.0, "R²": 0.5}


def test_run_detail_includes_wafer_maps(env, tmp_path):
    (tmp_path / "runs" / "company_a-1" / "wafer_map_pre.svg").write_text("<svg/>", encoding="utf-8")
    c = env.client(); login(c, env.a, "alice")
    d = c.get("/api/runs/company_a-1").json()
    assert d["wafer_maps"] == {"wafer_map_pre.svg": "<svg/>"} and d["post_report"] is None


def test_rate_limit(env):
    c = env.client()
    for _ in range(5):
        assert login(c, env.a, "alice", "wrong-password-1").status_code == 401
    assert login(c, env.a, "alice").status_code == 429


def test_logout(env):
    c = env.client(); login(c, env.a, "alice")
    assert c.post("/api/auth/logout").status_code == 204
    assert c.get("/api/auth/me").status_code == 401


def test_password_policy(env):
    with pytest.raises(ValueError):
        manage.add_user("company_a", "eve", "short")
    assert signup(env.client(), env.a, "eve", "short").status_code == 422


def test_company_code_ignores_case_dash_and_space(env):
    s = super_client(env)
    assert new_company(s, code="ABCD-1234").status_code == 201
    for typed in ["ABCD-1234", "abcd1234", "abcd 1234", " ABCD-1234 "]:
        assert login(env.client(), typed, "carol", "initial-pass-9").status_code == 200, typed
    assert signup(env.client(), "abcd1234", "newbie").status_code == 202
    assert new_company(s, slug="company_k", code="ab-cd-12-34").status_code == 409  # 같은 코드


def test_five_char_codes_are_allowed_but_not_shorter(env):
    s = super_client(env)
    assert new_company(s, code="ABC1").status_code == 422           # 4자
    assert new_company(s, code="ABC12").status_code == 201          # 5자


def test_slug_is_generated_from_company_name(env):
    import re
    s = super_client(env)
    r = new_company(s, slug=None, name="한화 시스템", code="HHS12")
    slug = r.json()["slug"]
    assert r.status_code == 201 and re.fullmatch(r"c[0-9a-f]{8}", slug)
    assert slug in {c["slug"] for c in s.get("/api/super/companies").json()}
    other = new_company(s, slug=None, name="다른 회사", code="OTH12").json()["slug"]
    assert other != slug
    assert login(env.client(), "hhs12", "carol", "initial-pass-9").json()["company_slug"] == slug
    # 같은 이름이면 같은 해시이므로 이름 중복으로 막힌다
    assert new_company(s, slug=None, name="한화  시스템", code="NEW12").status_code == 409


def test_explicit_slug_still_works_and_must_be_valid(env):
    s = super_client(env)
    r = new_company(s, slug="company_x", name="X사", code="XXX12")
    assert r.status_code == 201 and r.json()["slug"] == "company_x"
    assert new_company(s, slug="company_x", name="Y사", code="YYY12").status_code == 409
    assert new_company(s, slug="Bad Slug", name="Z사", code="ZZZ12").status_code == 422


def test_company_name_duplicate_is_case_and_space_insensitive(env):
    s = super_client(env)
    assert new_company(s, slug=None, name="Acme  Co", code="ACM12").status_code == 201
    r = new_company(s, slug=None, name="acme co", code="ACN12")
    assert r.status_code == 409 and "기업명" in r.json()["detail"]
    assert new_company(s, slug="company_q", name="A사", code="QQQ12").status_code == 409  # 기존 기업명


def test_check_company_name_endpoint(env):
    s = super_client(env)
    assert s.get("/api/super/check-company", params={"name": "새 회사"}).json() == {"available": True}
    assert s.get("/api/super/check-company", params={"name": " a사 "}).json() == {"available": False}  # 기존 'A사'
    assert env.client().get("/api/super/check-company", params={"name": "x"}).status_code == 401
    a = env.client(); login(a, env.a, "alice")
    assert a.get("/api/super/check-company", params={"name": "x"}).status_code == 403


def test_check_username_endpoint(env):
    c = env.client()
    check = lambda code, user: c.post("/api/auth/check-username",  # noqa: E731
                                      json={"company_code": code, "username": user}).json()["available"]
    assert check(env.a, "alice") is False            # 이미 있는 아이디
    assert check(env.a, "ALICE") is False            # 대소문자 무시
    assert check(env.a, "newperson") is True
    assert check(env.b, "alice") is True             # 다른 기업의 아이디는 별개
    assert check("ZZZZZ", "alice") is True           # 틀린 코드: 코드가 맞는지 알 수 없게 '사용 가능'
    admin = env.client(); login(admin, env.a, "alice")
    assert len(admin.get("/api/admin/users").json()) == 1  # 확인만으로 계정이 생기지 않는다


def test_check_username_is_rate_limited(env):
    from api import main
    main.check_limiter = security.LoginLimiter(max_fails=3, window_sec=300)
    c = env.client()
    for _ in range(3):
        assert c.post("/api/auth/check-username", json={"company_code": env.a, "username": "x1"}).status_code == 200
    assert c.post("/api/auth/check-username", json={"company_code": env.a, "username": "x1"}).status_code == 429


def _first_login_done(env, code, user="carol", pw="initial-pass-9"):
    c = env.client()
    login(c, code, user, pw)
    assert c.post("/api/auth/change-password", json={"current_password": pw, "new_password": "brand-new-pass-1"}).status_code == 200
    return c


def test_runs_belong_to_company_by_identifier_hash(env, tmp_path):
    """실행 결과의 소속은 run 설정의 company 값 = 기업 식별자(해시) 또는 식별자_*."""
    s = super_client(env)
    slug = new_company(s, slug=None, name="한화 시스템", code="HHS12").json()["slug"]
    root = tmp_path / "runs"
    _run(root, f"{slug}-1", slug)
    _run(root, f"{slug}_rho-1", f"{slug}_rho")
    c = _first_login_done(env, "HHS12")
    assert {r["run_id"] for r in c.get("/api/runs").json()} == {f"{slug}-1", f"{slug}_rho-1"}
    assert c.get("/api/runs/company_a-1").status_code == 404           # 다른 기업의 결과
    a = env.client(); login(a, env.a, "alice")
    assert a.get(f"/api/runs/{slug}-1").status_code == 404             # 이 기업 결과는 다른 기업이 못 본다
    # 식별자가 접두어로만 같은 다른 이름은 내 것이 아니다 (c12345678 vs c12345678x)
    _run(root, "other-1", f"{slug}x")
    assert "other-1" not in {r["run_id"] for r in c.get("/api/runs").json()}


def test_run_linking_endpoints_are_gone(env):
    s = super_client(env)
    assert s.get("/api/super/run-companies").status_code == 404
    assert s.put("/api/super/companies/company_a/runs", json={"run_companies": []}).status_code in (404, 405)
    r = s.post("/api/super/companies", json={"name": "X", "company_code": "XXX12", "admin_username": "xx1",
                                             "admin_password": "initial-pass-9", "run_companies": ["company_a"]})
    assert r.status_code == 422                                          # 모르는 필드는 거부


def test_admin_code_logs_in_project_admin_on_the_normal_login(env):
    for typed in ["admin", "ADMIN", " Admin "]:
        r = login(env.client(), typed, "root")
        assert r.status_code == 200 and r.json()["role"] == "super" and r.json()["company_id"] is None, typed
    # 같은 화면에서 틀리면 일반 로그인과 같은 메시지
    r = login(env.client(), "admin", "root", "wrong-password-1")
    assert r.status_code == 401 and r.json()["detail"] == "인증 정보가 올바르지 않습니다."
    assert login(env.client(), "admin", "nobody").status_code == 401


def test_admin_code_does_not_open_company_accounts_or_vice_versa(env):
    assert login(env.client(), "admin", "alice").status_code == 401        # 기업 어드민은 admin 코드로 못 들어간다
    assert login(env.client(), env.a, "root").status_code == 401           # 프로젝트 어드민은 기업 코드로 못 들어간다
    assert login(env.client(), "admin-", "root").status_code == 200        # 하이픈 무시 규칙은 그대로


def test_admin_code_is_reserved_and_signup_cannot_create_super(env):
    s = super_client(env)
    assert new_company(s, slug=None, name="가짜 기업", code="admin").status_code == 422
    assert new_company(s, slug=None, name="가짜 기업2", code="A-DMIN").status_code == 422
    assert signup(env.client(), "admin", "hacker").status_code == 202       # 응답은 같지만
    assert login(env.client(), "admin", "hacker").status_code == 401        # 계정은 만들어지지 않는다
    assert env.client().post("/api/auth/check-username", json={"company_code": "admin", "username": "root"}).json()["available"] is True
    assert env.client().post("/api/auth/super-login", json={"username": "root", "password": PW}).status_code in (404, 405)


def test_admin_code_login_is_rate_limited(env):
    c = env.client()
    for _ in range(5):
        assert login(c, "admin", "root", "wrong-password-1").status_code == 401
    assert login(c, "admin", "root").status_code == 429


def test_super_sees_company_codes_but_company_users_do_not(env):
    s = super_client(env)
    new_company(s, code="ABCD-EFGH-JKLM")
    rows = {c["slug"]: c for c in s.get("/api/super/companies").json()}
    assert rows["company_c"]["code"] == "ABCDEFGHJKLM"                       # 정규화된 원문
    assert rows["company_a"]["code"] == security.normalize_code(env.a)       # manage로 만든 기업도
    a = env.client(); login(a, env.a, "alice")
    assert a.get("/api/super/companies").status_code == 403
    assert env.a not in a.get("/api/admin/users").text and env.a not in a.get("/api/auth/me").text


def test_reissue_code_replaces_old_code(env):
    new = manage.reissue_code("company_a")
    assert len(new) == 5 and new != env.a
    assert login(env.client(), env.a, "alice").status_code == 401            # 이전 코드는 막힌다
    assert login(env.client(), new, "alice").status_code == 200
    rows = {c["slug"]: c for c in super_client(env).get("/api/super/companies").json()}
    assert rows["company_a"]["code"] == new                                   # 목록에도 새 코드가 보인다
    with __import__("pytest").raises(ValueError):
        manage.reissue_code("nope")


def test_company_without_code_cannot_exist(env):
    import sqlite3
    from api import main
    with main.db.connect() as conn, __import__("pytest").raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO companies (slug, name) VALUES ('nocode', '코드 없음')")



SUSPEND = "/api/super/companies/company_a/suspend"


def _audit(tmp_path):
    f = tmp_path / "audit.log"
    return [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


def test_suspend_blocks_login_and_sessions_then_restore(env):
    s = super_client(env)
    a = env.client(); login(a, env.a, "alice")
    assert a.get("/api/runs").status_code == 200
    assert s.post(SUSPEND, json={"name": "A사", "password": PW}).status_code == 200
    assert a.get("/api/auth/me").status_code == 401                         # 이미 열린 세션도 바로 차단
    assert login(env.client(), env.a, "alice").status_code == 401           # 로그인 불가 (이유는 알려 주지 않는다)
    assert signup(env.client(), env.a, "newbie").status_code == 202         # 응답은 같지만 계정은 만들어지지 않는다
    rows = {c["slug"]: c for c in s.get("/api/super/companies").json()}
    assert rows["company_a"]["is_active"] == 0 and rows["company_a"]["suspended_at"]
    assert s.post(SUSPEND, json={"name": "A사", "password": PW}).status_code == 409   # 이미 정지됨
    assert s.post("/api/super/companies/company_a/restore", json={"password": "wrong-password-1"}).status_code == 400
    assert s.post("/api/super/companies/company_a/restore", json={"password": PW}).status_code == 200
    assert login(a, env.a, "alice").status_code == 200
    assert [u["username"] for u in a.get("/api/admin/users").json()] == ["alice"]      # 정지 중 가입 신청은 없었다
    assert {c["slug"]: c for c in s.get("/api/super/companies").json()}["company_a"]["suspended_at"] is None
    assert s.post("/api/super/companies/company_a/restore", json={"password": PW}).status_code == 409  # 정지 상태가 아님


def test_dangerous_actions_need_exact_name_password_and_super(env):
    s = super_client(env)
    assert s.post(SUSPEND, json={"name": "a사", "password": PW}).status_code == 400            # 이름은 정확히
    assert s.post(SUSPEND, json={"name": "A사", "password": "wrong-password-1"}).status_code == 400
    assert s.post("/api/super/companies/nope/suspend", json={"name": "x", "password": PW}).status_code == 404
    assert s.post(SUSPEND, json={"name": "A사"}).status_code == 422                            # 비밀번호 없음
    assert s.post(SUSPEND, json={"name": "A사", "password": PW, "extra": 1}).status_code == 422
    a = env.client(); login(a, env.a, "alice")
    assert a.post(SUSPEND, json={"name": "A사", "password": PW}).status_code == 403            # 기업 어드민은 못 한다
    assert env.client().post(SUSPEND, json={"name": "A사", "password": PW}).status_code == 401
    assert a.get("/api/runs").status_code == 200                                                # 아무것도 정지되지 않았다
    for _ in range(4):
        assert s.post(SUSPEND, json={"name": "A사", "password": "wrong-password-1"}).status_code == 400
    assert s.post(SUSPEND, json={"name": "A사", "password": PW}).status_code == 429             # 5회 실패 후 차단


def test_delete_requires_suspension_waiting_time_name_and_password(env, monkeypatch, tmp_path):
    s = super_client(env)
    DELETE = "/api/super/companies/company_a/delete"
    ok = {"name": "A사", "password": PW}
    r = s.post(DELETE, json=ok)
    assert r.status_code == 409 and "정지" in r.json()["detail"]                    # 정지 전에는 삭제 불가
    monkeypatch.setenv("OSAF_DELETE_WAIT_HOURS", "24")
    s.post(SUSPEND, json=ok)
    row = {c["slug"]: c for c in s.get("/api/super/companies").json()}["company_a"]
    assert row["delete_available_at"] and row["delete_available_at"] > row["suspended_at"]
    r = s.post(DELETE, json=ok)
    assert r.status_code == 409 and "24시간" in r.json()["detail"]                   # 대기 시간 미경과
    monkeypatch.setenv("OSAF_DELETE_WAIT_HOURS", "0")
    assert s.post(DELETE, json={"name": "A", "password": PW}).status_code == 400    # 이름 불일치
    assert s.post(DELETE, json={"name": "A사", "password": "wrong-password-1"}).status_code == 400
    assert "company_a" in {c["slug"] for c in s.get("/api/super/companies").json()}  # 아직 남아 있다
    r = s.post(DELETE, json=ok)
    assert r.status_code == 200 and r.json()["users_deleted"] == 1
    assert "company_a" not in {c["slug"] for c in s.get("/api/super/companies").json()}
    assert login(env.client(), env.a, "alice").status_code == 401
    assert s.post(DELETE, json=ok).status_code == 404
    # 같은 이름·식별자는 다시 못 쓴다 (예전 실행 결과가 새 기업에 보이는 것을 막는다)
    r = new_company(s, slug=None, name="A사", code="NEW12")
    assert r.status_code == 409 and "삭제된" in r.json()["detail"]
    r = new_company(s, slug="company_a", name="다른 이름", code="NEW13")
    assert r.status_code == 409 and "삭제된" in r.json()["detail"]
    assert new_company(s, slug=None, name="전혀 다른 기업", code="NEW14").status_code == 201


def test_actions_are_audited_without_secrets(env, tmp_path):
    s = super_client(env)
    s.post(SUSPEND, json={"name": "A사", "password": PW})
    s.post("/api/super/companies/company_a/restore", json={"password": PW})
    new = s.post("/api/super/companies/company_a/reissue-code", json={"password": PW}).json()["code"]
    s.post(SUSPEND, json={"name": "A사", "password": PW})
    s.post("/api/super/companies/company_a/delete", json={"name": "A사", "password": PW})
    log = _audit(tmp_path)
    assert [e["action"] for e in log] == ["company.suspend", "company.restore", "company.reissue_code",
                                          "company.suspend", "company.delete"]
    assert all(e["actor"] == "root" and e["slug"] == "company_a" and e["ts"] for e in log)
    text = (tmp_path / "audit.log").read_text(encoding="utf-8")
    assert PW not in text and new not in text and env.a not in text                 # 비밀번호·코드는 기록하지 않는다
    s.post(SUSPEND, json={"name": "A사", "password": "wrong-password-1"})            # 실패한 시도는 기록되지 않는다
    assert len(_audit(tmp_path)) == 5


def test_reissue_code_endpoint(env):
    s = super_client(env)
    url = "/api/super/companies/company_a/reissue-code"
    assert s.post(url, json={"password": "wrong-password-1"}).status_code == 400
    assert login(env.client(), env.a, "alice").status_code == 200                   # 틀리면 그대로
    new = s.post(url, json={"password": PW}).json()["code"]
    assert len(new) == 5 and new != env.a
    assert login(env.client(), env.a, "alice").status_code == 401 and login(env.client(), new, "alice").status_code == 200
    assert {c["slug"]: c for c in s.get("/api/super/companies").json()}["company_a"]["code"] == new
    a = env.client(); login(a, new, "alice")
    assert a.post(url, json={"password": PW}).status_code == 403


def test_company_registration_time_is_recorded_and_listed(env):
    s = super_client(env)
    assert new_company(s, slug=None, name="시각 확인 기업", code="TIME1").status_code == 201
    rows = {c["name"]: c for c in s.get("/api/super/companies").json()}
    made = rows["시각 확인 기업"]["created_at"]
    assert made and made.endswith("+00:00") and "T" in made                         # 시간대를 포함한 ISO
    from datetime import datetime, timezone
    assert abs((datetime.now(timezone.utc) - datetime.fromisoformat(made)).total_seconds()) < 60
    assert rows["A사"]["created_at"]                                               # 다른 경로(manage.add_company)로 만든 기업도 기록된다


def test_suspend_reason_is_stored_listed_audited_and_cleared_on_restore(env, tmp_path):
    s = super_client(env)
    row = lambda: {c["slug"]: c for c in s.get("/api/super/companies").json()}["company_a"]  # noqa: E731
    assert row()["suspend_reason"] is None                                           # 정지 전에는 없음
    r = s.post(SUSPEND, json={"name": "A사", "password": PW, "reason": "  계약   종료 "})
    assert r.status_code == 200 and r.json()["reason"] == "계약 종료"                  # 공백 정리
    assert row()["suspend_reason"] == "계약 종료"
    assert _audit(tmp_path)[-1]["reason"] == "계약 종료"
    s.post("/api/super/companies/company_a/restore", json={"password": PW})
    assert row()["suspend_reason"] is None                                           # 복구하면 지워진다


def test_suspend_without_reason_is_recorded_as_no_reason(env):
    s = super_client(env)
    for body in ({}, {"reason": ""}, {"reason": "   "}, {"reason": None}):
        assert s.post(SUSPEND, json={"name": "A사", "password": PW, **body}).json()["reason"] == "사유 없음"
        s.post("/api/super/companies/company_a/restore", json={"password": PW})
    assert s.post(SUSPEND, json={"name": "A사", "password": PW, "reason": "x" * 201}).status_code == 422
    r = s.post(SUSPEND, json={"name": "A사", "password": PW, "reason": "가" * 11})
    assert r.status_code == 422 and "10자" in r.json()["detail"]                       # 10자 초과는 거절(잘라 저장하지 않는다)
    assert {c["slug"]: c for c in s.get("/api/super/companies").json()}["company_a"]["is_active"] == 1   # 정지되지 않았다
    ok = s.post(SUSPEND, json={"name": "A사", "password": PW, "reason": "가" * 10})
    assert ok.status_code == 200 and ok.json()["reason"] == "가" * 10                  # 10자는 된다
    s.post("/api/super/companies/company_a/restore", json={"password": PW})
    spaced = s.post(SUSPEND, json={"name": "A사", "password": PW, "reason": "  계약     종료   "})
    assert spaced.json()["reason"] == "계약 종료"                                       # 길이는 공백 정리 후 기준


def test_run_list_target_label(env, tmp_path):
    from api import main
    assert main._target_label("c8cbad07f_rho") == "비저항"      # ui/labels.yaml
    c = env.client(); login(c, env.a, "alice")
    assert {r["target"] for r in c.get("/api/runs").json()} == {"company_a", "company_a_rho"}  # 이름이 없으면 그대로


def test_create_pre_report_from_user_input(env, tmp_path):
    """입력값 -> 저장된 모델 예측 -> 새 사전 보고서. 실측 데이터는 바뀌지 않는다."""
    from tests.conftest import base_config, make_toy, write_cfg
    from osaf.experiment import run

    df = make_toy()
    data = tmp_path / "toy.csv"
    df.to_csv(data, index=False)
    base = run(write_cfg(tmp_path, base_config(data, company="company_a")), tmp_path / "runs")
    before = data.read_bytes()

    c = env.client(); login(c, env.a, "alice")
    url = f"/api/runs/{base.name}"
    spec = c.get(f"{url}/input-spec").json()
    assert spec["id_column"] == "wid" and "METRO_AVG" not in spec["inputs"] and "T1" not in spec["inputs"]
    rows = df.head(2)[["wid", *spec["inputs"]]].assign(wid=["N1", "N2"])
    rows.loc[rows.index[1], "S0"] = 999.0  # 학습 범위 밖
    r = c.post(f"{url}/predictions", json={"csv": rows.to_csv(index=False)})
    assert r.status_code == 201, r.text
    new = c.get(f"/api/runs/{r.json()['run_id']}").json()
    assert "예측 웨이퍼 수: 2" in new["pre_report"] and "N2" in new["pre_report"]
    assert new["post_report"] is None and new["can_predict"] is False
    assert "데이터 출처: 웹에서 사용자가 입력한 값 (모델 학습 데이터: 합성 데이터 기준)" in new["pre_report"]
    assert "학습 데이터 파일 MD5" in new["pre_report"]
    assert data.read_bytes() == before

    got = c.get(f"/api/runs/{r.json()['run_id']}/predictions.csv")
    lines = got.content.decode("utf-8-sig").splitlines()
    assert got.status_code == 200 and "attachment" in got.headers["content-disposition"]
    assert len(lines) == 3 and "is_prediction" in lines[0] and "predictor" not in lines[0].split(",")

    send = lambda frame: c.post(f"{url}/predictions", json={"csv": frame.to_csv(index=False)})  # noqa: E731
    assert "없는 컬럼" in send(rows.drop(columns=["S0"])).json()["detail"]
    assert send(rows.assign(S0="abc")).status_code == 422
    assert send(rows.assign(wid="N1")).status_code == 422
    assert send(rows.assign(is_prediction=True)).status_code == 422
    assert c.get(f"/api/runs/{r.json()['run_id']}/input-spec").status_code == 404  # 입력 보고서는 모델이 아니다
    b = env.client(); login(b, env.b, "bob")
    assert b.get(f"{url}/input-spec").status_code == 404
    assert b.post(f"{url}/predictions", json={"csv": rows.to_csv(index=False)}).status_code == 404
    assert b.get(f"/api/runs/{r.json()['run_id']}/predictions.csv").status_code == 404
    assert not list(tmp_path.glob(".predict-*"))
