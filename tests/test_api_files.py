"""기업 어드민의 데이터셋·데이터 설명 문서 보관함: 권한, 기업 분리, 파일 이름·형식·크기 검사."""
from __future__ import annotations

import pytest

from tests.test_api_auth import PW, env, login, signup, user_id  # noqa: F401  (env는 fixture)

BIN = {"Content-Type": "application/octet-stream"}


@pytest.fixture()
def admins(env, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("OSAF_FILES_DIR", str(tmp_path / "files"))
    a, b = env.client(), env.client()
    assert login(a, env.a, "alice").status_code == 200
    assert login(b, env.b, "bob").status_code == 200
    return env, a, b, tmp_path / "files"


def put(c, name, body=b"x,y\n1,2\n", kind="datasets", headers=BIN):
    return c.put(f"/api/admin/files/{kind}/{name}", content=body, headers=headers)


def names(c, kind="datasets"):
    return [f["name"] for f in c.get(f"/api/admin/files/{kind}").json()["files"]]


def test_upload_list_download_delete(admins):
    _, a, _, root = admins
    assert put(a, "공정 데이터.csv").status_code == 201
    assert put(a, "manual.pdf", b"%PDF", kind="docs").status_code == 201
    assert names(a) == ["공정 데이터.csv"] and names(a, "docs") == ["manual.pdf"]
    r = a.get("/api/admin/files/datasets/공정 데이터.csv")
    assert r.content == b"x,y\n1,2\n" and r.headers["content-disposition"].startswith("attachment")
    assert a.delete("/api/admin/files/datasets/공정 데이터.csv").status_code == 204
    assert names(a) == [] and not list((root / "company_a" / "datasets").iterdir())


def test_company_isolation(admins):
    _, a, b, _ = admins
    put(a, "secret.csv")
    assert names(b) == []
    assert b.get("/api/admin/files/datasets/secret.csv").status_code == 404
    assert b.delete("/api/admin/files/datasets/secret.csv").status_code == 404
    assert names(a) == ["secret.csv"]


def test_only_company_admin(admins):
    env, a, _, _ = admins
    member, root, anon = env.client(), env.client(), env.client()
    signup(member, env.a, "mike")
    a.post(f"/api/admin/users/{user_id(a, 'mike')}/status", json={"status": "active"})
    login(member, env.a, "mike")
    login(root, "admin", "root")
    for c, code in [(member, 403), (root, 403), (anon, 401)]:
        assert c.get("/api/admin/files/datasets").status_code == code
        assert put(c, "a.csv").status_code == code


def test_no_overwrite(admins):
    _, a, _, _ = admins
    put(a, "a.csv", b"first")
    assert put(a, "a.csv", b"second").status_code == 409
    assert a.get("/api/admin/files/datasets/a.csv").content == b"first"


@pytest.mark.parametrize("name", [".hidden.csv", "..%5Cevil.csv", "a%3Ab.csv", "CON.csv", "run.exe"])
def test_bad_names_rejected(admins, name):
    _, a, _, root = admins
    assert put(a, name).status_code == 422
    assert not list(root.rglob("*.*"))


def test_size_limit_and_content_type(admins, monkeypatch):
    _, a, _, root = admins
    assert put(a, "a.csv", headers={"Content-Type": "text/plain"}).status_code == 415
    assert put(a, "a.csv", b"").status_code == 422
    monkeypatch.setenv("OSAF_MAX_UPLOAD_MB", "0.00001")  # 10바이트
    assert put(a, "a.csv", b"0" * 100).status_code == 413
    assert put(a, "a.csv", iter([b"0" * 8, b"0" * 8])).status_code == 413  # 길이를 알리지 않는 전송
    assert not [p for p in root.rglob("*") if p.is_file()]  # 임시 파일도 남지 않는다


def test_unknown_kind(admins):
    _, a, _, _ = admins
    assert a.get("/api/admin/files/runs").status_code == 422


def test_company_delete_removes_only_its_files(admins):
    env, a, b, root = admins
    put(a, "a.csv")
    put(a, "a.pdf", b"%PDF", kind="docs")
    put(b, "b.csv")
    s = env.client()
    login(s, "admin", "root")
    ok = {"name": "A사", "password": PW}
    assert s.post("/api/super/companies/company_a/suspend", json=ok).status_code == 200
    assert (root / "company_a" / "datasets" / "a.csv").exists()  # 정지만으로는 지우지 않는다
    r = s.post("/api/super/companies/company_a/delete", json=ok)
    assert r.status_code == 200 and r.json()["files_deleted"] == 2
    assert not (root / "company_a").exists()
    assert (root / "company_b" / "datasets" / "b.csv").exists()
