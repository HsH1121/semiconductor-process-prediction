"""설정 초안: 전송 내용(값 제외·이름 가림), 동의, 사람 확인, Validator, 기업 분리."""
from __future__ import annotations

import yaml

from api import drafts, manage
from tests.conftest import make_toy
from tests.test_api_auth import PW, env, login  # noqa: F401  (env는 fixture)


def test_yaml_draft_flow(env, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("OSAF_FILES_DIR", str(tmp_path / "files"))
    folder = tmp_path / "files" / "company_a"
    (folder / "datasets").mkdir(parents=True)
    (folder / "docs").mkdir()
    df = make_toy()
    df.to_csv(folder / "datasets" / "toy.csv", index=False)
    (folder / "docs" / "info.md").write_text("METRO_AVG는 공정 후 계측값", encoding="utf-8")

    c = env.client(); login(c, env.a, "alice")
    base = "/api/admin/drafts"
    src = c.get(f"{base}/source", params={"dataset": "toy.csv", "doc": "info.md"}).json()
    names = [x["name"] for x in src["columns"]]
    assert names == list(df.columns) and "METRO_AVG" in src["doc_text"]

    send = [{"name": n, "alias": "secret_metro" if n == "METRO_AVG" else n} for n in names]
    body = {"dataset": "toy.csv", "process": "toy", "doc_text": src["doc_text"], "send": send}
    prompt = c.post(f"{base}/preview", json=body).json()["prompt"]
    assert "secret_metro" in prompt and "METRO_AVG" not in prompt
    assert str(df["S0"].iloc[0]) not in prompt  # 데이터 값은 보내지 않는다

    seen = []
    def fake(text):
        seen.append(text)
        return {"columns": [{"name": "secret_metro", "role": "leakage", "reason": "secret_metro는 계측값"}]}, "fake"
    monkeypatch.setattr(drafts, "_ask_llm", fake)
    assert c.post(f"{base}/suggest", json=body).status_code == 422 and not seen  # 동의 없으면 호출 안 함
    got = {x["name"]: x for x in c.post(f"{base}/suggest", json={**body, "consent": True}).json()["columns"]}
    assert seen == [prompt]
    assert got["METRO_AVG"]["role"] == "leakage" and "METRO_AVG" in got["METRO_AVG"]["reason"]
    assert got["wid"]["role"] == "unknown"

    def role(n: str) -> str:
        if n == "wid":
            return "id"
        if n == "ts":
            return "time"
        if n in ("METRO_AVG", "qc"):
            return "leakage"
        return "target" if n in ("T1", "T2", "T3") else "input"
    roles = [{"name": n, "role": role(n)} for n in names]
    save = {"dataset": "toy.csv", "process": "toy", "data_source": "합성", "roles": roles, "suffix": "x1"}
    assert c.post(f"{base}/save", json=save).status_code == 422  # 확인 표시 없음
    r = c.post(f"{base}/save", json={**save, "confirmed": True})
    assert r.status_code == 201, r.text
    cfg = yaml.safe_load(r.json()["yaml"])
    assert cfg["company"] == "company_a_x1" and cfg["model"]["algorithm"] == "xgboost"
    assert sorted(cfg["inputs"]["leakage_columns"]) == ["METRO_AVG", "qc"]
    assert (folder / "configs" / r.json()["name"]).is_file()

    bad = [{**x, "role": "input"} if x["name"] == "METRO_AVG" else x for x in roles]
    bad_r = c.post(f"{base}/save", json={**save, "roles": bad, "confirmed": True})
    assert bad_r.status_code == 422, "타깃 평균과 거의 같은 입력은 Validator가 막아야 한다"

    b = env.client(); login(b, env.b, "bob")
    assert b.get(f"{base}/source", params={"dataset": "toy.csv"}).status_code == 404
    manage.add_user("company_a", "carol", PW, "member")
    m = env.client(); login(m, env.a, "carol")
    assert m.get(f"{base}/source", params={"dataset": "toy.csv"}).status_code == 403


def test_train_button(env, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("OSAF_FILES_DIR", str(tmp_path / "files"))
    monkeypatch.setenv("OSAF_AUDIT_LOG", str(tmp_path / "audit.log"))
    folder = tmp_path / "files" / "company_a"
    (folder / "datasets").mkdir(parents=True)
    df = make_toy()
    half = len(df) // 2
    df.iloc[:half].to_csv(folder / "datasets" / "old.csv", index=False)
    df.iloc[half:].to_csv(folder / "datasets" / "new.csv", index=False)
    df.assign(is_prediction=True).to_csv(folder / "datasets" / "pred.csv", index=False)

    c = env.client(); login(c, env.a, "alice")
    special = {"wid": "id", "ts": "time", "METRO_AVG": "leakage", "qc": "leakage",
               "T1": "target", "T2": "target", "T3": "target"}
    save = {"dataset": "old.csv", "process": "toy", "data_source": "합성", "confirmed": True,
            "roles": [{"name": n, "role": special.get(n, "input")} for n in df.columns]}
    name = c.post("/api/admin/drafts/save", json=save).json()["name"]
    assert c.get("/api/admin/train/configs").json() == [name]

    def train(*datasets: str):
        return c.post("/api/admin/train", json={"config": name, "datasets": list(datasets)})

    assert train("old.csv", "pred.csv").status_code == 422  # 예측 파일은 거부
    assert train("old.csv", "old.csv").status_code == 422
    r = train("old.csv", "new.csv")
    assert r.status_code == 201, r.text
    got = c.get(f"/api/runs/{r.json()['run_id']}").json()
    assert got["pre_report"] and got["can_predict"]
    merged = list((folder / "merged").glob("*.csv"))
    assert len(merged) == 1 and len(merged[0].read_text(encoding="utf-8").splitlines()) == len(df) + 1

    b = env.client(); login(b, env.b, "bob")
    assert b.get("/api/admin/train/configs").json() == []
    assert b.post("/api/admin/train", json={"config": name, "datasets": ["old.csv"]}).status_code == 404
