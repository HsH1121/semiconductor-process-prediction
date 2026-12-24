"""LLM 제안기: 실제 LLM 호출 없이 가짜 응답으로 검증·승인·저장 흐름을 확인."""
from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from osaf.cli import main
from osaf.config import load_config
from osaf.experiment import run
from osaf.llm import proposer as P
from osaf.llm.workflow import propose_features, save_approved

from .conftest import write_cfg


def _op(name, **params):
    return {"name": name, "params_json": json.dumps(params), "reason": f"{name} 이유"}


GOOD = [_op("impute"), _op("one_hot", columns=["tool"]), _op("ratio", numerator="S0", denominator="S2")]


class Fake:
    def __init__(self, ops):
        self.ops, self.seen = ops, None

    def propose(self, profile, process_description, operator_catalog, columns):
        self.seen = (profile, columns, operator_catalog)
        return P.parse_response({"operators": self.ops}, "fake-model", "fake")


@pytest.fixture
def cfg(tmp_path, toy):
    return write_cfg(tmp_path, toy[2])


def test_leaky_and_bad_operators_rejected(cfg):
    fake = Fake(GOOD + [
        _op("ratio", numerator="METRO_AVG", denominator="S0"),
        _op("ratio", numerator="T1", denominator="S0"),
        _op("ratio", numerator="nope", denominator="S0"),
        _op("run_python"),
        {"name": "impute", "params_json": "{broken", "reason": ""},
    ])
    r = propose_features(cfg, fake)
    assert r.ok, r.errors
    assert [a.spec.name for a in r.proposal.operators] == ["impute", "one_hot", "ratio"]
    assert len(r.proposal.rejected) == 5
    profile, columns, catalog = fake.seen
    assert not {"METRO_AVG", "T1", "qc", "wid", "ts"} & set(columns)  # LLM에 누수·식별자 미전달
    assert profile["rows"] <= 280  # 학습 구간만
    assert "params_schema" in catalog["ratio"]


@pytest.mark.parametrize("ops", [[_op("impute")], [_op("run_python")]])  # one_hot 누락 / 전부 거부
def test_unrunnable_proposal_not_savable(cfg, ops):
    r = propose_features(cfg, Fake(ops))
    assert not r.ok
    with pytest.raises(ValueError):
        save_approved(cfg, r)


def test_approved_yaml_runs_and_is_versioned(cfg, tmp_path):
    original = (tmp_path / "cfg.yaml").read_text(encoding="utf-8")
    r = propose_features(cfg, Fake(GOOD + [_op("run_python")]))
    first, second = save_approved(cfg, r), save_approved(cfg, r)
    assert [first.name, second.name] == ["cfg.llm-v1.yaml", "cfg.llm-v2.yaml"]
    assert (tmp_path / "cfg.yaml").read_text(encoding="utf-8") == original
    report = (run(load_config(first), tmp_path / "runs") / "pre_report.md").read_text(encoding="utf-8")
    assert "fake-model" in report and "거부된 제안 1건" in report and "run_python" in report


@pytest.mark.parametrize("answer,saved", [("y", True), ("", False)])
def test_cli_needs_human_approval(cfg, tmp_path, monkeypatch, answer, saved):
    monkeypatch.setitem(P.BACKENDS, "claude-code", lambda model: SimpleNamespace(model=model, propose=Fake(GOOD).propose))
    monkeypatch.setattr("builtins.input", lambda *_: answer)
    assert main(["propose", str(tmp_path / "cfg.yaml")]) == 0
    assert (tmp_path / "cfg.llm-v1.yaml").exists() is saved


def test_claude_code_backend(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        out = {"is_error": False, "structured_output": {"operators": GOOD}, "modelUsage": {"m1": {}}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(P.shutil, "which", lambda _: "claude")
    monkeypatch.setattr(P.subprocess, "run", fake_run)
    p = P.ClaudeCodeProposer().propose({}, "설명", {}, {"S0": "float64"})
    assert p.model == "m1" and len(p.operators) == 3
    assert seen["cmd"][seen["cmd"].index("--tools") + 1] == ""
    assert "ANTHROPIC_API_KEY" not in seen["env"] and "S0" in seen["input"]

    monkeypatch.setattr(P.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "not logged in"))
    with pytest.raises(P.ProposerError, match="not logged in"):
        P.ClaudeCodeProposer().propose({}, "설명", {}, {})


@pytest.mark.parametrize("stop_reason", ["end_turn", "refusal"])
def test_api_backend(stop_reason):
    msg = SimpleNamespace(stop_reason=stop_reason, model="m2",
                          content=[SimpleNamespace(type="text", text=json.dumps({"operators": GOOD}))])

    class Stream:
        def __enter__(self):
            return SimpleNamespace(get_final_message=lambda: msg)

        def __exit__(self, *a):
            return False

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: Stream())))
    proposer = P.ClaudeAPIProposer(client=client)
    if stop_reason == "refusal":
        with pytest.raises(P.ProposerError):
            proposer.propose({}, "", {}, {})
    else:
        assert proposer.propose({}, "", {}, {}).model == "m2"
