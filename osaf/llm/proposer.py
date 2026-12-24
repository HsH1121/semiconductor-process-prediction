"""LLM Feature 제안기.

흐름: Profiler 결과 + 공정 설명 + 연산자 카탈로그(list_operators, operator_schema)
  -> LLM이 OperatorSpec 목록을 '제안'만 한다
  -> validator + 학습 구간 시험 실행으로 검사 (llm/workflow.py)
  -> 사람이 승인한 설정만 YAML로 저장, 버전 관리
LLM은 계산을 하지 않고, 등록된 연산자만 조합한다. 원본 데이터 행은 보내지 않는다.

백엔드 2가지:
  claude-code : 설치·로그인된 Claude Code CLI (`claude -p`). API 키 불필요, 플랜 사용량 차감
  api         : Claude API (anthropic SDK). ANTHROPIC_API_KEY 등 API 인증 필요
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..config import OperatorSpec

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """당신은 반도체 공정 계측 예측(가상 계측)의 Feature 설정을 제안합니다.
규칙:
- 주어진 연산자 카탈로그에 있는 연산자만, 실행 순서대로 나열합니다.
- 컬럼 이름은 주어진 입력 컬럼 목록에 있는 것만 씁니다. 타깃이나 계측 후에만 알 수 있는 값은 쓰지 않습니다.
- 파라미터는 연산자의 JSON Schema를 따르며, JSON 객체를 문자열로 만들어 params_json에 넣습니다 (없으면 "{}").
- 최종 결과에는 숫자 컬럼만 남아야 합니다 (범주 컬럼은 one_hot).
- 성능 수치를 계산하거나 지어내지 않습니다. 이유는 한국어 한두 문장으로 씁니다."""

# params는 연산자마다 모양이 달라 structured output 스키마로 고정할 수 없으므로 JSON 문자열로 받는다.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "operators": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "params_json": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["name", "params_json", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["operators"],
    "additionalProperties": False,
}


class ProposerError(RuntimeError):
    """LLM 호출 실패 또는 응답을 해석할 수 없음."""


@dataclass
class ProposedOperator:
    spec: OperatorSpec
    reason: str = ""


@dataclass
class FeatureProposal:
    operators: list[ProposedOperator]
    model: str = ""  # 실제로 응답한 LLM 이름
    backend: str = ""
    rejected: list[dict] = field(default_factory=list)  # {name, params, why}


class FeatureProposer(Protocol):
    def propose(self, profile: dict, process_description: str, operator_catalog: dict[str, dict],
                columns: dict[str, str]) -> FeatureProposal:
        """operator_catalog: 이름 -> {description, params_schema}, columns: 입력 컬럼 -> dtype"""
        ...


def build_prompt(profile: dict, process_description: str, operator_catalog: dict[str, dict],
                 columns: dict[str, str]) -> str:
    def dump(obj) -> str:
        return json.dumps(obj, ensure_ascii=False, default=str)

    return "\n\n".join([
        f"## 공정 설명\n{process_description}",
        f"## 데이터 프로파일 (학습 구간)\n{dump(profile)}",
        f"## 입력 컬럼 (이름: dtype)\n{dump(columns)}",
        f"## 연산자 카탈로그\n{dump(operator_catalog)}",
        "Feature Pipeline을 제안하세요.",
    ])


def parse_response(data: Any, model: str, backend: str) -> FeatureProposal:
    """LLM 응답(dict)을 제안으로 바꾼다. 해석할 수 없는 항목은 거부 목록에 남긴다."""
    if not isinstance(data, dict) or not isinstance(data.get("operators"), list):
        raise ProposerError(f"LLM 응답에 operators 목록이 없습니다: {str(data)[:300]}")
    out = FeatureProposal(operators=[], model=model, backend=backend)
    for item in data["operators"]:
        try:
            params = json.loads(item.get("params_json") or "{}")
            spec = OperatorSpec(name=item["name"], params=params)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            out.rejected.append({"name": str(item)[:200], "params": {}, "why": f"응답 해석 실패: {e}"})
            continue
        out.operators.append(ProposedOperator(spec, str(item.get("reason", ""))))
    return out


class ClaudeCodeProposer:
    """로그인된 Claude Code CLI를 한 번 호출한다 (도구·프로젝트 설정 없이)."""

    backend = "claude-code"

    def __init__(self, model: str = DEFAULT_MODEL, timeout: float = 600.0):
        self.model = model
        self.timeout = timeout

    def propose(self, profile, process_description, operator_catalog, columns) -> FeatureProposal:
        exe = shutil.which("claude")
        if not exe:
            raise ProposerError("Claude Code CLI(claude)를 찾을 수 없습니다. 설치하거나 --backend api 를 쓰세요")
        cmd = [
            exe, "-p",
            "--safe-mode",  # CLAUDE.md·훅·플러그인·MCP 를 읽지 않는다
            "--tools", "",  # 파일·명령 도구 없음: 설정 제안만
            "--no-session-persistence",
            "--model", self.model,
            "--system-prompt", SYSTEM_PROMPT,
            "--output-format", "json",
            "--json-schema", json.dumps(RESPONSE_SCHEMA),
        ]
        # API 키가 환경에 있으면 CLI가 로그인 대신 키로 과금하므로 뺀다.
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        with tempfile.TemporaryDirectory() as cwd:
            try:
                res = subprocess.run(
                    cmd, input=build_prompt(profile, process_description, operator_catalog, columns),
                    capture_output=True, text=True, encoding="utf-8", timeout=self.timeout, cwd=cwd, env=env,
                )
            except subprocess.TimeoutExpired as e:
                raise ProposerError(f"claude 응답 시간 초과 ({self.timeout:.0f}초)") from e
        try:
            out = json.loads(res.stdout)
        except ValueError as e:
            raise ProposerError(f"claude 실행 실패 (exit {res.returncode}): {(res.stderr or res.stdout)[:500]}") from e
        if res.returncode != 0 or out.get("is_error"):
            raise ProposerError(f"claude 오류: {str(out.get('result') or out.get('subtype'))[:500]}")
        used = list(out.get("modelUsage") or {})
        return parse_response(out.get("structured_output"), ", ".join(used) or self.model, self.backend)


class ClaudeAPIProposer:
    """Claude API (anthropic SDK). 인증은 SDK가 환경 변수·프로필에서 읽는다."""

    backend = "api"

    def __init__(self, model: str = DEFAULT_MODEL, client: Any = None):
        self.model = model
        self.client = client

    def propose(self, profile, process_description, operator_catalog, columns) -> FeatureProposal:
        try:
            import anthropic
        except ImportError as e:
            raise ProposerError("anthropic 패키지가 없습니다: pip install -r requirements.txt") from e
        try:
            client = self.client or anthropic.Anthropic()
            with client.beta.messages.stream(
                model=self.model,
                max_tokens=32000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_prompt(
                    profile, process_description, operator_catalog, columns)}],
                output_config={"effort": "high", "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                msg = stream.get_final_message()
        except (anthropic.AnthropicError, TypeError) as e:  # TypeError: 인증 정보가 하나도 없을 때
            raise ProposerError(f"Claude API 호출 실패: {e}") from e
        if msg.stop_reason != "end_turn":
            raise ProposerError(f"LLM 응답이 완료되지 않았습니다 (stop_reason={msg.stop_reason})")
        text = "".join(b.text for b in msg.content if b.type == "text")
        try:
            data = json.loads(text)
        except ValueError as e:
            raise ProposerError(f"LLM 응답이 JSON이 아닙니다: {text[:300]}") from e
        return parse_response(data, msg.model, self.backend)


BACKENDS = {"claude-code": ClaudeCodeProposer, "api": ClaudeAPIProposer}
