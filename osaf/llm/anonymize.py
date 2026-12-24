"""LLM에 보내는 컬럼 이름을 별칭으로 바꾸고, 응답의 별칭을 원래 이름으로 되돌린다.

학습 데이터와 설정은 바꾸지 않는다. LLM과 주고받는 내용만 바뀐다.
  none : 그대로
  alias: YAML llm.aliases 의 의미 별칭 (입력 컬럼 전부에 별칭이 있어야 한다)
  full : X01, X02 ... (의미 없음)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..config import OperatorSpec
from .proposer import ProposerError


def _substitute(text: str, mapping: dict[str, str]) -> str:
    """이름을 긴 것부터 한 번에 치환. 'X1'이 'X10' 안에서 바뀌지 않게 앞뒤 영숫자를 확인한다."""
    if not mapping:
        return text
    names = "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
    return re.sub(rf"(?<![A-Za-z0-9])(?:{names})(?![A-Za-z0-9])", lambda m: mapping[m.group(0)], text)


def _walk(obj: Any, mapping: dict[str, str]) -> Any:
    if isinstance(obj, dict):
        return {_walk(k, mapping): _walk(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk(v, mapping) for v in obj]
    if isinstance(obj, str):
        return mapping.get(obj, obj)
    return obj


@dataclass
class Anonymizer:
    forward: dict[str, str]  # 원래 이름 -> 별칭

    @classmethod
    def build(cls, mode: str, aliases: dict[str, str], inputs: list[str], all_columns: list[str]) -> "Anonymizer":
        if mode == "none":
            return cls({})
        if mode == "full":
            width = len(str(len(inputs)))
            return cls({c: f"X{i:0{width}d}" for i, c in enumerate(inputs, 1)})
        missing = [c for c in inputs if c not in aliases]
        if missing:  # 빠진 이름이 그대로 나가지 않도록 호출 전에 멈춘다
            raise ProposerError(f"llm.aliases 에 별칭이 없는 입력 컬럼: {missing}")
        forward = {c: aliases[c] for c in inputs}
        if len(set(forward.values())) != len(forward):
            raise ProposerError("llm.aliases: 별칭이 중복됩니다")
        clash = sorted(set(forward.values()) & set(all_columns))
        if clash:
            raise ProposerError(f"llm.aliases: 별칭이 실제 컬럼 이름과 겹칩니다: {clash}")
        return cls(forward)

    @property
    def backward(self) -> dict[str, str]:
        return {v: k for k, v in self.forward.items()}

    def encode(self, obj: Any) -> Any:
        return _walk(obj, self.forward)

    def encode_text(self, text: str) -> str:
        return _substitute(text, self.forward)

    def decode_text(self, text: str) -> str:
        return _substitute(text, self.backward)

    def decode_spec(self, spec: OperatorSpec) -> OperatorSpec:
        return OperatorSpec(name=spec.name, params=self._decode_value(spec.params))

    def _decode_value(self, obj: Any, key: str = "") -> Any:
        if isinstance(obj, dict):
            return {self.decode_text(k): self._decode_value(v, k) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._decode_value(v, key) for v in obj]
        if not isinstance(obj, str):
            return obj
        if key == "pattern" and self.forward:
            # 정규식은 별칭에 대고 맞춰 본 뒤, 걸린 원래 이름들의 목록으로 바꾼다
            try:
                hit = [orig for orig, alias in self.forward.items() if re.fullmatch(obj, alias)]
            except re.error:
                hit = []
            if hit:
                return "(?:" + "|".join(re.escape(c) for c in hit) + ")"
        return self.decode_text(obj)
