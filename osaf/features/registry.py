"""Feature 연산자 Registry.

연산자는 sklearn 스타일 fit/transform 을 가진 클래스이고, 파라미터는 Pydantic 모델로 검증한다.
학습 구간에서만 fit 하고 같은 상태로 검증/예측 구간을 transform 하므로
학습·추론 변환이 항상 같다.

새 연산자 추가:
    @register_operator
    class MyOp(Operator):
        name = "my_op"
        class Params(OperatorParams): ...
"""
from __future__ import annotations

from typing import ClassVar

import pandas as pd
from pydantic import BaseModel, ConfigDict

_REGISTRY: dict[str, type["Operator"]] = {}


class OperatorParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Operator:
    name: ClassVar[str]
    description: ClassVar[str] = ""
    Params: ClassVar[type[OperatorParams]] = OperatorParams

    def __init__(self, **params):
        self.params = self.Params(**params)

    # 이 연산자가 직접 이름으로 참조하는 입력 컬럼 (Validator가 존재/누수 검사)
    def referenced_columns(self) -> list[str]:
        return []

    def fit(self, X: pd.DataFrame) -> "Operator":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover - 추상
        raise NotImplementedError

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


def register_operator(cls: type[Operator]) -> type[Operator]:
    if not getattr(cls, "name", None):
        raise ValueError("연산자에 name이 필요합니다")
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"연산자 이름 중복: {cls.name}")
    _REGISTRY[cls.name] = cls
    return cls


def get_operator(name: str) -> type[Operator]:
    if name not in _REGISTRY:
        raise KeyError(f"등록되지 않은 연산자: {name} (등록됨: {sorted(_REGISTRY)})")
    return _REGISTRY[name]


def list_operators() -> dict[str, str]:
    """LLM 제안기·보고서에 보여줄 연산자 카탈로그."""
    return {n: c.description for n, c in sorted(_REGISTRY.items())}


def operator_schema(name: str) -> dict:
    return get_operator(name).Params.model_json_schema()
