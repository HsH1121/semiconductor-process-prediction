"""YAML의 연산자 목록을 순서대로 실행하는 Feature Pipeline Executor."""
from __future__ import annotations

import pandas as pd

from ..config import OperatorSpec
from .registry import Operator, get_operator


class FeaturePipeline:
    def __init__(self, specs: list[OperatorSpec]):
        self.specs = list(specs)
        self.ops: list[Operator] = [get_operator(s.name)(**s.params) for s in self.specs]

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        for op in self.ops:
            X = op.fit_transform(X)
        self._finalize(X)
        self.columns_ = list(X.columns)
        return X

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        for op in self.ops:
            X = op.transform(X)
        # 학습 때와 같은 컬럼 순서·구성을 보장
        X = X.reindex(columns=self.columns_)
        return X

    @staticmethod
    def _finalize(X: pd.DataFrame) -> None:
        bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        if bad:
            raise TypeError(
                f"Pipeline 결과에 숫자가 아닌 컬럼이 남았습니다: {bad[:10]} "
                "(one_hot 연산자로 변환하거나 exclude_columns에 넣으세요)"
            )
