"""기본 제공 Feature 연산자 (공정·회사 무관)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pydantic import Field

from .registry import Operator, OperatorParams, register_operator


@register_operator
class DropHighMissing(Operator):
    name = "drop_high_missing"
    description = "학습 구간 결측 비율이 threshold 이상인 컬럼 제거"

    class Params(OperatorParams):
        threshold: float = Field(0.5, gt=0, le=1)

    def fit(self, X):
        frac = X.isna().mean()
        self.dropped_ = sorted(frac[frac >= self.params.threshold].index)
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.dropped_ if c in X.columns])


@register_operator
class DropConstant(Operator):
    name = "drop_constant"
    description = "학습 구간에서 값이 하나뿐인(또는 전부 결측) 컬럼 제거"

    def fit(self, X):
        nun = X.nunique(dropna=True)
        self.dropped_ = sorted(nun[nun <= 1].index)
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.dropped_ if c in X.columns])


@register_operator
class SelectColumns(Operator):
    name = "select_columns"
    description = "지정한 컬럼만 남김 (예: 처리 순서만 쓰는 기준선)"

    class Params(OperatorParams):
        columns: list[str] = Field(min_length=1)

    def referenced_columns(self):
        return list(self.params.columns)

    def transform(self, X):
        return X[self.params.columns]


@register_operator
class MissingIndicator(Operator):
    name = "missing_indicator"
    description = "학습 구간 결측 비율이 min_fraction 이상인 숫자 컬럼에 <col>__isna 0/1 컬럼 추가"

    class Params(OperatorParams):
        min_fraction: float = Field(0.05, ge=0, le=1)

    def fit(self, X):
        num = X.select_dtypes("number")
        frac = num.isna().mean()
        self.cols_ = sorted(frac[(frac >= self.params.min_fraction) & (frac > 0)].index)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols_:
            X[f"{c}__isna"] = X[c].isna().astype(np.int8) if c in X else 1
        return X


@register_operator
class Impute(Operator):
    name = "impute"
    description = "숫자 컬럼 결측을 학습 구간 통계(median/mean)로 채움"

    class Params(OperatorParams):
        strategy: str = Field("median", pattern="^(median|mean)$")

    def fit(self, X):
        num = X.select_dtypes("number")
        stat = num.median() if self.params.strategy == "median" else num.mean()
        self.fill_ = stat.fillna(0.0).to_dict()  # 학습 구간에서 전부 결측이면 0
        return self

    def transform(self, X):
        return X.fillna(value=self.fill_)


@register_operator
class OneHot(Operator):
    name = "one_hot"
    description = "범주 컬럼을 0/1 컬럼으로 변환 (학습 구간에 없던 범주는 모두 0)"

    class Params(OperatorParams):
        columns: list[str]

    def referenced_columns(self):
        return list(self.params.columns)

    def fit(self, X):
        # 범주가 하나뿐이라 drop_constant가 먼저 뺀 컬럼은 건너뛴다 (데이터를 작게 나누면 생길 수 있다)
        self.levels_ = {c: sorted(X[c].dropna().astype(str).unique()) for c in self.params.columns if c in X}
        return self

    def transform(self, X):
        X = X.copy()
        for c, levels in self.levels_.items():
            v = X[c].astype(str)
            for lv in levels:
                X[f"{c}=={lv}"] = (v == lv).astype(np.int8)
            X = X.drop(columns=[c])
        return X


@register_operator
class Ratio(Operator):
    name = "ratio"
    description = "두 컬럼의 비율 numerator/denominator 를 새 컬럼으로 추가"

    class Params(OperatorParams):
        numerator: str
        denominator: str
        output: str | None = None
        eps: float = 1e-9

    def referenced_columns(self):
        return [self.params.numerator, self.params.denominator]

    def transform(self, X):
        X = X.copy()
        out = self.params.output or f"{self.params.numerator}__div__{self.params.denominator}"
        den = X[self.params.denominator].astype(float)
        X[out] = X[self.params.numerator].astype(float) / den.where(den.abs() > self.params.eps)
        return X


@register_operator
class GroupRowStats(Operator):
    name = "group_row_stats"
    description = "정규식에 맞는 컬럼들의 행 단위 mean/std/min/max 추가 (센서 그룹 요약)"

    class Params(OperatorParams):
        pattern: str
        stats: list[str] = ["mean", "std"]
        prefix: str | None = None

    def fit(self, X):
        self.cols_ = [c for c in X.columns if re.fullmatch(self.params.pattern, c)]
        if not self.cols_:
            raise ValueError(f"group_row_stats: '{self.params.pattern}'에 맞는 컬럼이 없습니다")
        return self

    def transform(self, X):
        X = X.copy()
        block = X[self.cols_].astype(float)
        pre = self.params.prefix or "grp"
        for s in self.params.stats:
            X[f"{pre}__{s}"] = getattr(block, s)(axis=1)
        return X


@register_operator
class Standardize(Operator):
    name = "standardize"
    description = "숫자 컬럼을 학습 구간 평균/표준편차로 z-score 변환 (선형 모델용), clip 지정 시 ±clip로 자름"

    class Params(OperatorParams):
        clip: float | None = Field(None, gt=0)

    def fit(self, X):
        num = X.select_dtypes("number")
        self.mu_ = num.mean()
        sd = num.std(ddof=0)
        self.sd_ = sd.where(sd > 0, 1.0)
        return self

    def transform(self, X):
        X = X.copy()
        cols = [c for c in self.mu_.index if c in X]
        Z = (X[cols] - self.mu_[cols]) / self.sd_[cols]
        if self.params.clip is not None:
            Z = Z.clip(-self.params.clip, self.params.clip)
        X[cols] = Z
        return X
