"""회사별 YAML 설정 스키마.

코어 코드에는 회사명·컬럼명을 하드코딩하지 않는다. 회사마다 다른 것은 전부 여기 정의된
YAML 필드로 표현한다. 새 회사(B, C)는 configs/ 아래 YAML 하나로 추가한다.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


PARTITIONS = {"train": "train", "valid": "valid", "new": "test"}  # 구간 -> split.partition_column에 적는 값


class _Strict(BaseModel):
    # 오타 난 키를 조용히 무시하지 않도록 모르는 키는 거부한다.
    model_config = ConfigDict(extra="forbid")


class ReadOptions(_Strict):
    sep: str = ","
    skiprows: int = 0
    encoding: str = "utf-8"


class DatasetConfig(_Strict):
    path: str
    read: ReadOptions = ReadOptions()
    id_column: str
    time_column: str | None = None


class TargetConfig(_Strict):
    """타깃 컬럼. columns를 직접 쓰거나 pattern + range로 만든다."""

    columns: list[str] | None = None
    pattern: str | None = None  # 예: "RAW_VALUE_t_{i}"
    range: tuple[int, int] | None = None  # 양 끝 포함
    unit: str = "미기재"
    # 측정 지점 배치. "spiral" = 지점 순서대로 중심→외곽인 개략 웨이퍼 맵 (좌표 비공개 데이터용)
    layout: Literal["spiral"] | None = None

    @model_validator(mode="after")
    def _one_way(self) -> "TargetConfig":
        if self.columns is None and (self.pattern is None or self.range is None):
            raise ValueError("targets: columns 또는 pattern+range 중 하나가 필요합니다")
        if self.columns is not None and self.pattern is not None:
            raise ValueError("targets: columns와 pattern을 동시에 쓸 수 없습니다")
        return self

    def resolve(self) -> list[str]:
        if self.columns is not None:
            return list(self.columns)
        lo, hi = self.range  # type: ignore[misc]
        return [self.pattern.format(i=i) for i in range(lo, hi + 1)]  # type: ignore[union-attr]


class InputConfig(_Strict):
    """입력 컬럼 규칙.

    columns가 없으면 "전체 - 타깃 - exclude - leakage"를 입력으로 쓴다.
    leakage_columns / leakage_patterns 에 걸린 컬럼은 어떤 경우에도 입력이 될 수 없다
    (Validator가 차단).
    """

    columns: list[str] | None = None
    exclude_columns: list[str] = []
    leakage_columns: list[str] = []
    leakage_patterns: list[str] = []  # 정규식 (re.fullmatch)
    categorical_columns: list[str] = []

    def is_leakage(self, col: str) -> bool:
        if col in self.leakage_columns:
            return True
        return any(re.fullmatch(p, col) for p in self.leakage_patterns)


class RowFilter(_Strict):
    """학습/평가에서 뺄 행 규칙. 예: 계측 품질 bad 행 제외."""

    column: str
    not_equal: Any | None = None
    equal: Any | None = None
    reason: str = ""


class SplitConfig(_Strict):
    # group: group_column(예: lot) 단위 분할 + 그룹을 하나씩 빼는 교차검증
    # predefined: partition_column에 적힌 train / valid / test를 그대로 쓴다 (test가 신규 구간)
    method: Literal["time", "random", "group", "predefined"] = "time"
    group_column: str | None = None
    partition_column: str | None = None
    # 시간순으로 train / valid / new(=계측 전 '새 웨이퍼' 역할) 비율
    train_fraction: float = 0.7
    valid_fraction: float = 0.1
    seed: int = 42

    @model_validator(mode="after")
    def _fractions(self) -> "SplitConfig":
        if not (0 < self.train_fraction < 1 and 0 < self.valid_fraction < 1):
            raise ValueError("split 비율은 0과 1 사이여야 합니다")
        if self.train_fraction + self.valid_fraction >= 1:
            raise ValueError("train_fraction + valid_fraction < 1 이어야 합니다 (new 구간 필요)")
        for method, key in (("group", "group_column"), ("predefined", "partition_column")):
            if (self.method == method) != (getattr(self, key) is not None):
                raise ValueError(f"split: method={method} 과 {key} 은 함께 써야 합니다")
        return self


class OperatorSpec(_Strict):
    name: str
    params: dict[str, Any] = {}


class FeatureConfig(_Strict):
    operators: list[OperatorSpec] = []


class TuningConfig(_Strict):
    """params를 학습 구간 안의 교차검증으로 찾는다 (Optuna). 설정의 params가 첫 시도다."""

    trials: int = Field(20, ge=1)
    folds: int = Field(3, ge=2)
    patience: int = Field(30, ge=1)  # 오차가 이만큼 연속으로 줄지 않으면 그 시도의 학습을 멈춘다


class ModelSpec(_Strict):
    algorithm: str
    params: dict[str, Any] = {}
    tuning: TuningConfig | None = None


class CandidateSpec(ModelSpec):
    """본 모델 후보. 이름을 적지 않으면 알고리즘 이름을 쓰고, 튜닝하는 후보는 뒤에 _tuned를 붙인다."""

    name: str = ""

    @model_validator(mode="after")
    def _default_name(self) -> "CandidateSpec":
        self.name = self.name or self.algorithm + ("_tuned" if self.tuning else "")
        return self


class SelectionConfig(_Strict):
    """model과 candidates를 반복 검증으로 비교해 가장 좋은 것을 본 모델로 쓴다."""

    candidates: list[CandidateSpec] = Field(min_length=1)
    folds: int = Field(5, ge=2)  # 신규 구간을 뺀 데이터를 나누는 횟수


class BaselineSpec(_Strict):
    """기준선. operators가 없으면 features.operators 대신 이 목록을 쓴다."""

    name: str
    algorithm: str
    params: dict[str, Any] = {}
    operators: list[OperatorSpec] | None = None  # None이면 본 모델과 같은 Pipeline


class ValidationConfig(_Strict):
    # 입력 컬럼과 타깃 평균의 |상관|이 이 값 이상이면 누수 의심으로 차단
    leakage_corr_threshold: float = 0.98
    min_rows: int = 50


class ReportConfig(_Strict):
    # 사후 보고서: |오차|가 검증 RMSE의 몇 배를 넘으면 '큰 오차'로 표시할지
    large_error_factor: float = 3.0
    # 사전 보고서: 학습 범위(1~99 분위)를 벗어난 입력이 몇 개 이상이면 경고할지
    ood_min_features: int = 5
    preview_rows: int = 10


class LLMProposalRecord(_Strict):
    """LLM 제안을 승인해 만든 설정의 이력 (보고서에 표기)."""

    model: str
    backend: str
    approved_at: str
    source_config: str
    reasons: list[dict[str, str]] = []
    rejected: list[dict[str, Any]] = []


class LLMPrivacyConfig(_Strict):
    """LLM에 보내는 내용만 바꾸는 옵션. 학습에는 영향이 없다."""

    anonymize: Literal["none", "alias", "full"] = "none"
    aliases: dict[str, str] = {}  # 원래 컬럼 이름 -> 별칭 (anonymize: alias)
    hide_target_stats: bool = False  # 타깃 요약 통계와 데이터 기간을 보내지 않는다


class CompanyConfig(_Strict):
    company: str
    process: str
    data_source: str = Field(description="보고서에 표기할 데이터 출처 문구")
    dataset: DatasetConfig
    targets: TargetConfig
    inputs: InputConfig = InputConfig()
    row_filters: list[RowFilter] = []
    split: SplitConfig = SplitConfig()
    features: FeatureConfig = FeatureConfig()
    model: ModelSpec
    selection: SelectionConfig | None = None
    baselines: list[BaselineSpec] = []
    validation: ValidationConfig = ValidationConfig()
    report: ReportConfig = ReportConfig()
    plugins: list[str] = []  # 회사 전용 연산자 모듈 (import 시 registry에 등록)

    llm_proposal: LLMProposalRecord | None = None
    llm: LLMPrivacyConfig = LLMPrivacyConfig()

    # YAML 파일 위치 (상대 경로 해석용)
    source_path: str | None = None

    @model_validator(mode="after")
    def _unique_candidates(self) -> "CompanyConfig":
        if self.selection and len(self.candidates()) <= len(self.selection.candidates):
            raise ValueError("selection: 후보 이름이 겹칩니다 (model도 후보입니다). name을 다르게 적으세요")
        return self

    def candidates(self) -> dict[str, CandidateSpec]:
        """본 모델 후보. model이 항상 맨 앞이고, 점수가 같으면 앞의 후보를 쓴다."""
        specs = [CandidateSpec(**self.model.model_dump())] + (self.selection.candidates if self.selection else [])
        return {c.name: c for c in specs}

    def dataset_path(self) -> Path:
        p = Path(self.dataset.path)
        if not p.is_absolute() and self.source_path:
            # 설정 파일 기준이 아니라 프로젝트 루트(= configs/의 부모) 기준으로 해석
            p = Path(self.source_path).resolve().parent.parent / p
        return p


def load_config(path: str | Path) -> CompanyConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["source_path"] = str(path)
    return CompanyConfig.model_validate(raw)
