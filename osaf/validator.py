"""설정·데이터 호환성 Validator.

에러(error)가 하나라도 있으면 학습을 시작하지 않는다. LLM이 만든 설정도 같은 검사를 통과해야 한다.
"""
from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass

import pandas as pd
from pydantic import ValidationError

from .config import PARTITIONS, CompanyConfig, OperatorSpec
from .features.registry import get_operator
from .loader import resolve_inputs
from .models.registry import get_algorithm


@dataclass
class Issue:
    level: str  # "error" | "warning"
    code: str
    message: str


class ConfigValidationError(ValueError):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        errs = [i for i in issues if i.level == "error"]
        super().__init__("설정 검증 실패:\n" + "\n".join(f"- [{i.code}] {i.message}" for i in errs))


@dataclass
class ValidationResult:
    issues: list[Issue]
    input_columns: list[str]

    @property
    def ok(self) -> bool:
        return not any(i.level == "error" for i in self.issues)

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise ConfigValidationError(self.issues)

    def as_dicts(self) -> list[dict]:
        return [asdict(i) for i in self.issues]


def _messages(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())


def _check_operators(specs: list[OperatorSpec], where: str, cfg: CompanyConfig,
                     columns: set[str], targets: set[str], issues: list[Issue]) -> None:
    for s in specs:
        try:
            op = get_operator(s.name)(**s.params)
        except KeyError as e:
            issues.append(Issue("error", "unknown_operator", f"{where}: {e}"))
            continue
        except ValidationError as e:
            issues.append(Issue("error", "bad_operator_params", f"{where}/{s.name}: {_messages(e)}"))
            continue
        for c in op.referenced_columns():
            if c not in columns:
                issues.append(Issue("error", "missing_column", f"{where}/{s.name}: 컬럼 '{c}' 없음"))
            if c in targets:
                issues.append(Issue("error", "target_leakage", f"{where}/{s.name}: 타깃 '{c}'를 입력으로 사용"))
            elif cfg.inputs.is_leakage(c):
                issues.append(Issue("error", "target_leakage", f"{where}/{s.name}: 누수 컬럼 '{c}' 사용"))
            elif c in cfg.inputs.exclude_columns:
                issues.append(Issue("error", "excluded_column", f"{where}/{s.name}: 제외 컬럼 '{c}' 사용"))


def validate(cfg: CompanyConfig, df: pd.DataFrame) -> ValidationResult:
    issues: list[Issue] = []
    cols = set(df.columns)
    targets = cfg.targets.resolve()
    tset = set(targets)

    # 1) 필수 컬럼 존재
    must = {"dataset.id_column": [cfg.dataset.id_column], "targets": targets,
            "inputs.categorical_columns": cfg.inputs.categorical_columns,
            "row_filters": [f.column for f in cfg.row_filters]}
    if cfg.dataset.time_column:
        must["dataset.time_column"] = [cfg.dataset.time_column]
    for where, names in must.items():
        for c in names:
            if c not in cols:
                issues.append(Issue("error", "missing_column", f"{where}: 컬럼 '{c}' 없음"))
    for c in cfg.inputs.leakage_columns + cfg.inputs.exclude_columns:
        if c not in cols:
            issues.append(Issue("warning", "unknown_column", f"설정에 있으나 데이터에 없는 컬럼 '{c}'"))

    # 2) 입력 컬럼: 명시 목록이면 존재/누수/타깃 검사
    inputs = resolve_inputs(cfg, list(df.columns))
    for c in inputs:
        if c not in cols:
            issues.append(Issue("error", "missing_column", f"inputs.columns: 컬럼 '{c}' 없음"))
        if c in tset:
            issues.append(Issue("error", "target_leakage", f"타깃 '{c}'가 입력에 포함됨"))
        elif cfg.inputs.is_leakage(c):
            issues.append(Issue("error", "target_leakage", f"누수 컬럼 '{c}'가 입력에 포함됨"))
    if not inputs:
        issues.append(Issue("error", "no_inputs", "입력 컬럼이 하나도 없습니다"))

    # 3) 타깃 타입·결측
    for c in targets:
        if c in cols and not pd.api.types.is_numeric_dtype(df[c]):
            issues.append(Issue("error", "bad_type", f"타깃 '{c}'가 숫자가 아님 ({df[c].dtype})"))
        elif c in cols and df[c].isna().any():
            issues.append(Issue("warning", "target_missing", f"타깃 '{c}' 결측 {int(df[c].isna().sum())}행"))

    # 4) 숫자가 아닌 입력은 범주 지정이 필요
    cat = set(cfg.inputs.categorical_columns)
    for c in inputs:
        if c in cols and not pd.api.types.is_numeric_dtype(df[c]) and c not in cat:
            issues.append(Issue("error", "bad_type",
                                f"입력 '{c}'가 숫자가 아님 ({df[c].dtype}). categorical_columns에 넣거나 제외하세요"))

    # 5) ID·시간
    idc = cfg.dataset.id_column
    if idc in cols and df[idc].duplicated().any():
        issues.append(Issue("error", "duplicate_id", f"'{idc}' 중복 {int(df[idc].duplicated().sum())}건"))
    tc = cfg.dataset.time_column
    if cfg.split.method == "time":
        if not tc:
            issues.append(Issue("error", "no_time_column", "split.method=time 인데 dataset.time_column 없음"))
        elif tc in cols and df[tc].isna().any():
            issues.append(Issue("error", "bad_time", f"'{tc}' 파싱 실패 {int(df[tc].isna().sum())}행"))
    gc = cfg.split.group_column
    if gc:
        if gc not in cols:
            issues.append(Issue("error", "missing_column", f"split.group_column: 컬럼 '{gc}' 없음"))
        elif df[gc].isna().any():
            issues.append(Issue("error", "bad_group", f"'{gc}' 결측 {int(df[gc].isna().sum())}행"))
        elif df[gc].nunique() < 3:
            issues.append(Issue("error", "too_few_groups", f"'{gc}' 그룹 {df[gc].nunique()}개 < 최소 3"))
    pc = cfg.split.partition_column
    if pc:
        if pc not in cols:
            issues.append(Issue("error", "missing_column", f"split.partition_column: 컬럼 '{pc}' 없음"))
        elif (found := set(df[pc].unique())) != (need := set(PARTITIONS.values())):
            issues.append(Issue("error", "bad_partition",
                                f"'{pc}'에는 {', '.join(sorted(need))}가 모두 있고 다른 값은 없어야 합니다 "
                                f"(없음: {sorted(need - found)}, 다른 값: {[str(v) for v in found - need][:5]})"))
    for c in (gc, pc):
        if c in inputs:
            issues.append(Issue("error", "group_as_input", f"분할 기준 '{c}'는 입력으로 쓸 수 없습니다"))
    if len(df) < cfg.validation.min_rows:
        issues.append(Issue("error", "too_few_rows", f"행 {len(df)}개 < 최소 {cfg.validation.min_rows}"))

    # 6) 연산자·알고리즘
    _check_operators(cfg.features.operators, "features", cfg, cols, tset, issues)
    for b in cfg.baselines:
        if b.operators is not None:
            _check_operators(b.operators, f"baselines/{b.name}", cfg, cols, tset, issues)
    models = [("model", cfg.model)] + [(f"selection/{c.name}", c) for c in (cfg.selection.candidates if cfg.selection else [])]
    for where, spec in models + [(f"baselines/{b.name}", b) for b in cfg.baselines]:
        try:
            get_algorithm(spec.algorithm).build(spec.params)
        except KeyError as e:
            issues.append(Issue("error", "unknown_algorithm", f"{where}: {e}"))
        except ValidationError as e:
            issues.append(Issue("error", "bad_model_params", f"{where}/{spec.algorithm}: {_messages(e)}"))
        except (TypeError, ImportError) as e:
            issues.append(Issue("error", "bad_model_params", f"{where}/{spec.algorithm}: {e}"))
    if tuned := [(where, spec.algorithm) for where, spec in models if spec.tuning]:
        from .tuning import TUNERS

        for where, name in tuned:
            if name not in TUNERS:
                issues.append(Issue("error", "not_tunable",
                                    f"{where}: '{name}'은 튜닝을 지원하지 않습니다 (지원: {', '.join(TUNERS)})"))
        if not importlib.util.find_spec("optuna"):
            issues.append(Issue("error", "missing_package", "tuning에는 optuna가 필요합니다 (pip install -r requirements.txt)"))

    # 7) 통계적 누수 의심: 입력과 타깃 평균의 상관이 거의 1
    present = [c for c in targets if c in cols and pd.api.types.is_numeric_dtype(df[c])]
    if present:
        tmean = df[present].mean(axis=1)
        num_in = [c for c in inputs if c in cols and pd.api.types.is_numeric_dtype(df[c])]
        if num_in:
            corr = df[num_in].corrwith(tmean).abs()
            thr = cfg.validation.leakage_corr_threshold
            for c, v in corr[corr >= thr].items():
                issues.append(Issue("error", "suspected_leakage",
                                    f"입력 '{c}'와 타깃 평균의 |상관|={v:.3f} ≥ {thr}. 계측값 파생 컬럼인지 확인하고 leakage_columns에 추가하세요"))
    return ValidationResult(issues, [c for c in inputs if c in cols])
