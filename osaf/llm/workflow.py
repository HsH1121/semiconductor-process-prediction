"""제안 -> 검증 -> (사람 승인) -> YAML 버전 저장.

승인은 CLI가 사람에게 묻는다. 이 모듈은 원본 설정 파일을 덮어쓰지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ..config import CompanyConfig, OperatorSpec
from ..experiment import load_plugins, time_split
from ..features import FeaturePipeline, list_operators
from ..features.registry import operator_schema
from ..loader import apply_row_filters, load_measured
from ..models.registry import get_algorithm
from ..profiler import profile
from ..validator import Issue, validate
from .anonymize import Anonymizer
from .proposer import FeatureProposal, FeatureProposer


@dataclass
class ReviewedProposal:
    proposal: FeatureProposal  # operators = 연산자 단위 검사를 통과한 것
    errors: list[str]  # 하나라도 있으면 저장할 수 없음

    @property
    def ok(self) -> bool:
        return not self.errors


def _with_operators(cfg: CompanyConfig, specs: list[OperatorSpec]) -> CompanyConfig:
    return cfg.model_copy(update={"features": cfg.features.model_copy(update={"operators": specs})})


def _errors(issues: list[Issue]) -> list[str]:
    return [f"[{i.code}] {i.message}" for i in issues if i.level == "error"]


def propose_features(cfg: CompanyConfig, proposer: FeatureProposer,
                     description: str | None = None) -> ReviewedProposal:
    load_plugins(cfg)
    df = load_measured(cfg)

    # 데이터·설정 자체가 틀렸으면 LLM을 부르기 전에 멈춘다.
    base = validate(_with_operators(cfg, []), df)
    base.raise_if_failed()

    # LLM에는 학습 구간의 요약과 허용된 입력 컬럼만 보낸다 (검증·신규 구간, 누수 컬럼 제외).
    split = time_split(cfg, df)
    train, _ = apply_row_filters(cfg, df.loc[split["train"]])
    inputs = base.input_columns
    catalog = {n: {"description": d, "params_schema": operator_schema(n)} for n, d in list_operators().items()}
    anon = Anonymizer.build(cfg.llm.anonymize, cfg.llm.aliases, inputs, list(df.columns))
    summary = profile(cfg, train, inputs)
    if cfg.llm.hide_target_stats:
        for key in ("target_summary", "time_range"):
            summary.pop(key, None)
    if not description:
        description = f"타깃: {len(cfg.targets.resolve())}개 지점의 계측값."
        if cfg.llm.anonymize != "full":
            description = f"공정: {cfg.process}. {description}"
    proposal = proposer.propose(
        anon.encode(summary),
        anon.encode_text(description),
        catalog,
        {anon.encode(c): str(train[c].dtype) for c in inputs},
    )
    # 이후 검사·저장은 모두 원래 이름으로 한다
    for item in proposal.operators:
        item.spec = anon.decode_spec(item.spec)
        item.reason = anon.decode_text(item.reason)

    # 연산자 하나씩 검사해 문제 있는 것은 이유와 함께 거부한다.
    accepted = []
    for item in proposal.operators:
        res = validate(_with_operators(cfg, [item.spec]), df)
        why = _errors(res.issues)
        if why:
            proposal.rejected.append({"name": item.spec.name, "params": item.spec.params, "why": "; ".join(why)})
        else:
            accepted.append(item)
    proposal.operators = accepted

    errors = [] if accepted else ["통과한 연산자가 없습니다"]
    if accepted:
        specs = [a.spec for a in accepted]
        errors += _errors(validate(_with_operators(cfg, specs), df).issues)
    if not errors:
        # 학습 구간에서 실제로 실행해 연산자 조합 오류(숫자가 아닌 컬럼, 결측 등)를 잡는다.
        runs = [(c.algorithm, specs) for c in cfg.candidates().values()]
        runs += [(b.algorithm, specs) for b in cfg.baselines if b.operators is None]
        try:
            Z = FeaturePipeline(specs).fit_transform(train[inputs])
            for algorithm, _ in runs:
                if not get_algorithm(algorithm).supports_nan and Z.isna().any().any():
                    errors.append(f"'{algorithm}'은 결측을 처리하지 못합니다 (impute 필요)")
        except Exception as e:  # 연산자(plugin 포함)가 어떤 예외를 낼지 알 수 없다
            errors.append(f"Pipeline 시험 실행 실패: {type(e).__name__}: {e}")
    return ReviewedProposal(proposal, errors)


def save_approved(cfg: CompanyConfig, reviewed: ReviewedProposal) -> Path:
    """승인된 제안을 원본 옆에 새 버전(<이름>.llm-vN.yaml)으로 저장한다. 원본 주석은 옮기지 않는다."""
    if not reviewed.ok:
        raise ValueError("검증에 실패한 제안은 저장할 수 없습니다")
    src = Path(cfg.source_path)  # type: ignore[arg-type]
    raw = yaml.safe_load(src.read_text(encoding="utf-8"))
    p = reviewed.proposal
    raw["features"] = {"operators": [a.spec.model_dump(exclude_defaults=True) for a in p.operators]}
    raw["llm_proposal"] = {
        "model": p.model,
        "backend": p.backend,
        "approved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_config": src.name,
        "reasons": [{"name": a.spec.name, "reason": a.reason} for a in p.operators],
        "rejected": p.rejected,
    }
    stem = src.stem.split(".llm-v")[0]
    n = 1
    while (out := src.with_name(f"{stem}.llm-v{n}.yaml")).exists():
        n += 1
    header = f"# LLM 제안을 사람이 승인해 저장 (원본: {src.name})\n"
    out.write_text(header + yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out
