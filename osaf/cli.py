"""사용법:
  python -m osaf operators
  python -m osaf validate configs/company_a.yaml
  python -m osaf run configs/company_a.yaml [--runs-dir runs]
  python -m osaf post-report runs/<run_id>
  python -m osaf propose configs/company_a.yaml [--backend claude-code|api] [--model ...] [--description ...]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="osaf")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("operators", help="등록된 연산자·알고리즘 목록")
    v = sub.add_parser("validate", help="설정과 데이터 호환성 검사")
    v.add_argument("config")
    r = sub.add_parser("run", help="학습·평가·사전 예측·사전 보고서")
    r.add_argument("config")
    r.add_argument("--runs-dir", default="runs")
    p = sub.add_parser("post-report", help="실측 대비 사후 보고서")
    p.add_argument("run_dir")
    pr = sub.add_parser("propose", help="LLM Feature 설정 제안 -> 검증 -> 승인 후 새 YAML 저장")
    pr.add_argument("config")
    pr.add_argument("--backend", choices=["claude-code", "api"], default="claude-code")
    pr.add_argument("--model", default=None)
    pr.add_argument("--description", default=None, help="LLM에 줄 공정 설명")
    a = ap.parse_args(argv)

    if a.cmd == "operators":
        from .features import list_operators
        from .models import list_algorithms

        print(json.dumps({"operators": list_operators(), "algorithms": list_algorithms()}, ensure_ascii=False, indent=2))
        return 0
    if a.cmd == "validate":
        from .experiment import load_plugins
        from .loader import load_measured
        from .validator import validate

        cfg = load_config(a.config)
        load_plugins(cfg)
        res = validate(cfg, load_measured(cfg))
        for i in res.issues:
            print(f"[{i.level}] {i.code}: {i.message}")
        print(f"입력 컬럼 {len(res.input_columns)}개, 결과: {'통과' if res.ok else '실패'}")
        return 0 if res.ok else 1
    if a.cmd == "run":
        from .experiment import run

        logging.basicConfig(format="%(message)s")
        logging.getLogger("osaf").setLevel(logging.INFO)  # 후보 비교는 오래 걸리므로 진행 상황을 보여 준다
        out = run(load_config(a.config), a.runs_dir)
        print(f"완료: {out}\n사전 보고서: {out / 'pre_report.md'}")
        return 0
    if a.cmd == "post-report":
        from .reports import write_post_report

        print(f"사후 보고서: {write_post_report(a.run_dir)}")
        return 0
    if a.cmd == "propose":
        return _propose(a)
    return 2


def _propose(a: argparse.Namespace) -> int:
    from .llm.proposer import BACKENDS, DEFAULT_MODEL, ProposerError
    from .llm.workflow import propose_features, save_approved

    cfg = load_config(a.config)
    proposer = BACKENDS[a.backend](model=a.model or DEFAULT_MODEL)
    print(f"LLM 제안 요청 중 ({a.backend}, {proposer.model}) - 컬럼 이름(익명화: {cfg.llm.anonymize})과 학습 구간 요약 통계를 Anthropic에 보냅니다")
    try:
        reviewed = propose_features(cfg, proposer, a.description)
    except ProposerError as e:
        print(f"실패: {e}", file=sys.stderr)
        return 1
    p = reviewed.proposal
    print(f"\n제안 (응답 모델 {p.model}):")
    for i, op in enumerate(p.operators, 1):
        print(f"  {i}. {op.spec.name} {json.dumps(op.spec.params, ensure_ascii=False)}\n     {op.reason}")
    for r in p.rejected:
        print(f"  거부: {r['name']} {json.dumps(r['params'], ensure_ascii=False)} - {r['why']}")
    if not reviewed.ok:
        for e in reviewed.errors:
            print(f"[error] {e}")
        return 1
    try:
        answer = input("\n이 설정을 승인하고 새 YAML로 저장할까요? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() != "y":
        print("저장하지 않았습니다.")
        return 0
    print(f"저장: {save_approved(cfg, reviewed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
