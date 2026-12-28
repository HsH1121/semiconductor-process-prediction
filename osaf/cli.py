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
import sys
from pathlib import Path

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="osaf")
    sub = ap.add_subparsers(dest="cmd", required=True)
    process_prediction = sub.add_parser("process-prediction", aliases=["regression"], help="공정 결과 예측 모델 비교 및 학습")
    actions = process_prediction.add_subparsers(dest="action", required=True)
    for action in ("validate", "train"):
        actions.add_parser(action).add_argument("config", type=Path)
    prediction = actions.add_parser("predict", help="직접 생성한 신뢰할 수 있는 실행 폴더만 사용")
    prediction.add_argument("run_dir", type=Path)
    prediction.add_argument("csv", type=Path, nargs="?")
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

    if a.cmd in ("process-prediction", "regression"):
        return _process_prediction(a)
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


def _process_prediction(a: argparse.Namespace) -> int:
    from . import process_prediction

    try:
        if a.action == "validate":
            print(json.dumps(process_prediction.validate(a.config), ensure_ascii=False, indent=2))
        elif a.action == "train":
            run = process_prediction.train(a.config)
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            for name, result in metrics["validation"].items():
                devices = ", ".join(result["devices"])
                print(f"{name} 검증 평균 표준화 RMSE {result['score']:.6g} {devices}")
                if "tuning" in result:
                    t = result["tuning"]
                    print(f"  Optuna 완료 {t['completed_trials']}회 · 중단 {t['pruned_trials']}회 · "
                          f"내부 검증 {t['best_score']:.6g} · 튜닝 후보 학습 횟수 {t['best_steps']} · "
                          f"탐색 {t['seconds']:.1f}초")
            for key, pair in metrics.get("setting_choices", {}).items():
                label = "기본" if pair["adopted"] == pair["default"] else "튜닝"
                print(f"{key} · {label} 설정 채택")
            print(f"선택 모델 {metrics['selected']} · 실행 폴더 {run}")
            print(json.dumps(metrics["test"], ensure_ascii=False, indent=2))
            for message in metrics["warnings"]:
                print(f"[경고] {message}", file=sys.stderr)
        else:
            result, notices = process_prediction.predict(a.run_dir, a.csv)
            print(f"{len(result)}행 예측 완료 · {result.attrs['path']}")
            for message in notices:
                print(f"[경고] {message}", file=sys.stderr)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"실패: {exc}", file=sys.stderr)
        return 1
    return 0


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
