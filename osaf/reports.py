"""사전 보고서(계측 전 예측)와 사후 보고서(실측 vs 예측) Markdown 생성.

보고서의 모든 수치는 run 폴더의 파일(metadata.json, predictions.csv, 실측 데이터)에서만 가져온다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CompanyConfig
from . import wafermap
from .experiment import PRED_PREFIX
from .loader import apply_row_filters, load_measured
from .metrics import regression_metrics


def _f(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def _metrics_table(metrics: dict[str, dict], ref: str | None) -> list[str]:
    lines = ["| 모델 | MAE | RMSE | R² | RMSE 대비 " + (ref or "-") + " |", "|---|---:|---:|---:|---:|"]
    ref_rmse = metrics[ref]["overall"]["rmse"] if ref and ref in metrics else None
    for name, m in metrics.items():
        o = m["overall"]
        rel = f"{(o['rmse'] / ref_rmse - 1) * 100:+.1f}%" if ref_rmse else "-"
        lines.append(f"| {name} | {_f(o['mae'])} | {_f(o['rmse'])} | {_f(o['r2'], 3)} | {rel} |")
    return lines


def _per_target_table(metrics: dict[str, dict], targets: list[str], names: list[str]) -> list[str]:
    head = "| 지점 | " + " | ".join(f"{n} RMSE" for n in names) + " | " + " | ".join(f"{n} R²" for n in names) + " |"
    lines = [head, "|---|" + "---:|" * (2 * len(names))]
    for t in targets:
        r = [_f(metrics[n]["per_target"][t]["rmse"]) for n in names]
        q = [_f(metrics[n]["per_target"][t]["r2"], 3) for n in names]
        lines.append(f"| {t} | " + " | ".join(r) + " | " + " | ".join(q) + " |")
    return lines


def _ref_baseline(names: list[str]) -> str | None:
    for cand in ("raw_random_forest", "linear", "mean"):
        if cand in names:
            return cand
    return None


def _header(meta: dict, title: str) -> list[str]:
    c = meta["config"]
    algorithm = (meta.get("model") or c["model"])["algorithm"]  # 후보를 비교했으면 설정과 다를 수 있다
    return [
        f"# {title}",
        "",
        "## 실행 정보",
        "",
        f"- 회사 / 공정: {c['company']} / {c['process']}",
        f"- run ID: `{meta['run_id']}`",
        f"- 실행 일시(UTC): {meta['created_at']}",
        f"- 모델 버전: `{meta['model_version']}` (알고리즘 {algorithm}, 설정 해시 {meta['config_hash']})",
        f"- 데이터 출처: {c['data_source']}",
        f"- 데이터 파일 MD5: `{meta['data_md5']}`",
        f"- 타깃 단위: {c['targets']['unit']}",
        "",
    ]


SPLIT_LIMITS = {
    "time": "시간순 분할이라 미래 구간의 장비 상태 변화가 그대로 오차에 반영된다.",
    "random": "무작위 분할이라 시간에 따른 장비 상태 변화는 평가하지 못한다.",
    "predefined": "데이터에 표시된 학습·검증·신규 구분을 그대로 썼다. 구간 사이의 차이는 그 구분을 만든 방식에 달려 있다.",
}


def _split_note(meta: dict) -> str:
    s = meta["split"]
    if s["method"] != "group":
        return f"- 분할 한계: {SPLIT_LIMITS[s['method']]} 검증 구간은 한 번만 나눈 값이라 구간에 따른 흔들림은 " + (
            "모델 후보 비교의 분할별 점수로 확인한다." if "selection" in meta else "아직 측정하지 않았다.")
    r = s["cv"]["group_rmse"]["model"]
    return (f"- 검증 방식: `{s['group_column']}` {s['train_groups']}개 중 하나씩 빼고 학습해 예측 (검증 행 = 학습 행). "
            f"뺀 그룹별 RMSE 평균 {_f(r['mean'])}, 범위 {_f(r['min'])} ~ {_f(r['max'])}. "
            f"신규는 시간상 뒤쪽 {s['new_groups']}개 그룹이다. 그룹 수가 적어 수치가 크게 흔들릴 수 있다.")


def _selection_section(sel: dict) -> list[str]:
    L = [
        "", "## 성능 (모델 후보 비교)", "",
        f"- 신규 구간을 뺀 {sel['rows']}행을 {len(sel['folds'])}번 나눠 모든 후보를 같은 행에서 검증했다. 튜닝 후보는 나눌 때마다 학습 쪽 행만으로 다시 탐색했다.",
        "- 점수: 타깃별 RMSE를 학습 행의 표준편차로 나눈 평균(1이면 평균만 예측한 수준). 분할별 점수를 기하평균하며 낮을수록 좋다.",
        f"- 선택: `{sel['selected']}`", "",
        "| 후보 | 점수 | RMSE 평균 | 분할별 점수 | 시간(초) |", "|---|---:|---:|---|---:|",
    ]
    for name, r in sorted(sel["candidates"].items(), key=lambda x: x[1]["score"]):
        mark = " (선택)" if name == sel["selected"] else ""
        L.append(f"| {name}{mark} | {_f(r['score'])} | {_f(float(np.mean(r['fold_rmse'])))} | "
                 f"{', '.join(_f(v, 3) for v in r['fold_scores'])} | {r['seconds']:.0f} |")
    return L


def _model_note(meta: dict) -> list[str]:
    """본 모델을 어떻게 정하고 얼마나 학습했는지. 예전 run 에는 이 기록이 없다."""
    model, s, lines = meta.get("model") or {}, meta["split"], []
    if t := model.get("tuning"):
        lines += [
            f"- 튜닝: {t['trials']}회 시도 (중단 {t['pruned']}, 실패 {t['failed']}), 학습 행 안의 {t['folds']}분할 교차검증 점수 "
            f"{'-' if t['first_score'] is None else _f(t['first_score'])} → {_f(t['score'])} (타깃별 RMSE/표준편차의 평균, 낮을수록 좋음)",
            f"- 찾은 파라미터: `{json.dumps(model['params'], ensure_ascii=False)}`. 설정의 `params`에 옮겨 적으면 튜닝 없이 같은 모델을 학습한다.",
        ]
    if t := model.get("training"):
        lines.append(f"- 본 모델 학습: {t['device']}에서 {t['epochs']} epoch" + (
            " (최대 epoch까지 오차가 줄었다. `max_epochs`를 늘리면 더 나아질 수 있다)" if t["stopped_early"] is False else ""))
    if "selection" in meta or (model.get("tuning") and s["method"] == "group"):
        lines.append("- 검증 행도 본 모델을 고르는 데 쓰였으므로 아래 수치는 조금 낙관적일 수 있다. 실제 오차는 신규 구간의 사후 보고서로 확인한다.")
    if "refit_ids" in s:
        lines.append(f"- 신규 구간은 학습·검증 구간을 합친 {len(s['refit_ids'])}행으로 다시 학습한 모델로 예측했다. 기준선도 같다.")
    return lines + [""] if lines else []


def write_pre_report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(run_dir / "predictions.csv")
    c, p, s = meta["config"], meta["profile"], meta["split"]
    targets = meta["targets"]
    vm = meta["valid_metrics"]
    names = list(vm)
    ref = _ref_baseline(names)
    spans = [f"{label} {s[f'{k}_rows']}행" + (f" {s[f'{k}_time']}" if s[f"{k}_time"] else "")
             for k, label in (("train", "학습"), ("valid", "검증"), ("new", "신규(예측 대상)"))]

    L = _header(meta, "사전 보고서 (계측 전 예측)")
    L += [
        "> 이 보고서의 예측값은 계측 전 추정치이며 실측값이 아니다. 예측값은 `predictions.csv`(is_prediction=True)에만 저장되고 학습 데이터로 쓰지 않는다.",
        "",
        "## 데이터 요약 (학습 구간)",
        "",
        f"- 학습 구간 행 {p['rows']}개, 입력 컬럼 {p['input_columns']}개 (숫자 {p['numeric_inputs']}, 범주 {', '.join(p['categorical_inputs']) or '없음'}), 타깃 {p['target_columns']}개",
        f"- 결측이 있는 입력 컬럼 {p['columns_with_missing']}개, 50% 이상 결측 {len(p['columns_missing_ge_50pct'])}개, 상수 컬럼 {len(p['constant_columns'])}개",
        f"- 입력에 결측이 하나라도 있는 행: {p['rows_with_any_missing_input']} / {p['rows']}",
        f"- 타깃 분포(학습): 평균 {p['target_summary']['mean']}, 표준편차 {p['target_summary']['std']}, 범위 {p['target_summary']['min']} ~ {p['target_summary']['max']}",
        f"- 분할: {s['method']} — {', '.join(spans)}",
        _split_note(meta),
    ]
    if meta["row_filter_log"]:
        L.append("- 학습·검증에서 제외한 행: " + ", ".join(
            f"{r['column']} 규칙으로 {r['dropped']}행" for r in meta["row_filter_log"]))
    L += ["", "## Feature 설정", ""]
    L.append("| # | 연산자 | 파라미터 |")
    L.append("|---|---|---|")
    for i, op in enumerate(c["features"]["operators"], 1):
        L.append(f"| {i} | `{op['name']}` | `{json.dumps(op['params'], ensure_ascii=False)}` |")
    d = meta["dropped_by_operators"].get("model", {})
    for k, v in d.items():
        L.append(f"\n- `{k}`가 제거한 컬럼 {len(v)}개" + (f": {', '.join(v[:15])}{' …' if len(v) > 15 else ''}" if v else ""))
    L.append(f"- 최종 모델 입력 Feature 수: {len(meta['feature_columns']['model'])}")
    llm = c.get("llm_proposal")
    if llm:
        L.append(f"- LLM Feature 제안: {llm['model']} ({llm['backend']}) 제안을 사람이 승인 ({llm['approved_at']}, 원본 {llm['source_config']})")
        L += [f"  - `{r['name']}`: {' '.join(r['reason'].split())}" for r in llm["reasons"]]
        L.append(f"- 거부된 제안 {len(llm['rejected'])}건")
        L += [f"  - `{r['name']}` {json.dumps(r['params'], ensure_ascii=False)}: {r['why']}" for r in llm["rejected"]]
    else:
        L.append("- LLM Feature 제안: 이번 run에서는 사용하지 않음 (손으로 쓴 YAML 설정).")
    warns = [i for i in meta["validation_issues"] if i["level"] == "warning"]
    L.append(f"- Validator: 에러 0건, 경고 {len(warns)}건" + ("" if not warns else ""))
    for w in warns[:10]:
        L.append(f"  - [{w['code']}] {w['message']}")

    if sel := meta.get("selection"):
        L += _selection_section(sel)
    L += ["", "## 성능 (검증 구간, 지점 평균)", ""]
    L += _model_note(meta)
    L += _metrics_table(vm, ref)
    L += ["", "<details><summary>지점별 검증 성능</summary>", ""]
    L += _per_target_table(vm, targets, names)
    L += ["", "</details>", ""]

    # 사전 예측 요약
    mp = preds[preds["predictor"] == "model"]
    pc = [PRED_PREFIX + t for t in targets]
    idc = c["dataset"]["id_column"]
    tc = c["dataset"]["time_column"]
    thr = c["report"]["ood_min_features"]
    n_ood = int((mp["ood_input_count"] >= thr).sum())
    L += [
        "## 사전 예측 (신규 웨이퍼)",
        "",
        f"- 예측 웨이퍼 수: {len(mp)}",
        f"- 예측 평균(전 지점): {_f(mp[pc].values.mean())}, 웨이퍼별 예측 평균 범위 {_f(mp[pc].mean(axis=1).min())} ~ {_f(mp[pc].mean(axis=1).max())}",
        f"- 학습 범위 밖 입력 경고: 학습 구간 1~99 분위를 벗어난 입력이 {thr}개 이상인 웨이퍼 {n_ood}개 (해당 예측은 신뢰도가 낮을 수 있음)",
        f"- 참고 오차 범위: 검증 RMSE {_f(vm['model']['overall']['rmse'])} (지점 평균)",
        "",
        f"미리보기 (앞 {c['report']['preview_rows']}개, 전체는 `predictions.csv`):",
        "",
        f"| {idc} | " + (f"{tc} | " if tc else "") + "예측 평균 | 최소 지점 | 최대 지점 | 범위 밖 입력 수 |",
        "|---|" + ("---|" if tc else "") + "---:|---:|---:|---:|",
    ]
    for _, r in mp.head(c["report"]["preview_rows"]).iterrows():
        v = r[pc].astype(float)
        warn = " ⚠" if r["ood_input_count"] >= thr else ""
        L.append(f"| {r[idc]} | " + (f"{r[tc]} | " if tc else "") + f"{_f(v.mean())} | {_f(v.min())} | {_f(v.max())} | {int(r['ood_input_count'])}{warn} |")
    if c["targets"].get("layout"):
        n = min(3, len(mp))
        cells = [mp[pc].mean().to_numpy()] + [mp[pc].iloc[i].to_numpy(float) for i in range(n)]
        heads = ["신규 웨이퍼 평균"] + [f"{idc} {mp[idc].iloc[i]}" for i in range(n)]
        (run_dir / "wafer_map_pre.svg").write_text(
            wafermap.render("사전 예측 웨이퍼 맵", heads, [("예측", cells)], c["targets"]["unit"]), encoding="utf-8")
        L += ["", "### 웨이퍼 맵 (예측)", "", "![사전 예측 웨이퍼 맵](wafer_map_pre.svg)"]
    L += [
        "",
        "## 주의사항",
        "",
        "- 통계적 연관성이며 물리적 인과관계로 해석하지 않는다.",
        f"- 타깃 단위: {c['targets']['unit']}. 입력 값의 배율이 변수마다 다를 수 있어 절대값을 물리적으로 해석하지 않는다.",
        "",
    ]
    out = run_dir / "pre_report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def write_post_report(run_dir: str | Path, measured_path: str | Path | None = None) -> Path:
    """실측값이 들어온 뒤 예측과 비교. 실측 데이터는 읽기만 한다."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(run_dir / "predictions.csv")
    c = meta["config"]
    cfg = CompanyConfig.model_validate(c)
    targets = meta["targets"]
    idc = c["dataset"]["id_column"]
    pc = [PRED_PREFIX + t for t in targets]

    df = load_measured(cfg, measured_path or meta["data_file"])
    new_ids = set(meta["split"]["new_ids"])
    measured = df[df[idc].isin(new_ids)]
    # 품질 등 행 필터를 통과한 실측만 평가·재학습 후보로 사용
    good, flog = apply_row_filters(cfg, measured)
    good = good.dropna(subset=targets)
    excluded = len(measured) - len(good)

    metrics = {}
    for name, g in preds.groupby("predictor", sort=False):
        j = good[[idc] + targets].merge(g[[idc] + pc], on=idc, how="inner")
        metrics[name] = regression_metrics(j[targets].values, j[pc].values, targets)
    names = list(metrics)
    ref = _ref_baseline(names)

    mp = preds[preds["predictor"] == "model"]
    j = good[[idc] + targets].merge(mp[[idc, "ood_input_count"] + pc], on=idc, how="inner")
    err = j[pc].values - j[targets].values
    j["abs_err_mean"] = np.abs(err).mean(axis=1)
    j["abs_err_max"] = np.abs(err).max(axis=1)
    j["bias_mean"] = err.mean(axis=1)
    val_rmse = meta["valid_metrics"]["model"]["overall"]["rmse"]
    k = c["report"]["large_error_factor"]
    large = j[j["abs_err_max"] > k * val_rmse].sort_values("abs_err_max", ascending=False)

    # 재학습 후보: 실측 + 예측 대비 오차 기록 (예측값 자체는 학습 라벨로 쓰지 않음)
    cand = good[[idc] + targets].merge(j[[idc, "abs_err_mean", "abs_err_max", "bias_mean"]], on=idc, how="left")
    cand["source"] = "measured"
    cand.to_csv(run_dir / "retrain_candidates.csv", index=False)
    (run_dir / "post_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    ood_thr = c["report"]["ood_min_features"]
    ood = j["ood_input_count"] >= ood_thr
    L = _header(meta, "사후 보고서 (실측 vs 예측)")
    L += [
        "## 대상",
        "",
        f"- 사전 예측한 신규 웨이퍼 {len(new_ids)}개 중 실측이 확인된 {len(measured)}개, 품질 필터 등으로 제외 {excluded}개 → 평가 {len(good)}개",
        f"- 신규 구간: {meta['split']['new_time'] or '시간 컬럼 없음'}",
        "",
        "## 실측 대비 성능 (지점 평균)",
        "",
    ]
    L += _metrics_table(metrics, ref)
    L += ["", "## 지점별 실제 오차", ""]
    L += _per_target_table(metrics, targets, names)
    L += [
        "",
        "## 오차 진단",
        "",
        f"- 평균 편향(예측-실측, 전 지점): {_f(float(err.mean()))}",
        f"- 학습 범위 밖 입력 경고 웨이퍼 {int(ood.sum())}개의 평균 절대오차 {_f(float(j.loc[ood, 'abs_err_mean'].mean())) if ood.any() else '-'}, 나머지 {_f(float(j.loc[~ood, 'abs_err_mean'].mean()))}",
        f"- 큰 오차 웨이퍼(지점 최대 절대오차 > 검증 RMSE × {k} = {_f(k * val_rmse)}): {len(large)}개",
        "",
    ]
    if len(large):
        L += [f"| {idc} | 평균 절대오차 | 최대 절대오차 | 범위 밖 입력 수 |", "|---|---:|---:|---:|"]
        for _, r in large.head(c["report"]["preview_rows"]).iterrows():
            L.append(f"| {r[idc]} | {_f(r['abs_err_mean'])} | {_f(r['abs_err_max'])} | {int(r['ood_input_count'])} |")
        L.append("")
    if c["targets"].get("layout") and len(j):
        P, T = j[pc].to_numpy(float), j[targets].to_numpy(float)
        rows = [(f"전체 평균\n{len(j)}장", [P.mean(axis=0), T.mean(axis=0), P.mean(axis=0) - T.mean(axis=0)])]
        order = np.argsort(j["abs_err_mean"].to_numpy(), kind="stable")
        picks = {"오차 최소": order[0], "오차 중앙": order[len(order) // 2], "오차 최대": order[-1]}
        for label, i in picks.items():
            rows.append((f"{label}\n{j[idc].iloc[i]}\nMAE {j['abs_err_mean'].iloc[i]:.3f}", [P[i], T[i], P[i] - T[i]]))
        (run_dir / "wafer_map_post.svg").write_text(
            wafermap.render("예측 vs 실측 웨이퍼 맵", ["예측", "실측", "오차"], rows, c["targets"]["unit"], error_column=2, error_limit=k * val_rmse),
            encoding="utf-8")
        L += ["## 웨이퍼 맵 (예측 vs 실측)", "", "![예측 vs 실측 웨이퍼 맵](wafer_map_post.svg)", ""]
    L += [
        "## 재학습 후보",
        "",
        f"- `retrain_candidates.csv`: 실측값 {len(cand)}행 + 예측 대비 오차 기록. 재학습에는 이 실측값만 쓴다.",
        "- 재학습 모델은 새 버전으로 저장해 같은 기준으로 비교하고, 사람이 승인해야 현재 모델을 대체한다.",
        "",
    ]
    out = run_dir / "post_report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    return out
