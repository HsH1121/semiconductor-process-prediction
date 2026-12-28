"""로컬 JSON 설정으로 모델을 비교하고 저장된 모델로 CSV를 예측한다."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

from osaf import process_prediction
from osaf.loader import PREDICTION_FLAG
from osaf.process_prediction.dataset import TuningConfig
from ui import data


LABELS = {"mean": "학습 평균", "mlp": "MLP", "xgboost": "XGBoost",
          "mlp_tuned": "MLP · 튜닝", "xgboost_tuned": "XGBoost · 튜닝",
          "mlp_below": "MLP · 상한 미만", "xgboost_below": "XGBoost · 상한 미만",
          "mlp_tuned_below": "MLP · 튜닝 · 상한 미만", "xgboost_tuned_below": "XGBoost · 튜닝 · 상한 미만"}


def _tuning_options(path: Path, config: dict) -> dict:
    """화면에서 바꾼 값은 이번 검사와 학습에만 적용한다."""
    saved = config.get("tuning")
    key = f"tuning_{path.stem}"
    if not st.checkbox("Optuna 자동 튜닝", value=saved is not None, key=key,
                       help="학습 데이터 안에서 교차 검증으로 MLP와 XGBoost 설정을 각각 찾습니다. 원본 JSON은 유지합니다."):
        return {"tuning": None} if saved is not None else {}

    defaults = TuningConfig.model_validate(saved if saved is not None else {})
    with st.container(border=True):
        st.caption("학습 데이터 안에서만 설정을 탐색합니다. 모델별로 별도 검증 오차가 기본 설정보다 "
                   "낮을 때만 튜닝을 채택합니다. 동점이면 기본 설정을 유지합니다.")
        a, b = st.columns(2)
        trials = a.number_input("후보별 탐색 횟수", 1, 200, defaults.trials, key=f"{key}_trials",
                                help="모델마다 시도할 설정 조합 수입니다.")
        folds = b.number_input("교차 검증 분할 수", 2, 10, defaults.folds, key=f"{key}_folds",
                               help="각 설정을 여러 구간에서 평가합니다. 분할 수를 늘리면 학습 시간이 길어집니다.")
        a, b = st.columns(2)
        steps = a.number_input("최대 학습 횟수", 2, 2000, defaults.max_steps, key=f"{key}_steps",
                               help="MLP 에포크 수의 상한입니다. XGBoost 트리 수의 상한은 공통 설정을 따릅니다.")
        patience = b.number_input("조기 종료 대기 횟수", 1, steps, min(steps, defaults.patience),
                                  key=f"{key}_patience",
                                  help="검증 오차가 이 횟수 동안 개선되지 않으면 해당 학습을 멈춥니다.")
        tuning = dict(trials=trials, folds=folds, max_steps=steps, patience=patience)
        split = config.get("split", {})
        if not isinstance(split, dict):
            raise ValueError("분할 설정은 JSON 객체여야 합니다.")
        strategy = split.get("strategy")
        if strategy in ("random", "predefined"):
            default_group = "WAFER_ID" if path.stem == "company_d_cmp" and saved is None else ""
            group = st.text_input("교차 검증 그룹 열 (선택)", value=defaults.group_column or default_group,
                                  key=f"{key}_group", placeholder="LOT_ID 또는 WAFER_ID",
                                  help="같은 ID의 행을 한 구간에 묶습니다. 원래 학습·검증·테스트 경계는 유지합니다.").strip()
            if group:
                tuning["group_column"] = group
        elif strategy == "time":
            st.caption("교차 검증에서도 이전 시점으로 학습해 이후 시점을 예측합니다.")
        elif strategy == "group":
            st.caption("교차 검증에서도 같은 그룹을 한 구간에 묶습니다.")
        repeats = config.get("selection_folds", 5)
        searches = repeats + 1 if isinstance(repeats, int) and repeats > 1 else 1
        st.caption(f"MLP를 최대 {trials * folds * searches:,}회 학습해 설정을 고릅니다. 화면 변경은 원본 JSON에 저장하지 않습니다.")
    return {"tuning": tuning}


def _training() -> str | None:
    st.subheader("데이터 검사와 학습")
    configs = sorted(p for p in (data.ROOT / "configs").glob("*.json")
                     if not p.name.endswith(".schema.json"))
    if not configs:
        st.info("configs/에 학습용 JSON 설정을 추가하세요.")
        return
    requested = st.query_params.get("dataset")
    default = next((i for i, p in enumerate(configs) if p.stem == requested), 0)
    path = st.selectbox("데이터셋 설정", configs, index=default, format_func=lambda p: p.name)
    raw = path.read_text(encoding="utf-8-sig")
    with st.expander("입력·출력 열과 분할 방식 확인"):
        st.code(raw, language="json")
    config = json.loads(raw)
    if not isinstance(config, dict):
        raise ValueError("JSON 설정은 객체여야 합니다.")
    if path.stem == "company_d_cmp":
        st.caption("D사 CMP · 이 화면은 PHM 세 세트를 사용합니다. training으로 학습하고 test로 모델을 고릅니다. "
                   "두 세트를 합쳐 재학습한 뒤 validation으로 최종 평가합니다. training·test만 쓴 실험과 구분하세요.")
    else:
        st.caption("예측 시점에 알 수 있는 입력만 사용하세요. 같은 LOT가 반복되면 그룹 분할을, 미래를 예측하면 시간 분할을 검토하세요.")
    options = _tuning_options(path, config)
    a, b = st.columns(2)
    if a.button("설정과 CSV 검사", width="stretch"):
        summary = process_prediction.validate(path, **options)
        counts = summary["split_counts"]
        st.success(f"전체 {summary['rows']:,}행 중 {summary['valid_rows']:,}행 사용 · "
                   f"{summary['excluded_rows']:,}행 제외")
        st.write(f"학습 {counts['train']:,}행 · 검증 {counts['valid']:,}행 · 테스트 {counts['test']:,}행")
        if any(summary.get("group_overlap", {}).values()):
            st.warning("지정한 그룹 열에 기존 학습·검증·테스트 구간 사이의 중복이 있습니다. "
                       "내부 교차 검증에서는 같은 그룹을 한쪽에만 배치합니다.")
        st.json(summary, expanded=1)
    if b.button("MLP와 XGBoost 학습", type="primary", width="stretch"):
        message = ("MLP와 XGBoost의 기본 설정과 튜닝 설정을 비교한 뒤 가장 좋은 후보를 다시 학습합니다."
                   if options.get("tuning") else "두 모델을 비교하고 선택한 모델을 다시 학습합니다.")
        with st.spinner(message):
            run = process_prediction.train(path, **options)
        st.session_state["process_prediction_run"] = run.name
        st.success(f"학습 결과를 저장했습니다. {run}")
    return config.get("train_csv")


def _tuning_summary(valid: dict) -> None:
    tuned = {LABELS[name]: row["tuning"] for name, row in valid.items() if row.get("tuning")}
    if not tuned:
        return
    with st.expander("Optuna 탐색 결과"):
        st.caption("학습 데이터 내부에서 탐색한 설정입니다. 기본 설정이 채택된 모델에는 이 제안을 적용하지 않습니다.")
        st.dataframe(pd.DataFrame([
            {"후보": name, "교차 검증 표준화 RMSE": item["best_score"],
             "완료": item["completed_trials"], "중단": item["pruned_trials"],
             "제안한 학습 횟수": ", ".join(map(str, item["best_steps"])), "탐색 시간(초)": item["seconds"]}
            for name, item in tuned.items()
        ]), hide_index=True, width="stretch")
        st.caption("학습 횟수는 MLP의 에포크 수입니다. 아래에서 후보별 최적 설정을 확인하세요.")
        st.json({name: item["best_params"] for name, item in tuned.items()})
        details = [
            {"후보": name, "분할": i, "학습 행": f["fit_rows"], "검증 행": f["valid_rows"],
             "학습 오차": f["train_score"], "검증 오차": f["valid_score"],
             "검증 − 학습": f["valid_score"] - f["train_score"],
             "최적 횟수": ", ".join(map(str, f["steps"])),
             "실행 횟수": ", ".join(map(str, f["iterations"]))}
            for name, item in tuned.items() for i, f in enumerate(item.get("best_folds", []), 1)
        ]
        if details:
            st.caption("각 분할의 표준화 RMSE입니다. 검증 오차가 학습 오차보다 계속 크면 "
                       "과적합이나 데이터 분포 차이를 점검하세요.")
            st.dataframe(pd.DataFrame(details), hide_index=True, width="stretch")


def _metrics(run: Path, config: dict) -> None:
    metrics = data.read_json(run / "metrics.json")
    valid = metrics["validation"]
    winner = metrics.get("selected", metrics["winner"])
    pairs = metrics.get("setting_choices", {})
    chosen = LABELS[winner]
    if pairs:
        for name, pair in pairs.items():
            if winner == pair["adopted"]:
                setting = "기본 설정" if winner == pair["default"] else "튜닝 설정"
                chosen = f"{LABELS[name]} · {setting}"
    st.markdown(f"**선택 모델 · {chosen}**")
    if "compare_train_below" in config:
        st.caption(f"상한 미만은 정답이 {config['compare_train_below']:g} 미만인 학습 행만 사용합니다. "
                   "모든 후보에 같은 검증 행과 전체 학습 표준편차를 적용합니다.")
    test = metrics["test"]["per_target"]
    if len(test) == 1:
        final = next(iter(test.values()))
        for col, key in zip(st.columns(3), ("mae", "rmse", "r2")):
            val = final[key]
            col.metric("최종 " + ("R²" if key == "r2" else key.upper()),
                       f"{val:.4f}" if val is not None else "계산 불가")
    repeats = len(valid[winner].get("fold_scores", []))
    st.caption((f"테스트를 뺀 데이터를 {repeats}번 나눠 검증한 표준화 RMSE의 기하평균이 " if repeats else
                "검증에서 출력별 표준화 RMSE의 평균이 ") + "낮은 모델을 선택합니다. 학습 평균은 비교 기준입니다.")
    if pairs:
        st.caption("같은 검증 데이터에서 튜닝 점수가 더 낮을 때만 채택합니다. 동점이면 기본 설정을 유지합니다.")
        st.dataframe(pd.DataFrame([
            {"모델": LABELS[name], "기본 점수": valid[pair["default"]]["score"],
             "튜닝 점수": valid[pair["tuned"]]["score"],
             "채택 설정": "기본 설정" if pair["adopted"] == pair["default"] else "튜닝 설정",
             "채택 점수": valid[pair["adopted"]]["score"]}
            for name, pair in pairs.items()
        ]), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame([
        {"모델": LABELS[name], "학습 행 수": values.get("train_rows"), "검증 평균 표준화 RMSE": values["score"],
         **({"분할별 점수": " / ".join(f"{s:.4g}" for s in values["fold_scores"])} if "fold_scores" in values else {}),
         "학습 시간(초)": values.get("seconds"), "학습 장치": ", ".join(values.get("devices", []))}
        for name, values in valid.items()
    ]), hide_index=True, width="stretch")
    _tuning_summary(valid)
    st.caption("테스트는 선택한 모델의 최종 평가입니다. 공정 적용 합격 여부는 별도 검증이 필요합니다.")
    rows = []
    for phase, models in [("검증", valid), ("테스트", {winner: metrics["test"]})]:
        for model, values in models.items():
            for target, m in values["per_target"].items():
                rows.append({"구간": phase, "모델": LABELS[model], "출력": target,
                             "단위": config.get("units", {}).get(target, ""),
                             "MAE": m["mae"], "RMSE": m["rmse"], "R²": m["r2"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for message in metrics["warnings"]:
        st.warning(message)
    with st.expander("저장된 학습 설정"):
        st.json(config)
        st.download_button("평가 결과 내려받기", (run / "metrics.json").read_bytes(),
                           "metrics.json", "application/json", on_click="ignore")


def _prediction(run: Path, config: dict) -> None:
    st.subheader("새 데이터 예측")
    st.caption("필수 입력 열 · " + ", ".join(config["numeric_inputs"] + config["categorical_inputs"]))
    upload = st.file_uploader("입력 CSV 선택", type=["csv"], key=f"csv_{run.name}")
    default = config.get("predict_csv")
    if default == "data/company_d/predict.csv":
        st.caption("기본 파일은 최종 평가 424건의 입력 재현용입니다. 새 파일은 센서 시계열을 먼저 집계한 뒤 올리세요.")
    if not upload and default:
        st.caption(f"파일을 선택하지 않으면 학습 설정의 {default} 파일을 사용합니다.")
    if not st.button("저장 모델로 예측", disabled=upload is None and not default, type="primary"):
        return
    with st.spinner("예측 중입니다."):
        if upload is None:
            result, warnings = process_prediction.predict(run)
        else:
            with TemporaryDirectory() as folder:
                path = Path(folder) / "predict.csv"
                path.write_bytes(upload.getvalue())
                result, warnings = process_prediction.predict(run, path)
    for message in warnings:
        st.warning(message)
    st.success(f"{len(result):,}행 예측 완료 · 입력 순서와 원래 출력 단위를 유지합니다.")
    if "path" in result.attrs:
        st.caption(f"저장 위치 · {result.attrs['path']}")
    st.dataframe(result, hide_index=True, width="stretch")
    csv = result.assign(**{PREDICTION_FLAG: True}).to_csv(index=False).encode("utf-8-sig")
    st.download_button("예측 CSV 내려받기", csv, "predictions.csv", "text/csv", on_click="ignore")


def render() -> None:
    source = None
    try:
        source = _training()
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        st.error(str(exc))

    st.divider()
    st.subheader("저장된 실행 결과")
    base = data.runs_dir()
    runs = sorted((p.parent for folder in ("process_prediction", "regression")
                   for p in (base / folder).glob("*/manifest.json")
                   if (p.parent / "metrics.json").is_file()),
                  key=lambda p: (p / "manifest.json").stat().st_mtime, reverse=True)
    if not runs:
        st.info("학습을 마치면 모델 비교 결과와 신규 예측 메뉴가 여기에 표시됩니다.")
        return
    try:
        sources = {}
        paths = {}
        for path in runs:
            try:
                key = path.name if path.parent.name == "process_prediction" else f"기존 · {path.name}"
                sources[key] = data.read_json(path / "manifest.json")["config"].get("train_csv")
                paths[key] = path
            except (OSError, ValueError, KeyError):
                continue
        if not sources:
            st.error("읽을 수 있는 공정 예측 실행 설정이 없습니다.")
            return
        names = sorted(sources, key=lambda key: sources[key] != source)
        name = st.selectbox("공정 예측 실행", names, key="process_prediction_run",
                            format_func=lambda key: f"{sources[key] or 'CSV'} · {key}")
        run = paths[name]
        manifest = data.read_json(run / "manifest.json")
        config = manifest["config"]
        if source and source != sources[name]:
            st.warning("위에서 선택한 학습용 CSV와 다른 실행입니다. 예측에는 아래 실행의 모델을 사용합니다.")
        if "dataset" in manifest:
            counts = manifest["dataset"]["split_counts"]
            st.caption(f"분할 방식 {config['split']['strategy']} · 학습 {counts['train']:,}행 · "
                       f"검증 {counts['valid']:,}행 · 테스트 {counts['test']:,}행")
        _metrics(run, config)
        _prediction(run, config)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        st.error(f"실행 결과 또는 입력 CSV를 확인하세요. {exc}")
