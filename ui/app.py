"""OSAF 프로토타입 화면.

실행 (저장소 루트에서): python -m streamlit run ui/app.py
"""
from __future__ import annotations

import re
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from osaf import wafermap
from osaf.config import load_config
from osaf.experiment import PRED_PREFIX
from osaf.features import list_operators
from osaf.models import list_algorithms
from ui import data

# 검증된 범주 팔레트의 고정 순서. 색은 모델 이름(대상)을 따라간다.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PRED_COLOR, MEASURED_COLOR = PALETTE[0], PALETTE[1]


def show(fig: go.Figure, y_title: str, x_title: str = "", height: int = 360) -> None:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.12), yaxis_title=y_title, xaxis_title=x_title)
    st.plotly_chart(fig, width="stretch")


def lines(df: pd.DataFrame, colors: dict[str, str], y_title: str) -> None:
    fig = go.Figure()
    for name, g in df.groupby("모델", sort=False):
        fig.add_scatter(x=g["지점"], y=g["값"], name=name, mode="lines+markers",
                        line=dict(color=colors[name], width=2), marker=dict(size=8),
                        customdata=g["타깃"], hovertemplate="%{customdata}: %{y:.4g}")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(dtick=1)
    show(fig, y_title, "지점")


def wafer_layout(meta: dict) -> str | None:
    """run 설정의 지점 배치. layout 이 생기기 전 run 은 같은 회사의 현재 설정에서 가져온다."""
    layout = meta["config"]["targets"].get("layout")
    if layout:
        return layout
    for path in data.list_configs():
        cfg = load_config(path)
        if cfg.company == meta["config"]["company"] and cfg.targets.resolve() == meta["targets"]:
            return cfg.targets.layout
    return None


def show_wafers(prof: pd.DataFrame, meta: dict, title: str) -> None:
    pred = prof["예측"].to_numpy(float)
    names, cells, error_column = ["예측"], [pred], None
    if "실측" in prof:
        actual = prof["실측"].to_numpy(float)
        names, cells, error_column = ["예측", "실측", "오차"], [pred, actual, pred - actual], 2
    limit = meta["config"]["report"]["large_error_factor"] * meta["valid_metrics"]["model"]["overall"]["rmse"]
    # st.html 은 SVG 를 지우므로 st.image 를 쓴다.
    st.image(wafermap.render(title, names, [("", cells)], meta["config"]["targets"]["unit"],
                             error_column=error_column, error_limit=limit if error_column else None))


def selection_section(sel: dict) -> None:
    st.subheader("모델 후보 비교")
    st.caption(f"신규 구간을 뺀 {sel['rows']:,}행을 {len(sel['folds'])}번 나눠 모든 후보를 같은 행에서 검증했습니다. "
               "점수는 타깃별 RMSE를 표준편차로 나눈 평균이며 낮을수록 좋고, 1이면 평균만 예측한 수준입니다.")
    table = data.selection_frame(sel)
    digits = {c: "{:.4f}" for c in table.columns if c == "점수" or c.startswith("분할")}
    st.dataframe(table.style.format({**digits, "RMSE 평균": "{:.4g}", "시간(초)": "{:.0f}"}), hide_index=True, width="stretch")


def metric_section(metrics: dict, targets: list[str]) -> None:
    colors = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(metrics)}
    table = data.metrics_frame(metrics)
    if "model" in metrics:
        o = metrics["model"]["overall"]
        a, b, c = st.columns(3)
        a.metric("MAE (본 모델)", f"{o['mae']:.4g}")
        b.metric("RMSE (본 모델)", f"{o['rmse']:.4g}")
        c.metric("R² (본 모델)", f"{o['r2']:.3f}")
    st.dataframe(table.style.format({"MAE": "{:.4g}", "RMSE": "{:.4g}", "R²": "{:.3f}"}),
                 hide_index=True, width="stretch")
    key = st.radio("지점별 지표", ["rmse", "mae", "r2"], horizontal=True,
                   format_func=str.upper, key=f"key_{id(metrics)}")
    per = data.per_target_frame(metrics, targets, key)
    lines(per, colors, key.upper())
    with st.expander("지점별 값 표"):
        st.dataframe(per.pivot(index="지점", columns="모델", values="값"), width="stretch")


@st.cache_data(show_spinner=False)
def summary_inputs(run_dir: str, created_at: str) -> dict | None:
    """한눈에 보기 입력: 신규·검증 구간의 예측/실측(웨이퍼×지점)과 지점별 기본 범위."""
    path = Path(run_dir)
    meta = data.read_json(path / "metadata.json")
    measured = data.load_run_measured(meta)
    if measured is None:
        return None
    pred = data.pred_matrix(data.load_predictions(path), meta)
    valid = data.load_valid_predictions(path)
    valid = None if valid is None else data.pred_matrix(valid, meta)
    lo, hi = data.train_range(measured, meta)
    return {"pred": pred, "actual": data.measured_matrix(measured, meta, pred.index),
            "valid_pred": valid,
            "valid_actual": None if valid is None else data.measured_matrix(measured, meta, valid.index),
            "lo": lo, "hi": hi}


def pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def range_inputs(items: list[dict]) -> None:
    with st.expander("규격값 직접 입력"):
        st.caption("입력하면 그 항목의 모든 지점에 같은 상·하한을 적용합니다. 판정 가능 여부도 다시 계산합니다.")
        for it in items:
            key = it["path"].name
            if st.checkbox(f"{it['label']} 규격값 사용", key=f"spec_{key}"):
                a, b = st.columns(2)
                lo = a.number_input(f"{it['label']} 하한", value=float(it["lo"].median()), format="%.6g", key=f"lo_{key}")
                hi = b.number_input(f"{it['label']} 상한", value=float(it["hi"].median()), format="%.6g", key=f"hi_{key}")
                it["lo"] = pd.Series(lo, index=it["meta"]["targets"])
                it["hi"] = pd.Series(hi, index=it["meta"]["targets"])


def point_detail(it: dict, wid) -> None:
    meta = it["meta"]
    targets = meta["targets"]
    x = list(range(1, len(targets) + 1))
    pred = it["pred"].loc[wid]
    mae = [meta["valid_metrics"]["model"]["per_target"][t]["mae"] for t in targets]
    flagged = data.out_of_range(it["pred"].loc[[wid]], it["lo"], it["hi"]).iloc[0]
    actual = it["actual"].loc[wid] if wid in it["actual"].index else None

    fig = go.Figure()
    for name, series in (("상한", it["hi"]), ("하한", it["lo"])):
        fig.add_scatter(x=x, y=series.values, name=name, mode="lines",
                        line=dict(color="#8a8a8a", width=1, dash="dash"), hovertemplate="%{y:.4g}")
    fig.add_scatter(x=x, y=pred.values, name="예측 (±검증 평균 오차)", mode="lines+markers",
                    line=dict(color=PRED_COLOR, width=2), marker=dict(size=8),
                    error_y=dict(type="data", array=mae, thickness=1), hovertemplate="%{y:.4g}")
    if it["trust_caution"] and flagged.any():
        where = [i for i, f in zip(x, flagged.values) if f]
        fig.add_scatter(x=where, y=pred[flagged].values, name="주의 지점", mode="markers",
                        marker=dict(symbol="diamond-open", size=16, color="#ec4647", line=dict(width=3)),
                        hovertemplate="%{y:.4g}")
    if actual is not None:
        fig.add_scatter(x=x, y=actual.values, name="실측", mode="lines+markers",
                        line=dict(color=MEASURED_COLOR, width=2), marker=dict(size=8), hovertemplate="%{y:.4g}")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(dtick=1)
    show(fig, f"{it['label']} (단위 {meta['config']['targets']['unit']})", "지점")

    def state(i: int, t: str) -> str:
        if pred[t] > it["hi"][t] or pred[t] < it["lo"][t]:
            if it["trust_caution"]:
                return "⚠️ 주의 " + ("▲ 높음" if pred[t] > it["hi"][t] else "▼ 낮음")
            return "확인 불가"
        return "✅ 정상" if it["trust_normal"] else "확인 불가"

    table = pd.DataFrame({
        "지점": x,
        "판정": [state(i, t) for i, t in zip(x, targets)],
        "예상값": [f"{pred[t]:.4g} ± {e:.2g}" for t, e in zip(targets, mae)],
        "정상 범위": [f"{it['lo'][t]:.4g} ~ {it['hi'][t]:.4g}" for t in targets],
    })
    if actual is not None:
        table["실측"] = [f"{actual[t]:.4g}" for t in targets]
    with st.expander("지점별 표", expanded=True):
        st.dataframe(table, hide_index=True, width="stretch")
    if wafer_layout(meta) == "spiral":
        with st.expander("웨이퍼 지도"):
            show_wafers(data.wafer_profile_from(pred, actual, targets), meta, f"{it['label']} · {wid}")


def pick_wafer(table_key: str, select_key: str, ids: list) -> None:
    """표에서 고른 행의 웨이퍼를 '지점별로 보기' 선택 상자에 반영한다."""
    rows = st.session_state[table_key]["selection"]["rows"]
    if rows:
        st.session_state[select_key] = ids[rows[0]]


def tab_glance(run_dir: Path, meta: dict, runs: list[Path]) -> None:
    if not (run_dir / "predictions.csv").exists():
        st.info("이 run에는 predictions.csv가 없습니다. '설정 · 실행' 탭에서 새로 실행하세요.")
        return
    related = data.related_runs(run_dir, runs)
    options = [label for label, _, _ in related]
    chosen = st.multiselect("판정에 넣을 요소", options, default=options, key=f"elements_{run_dir.name}")
    if not chosen:
        st.info("요소를 하나 이상 선택하세요.")
        return
    items = []
    for label, path, m in (r for r in related if r[0] in chosen):
        inputs = summary_inputs(str(path), m["created_at"])
        if inputs is None:
            st.warning("실측 데이터 파일이 없어 판정할 수 없습니다. 예측값은 '사전 예측' 탭에서 보세요.")
            return
        items.append({"label": label, "path": path, "meta": m, **inputs})

    st.markdown("**웨이퍼별 지점 판정** (계측 전 추정치)")
    st.caption("한 지점이라도 범위를 벗어나게 예측되면 '주의'입니다. "
               "정상 범위의 기본값은 지점별 학습 구간 실측의 5~95%이며 공정 규격이 아닙니다.")
    range_inputs(items)

    rows = []
    for it in items:
        d = None if it["valid_pred"] is None else data.detection(it["valid_pred"], it["valid_actual"], it["lo"], it["hi"])
        it["trust_caution"], it["trust_normal"] = data.trust(d)
        if d is None:
            st.info(f"{it['label']}: 검증 구간 예측이 없는 예전 run입니다. 다시 실행하면 판정 가능 여부를 계산합니다.")
        rows.append({
            "항목": it["label"],
            "검증: 이상을 잡은 비율": pct(d and d["recall"]),
            "검증: 주의가 맞은 비율": pct(d and d["precision"]),
            "'주의' 표시": "사용" if it["trust_caution"] else "안 함",
            "'정상' 표시": "사용" if it["trust_normal"] else "안 함",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"공통 기준: 주의가 {data.MIN_PRECISION:.0%} 이상 맞으면 '주의'를 사용하고, "
               f"이상의 {data.MIN_RECALL:.0%} 이상도 잡으면 '정상'을 사용합니다. 아니면 '확인 불가'입니다.")

    ids = items[0]["pred"].index
    flags = {}
    for it in items:
        f = data.out_of_range(it["pred"], it["lo"], it["hi"]).reindex(ids)
        flags[it["label"]] = f
    caution = pd.Series(False, index=ids)
    for it in items:
        if it["trust_caution"]:
            caution |= flags[it["label"]].any(axis=1)
    normal_ok = all(it["trust_normal"] for it in items)
    verdict = caution.map({True: "⚠️ 주의", False: "✅ 정상" if normal_ok else "확인 불가"})

    a, b, c = st.columns(3)
    a.metric("예측 웨이퍼", f"{len(ids):,}")
    b.metric("⚠️ 주의", f"{int(caution.sum()):,}")
    c.metric("✅ 정상" if normal_ok else "확인 불가", f"{int((~caution).sum()):,}")

    table = pd.DataFrame({"웨이퍼": ids, "판정": verdict.values})
    for it in items:
        label = it["label"]
        table[f"{label} 평균"] = [f"{v:.4g}" for v in it["pred"].reindex(ids).mean(axis=1)]
        if it["trust_caution"]:
            table[f"{label} 주의 지점"] = [
                ", ".join(str(i) for i, x in enumerate(row, 1) if x) or "-" for row in flags[label].values]
    only = st.toggle("주의 웨이퍼만 보기")
    view = table[table["판정"] == "⚠️ 주의"] if only else table
    if view.empty:
        st.info("주의 웨이퍼가 없습니다.")
        return
    ids_shown = view["웨이퍼"].tolist()
    select_key = f"glance_wafer_{run_dir.name}"
    # 표 내용이 바뀌면 행 번호가 달라지므로 key 에 보기 조건을 넣어 선택을 새로 시작한다.
    table_key = f"glance_table_{run_dir.name}_{only}_{'_'.join(chosen)}"
    st.caption("표 왼쪽의 칸을 누르면 아래 '지점별로 보기'에 그 웨이퍼가 나옵니다.")
    st.dataframe(view, hide_index=True, width="stretch", height=360, key=table_key,
                 selection_mode="single-row", on_select=partial(pick_wafer, table_key, select_key, ids_shown))

    st.subheader("지점별로 보기")
    idc = meta["config"]["dataset"]["id_column"]
    a, b = st.columns([2, 3])
    if st.session_state.get(select_key) not in ids_shown:
        st.session_state.pop(select_key, None)
    wid = a.selectbox(f"웨이퍼 ({idc})", ids_shown, key=select_key)
    label = b.radio("항목", [it["label"] for it in items], horizontal=True)
    point_detail(next(it for it in items if it["label"] == label), wid)

    st.subheader("신규 구간 실측 대조")
    st.caption("사후 확인용입니다. 위의 사용 여부는 이 결과가 아니라 검증 구간으로 정합니다. 건수는 웨이퍼×지점입니다.")
    rows = []
    for it in items:
        d = data.detection(it["pred"], it["actual"], it["lo"], it["hi"])
        rows.append({"항목": it["label"], "실제 이상": d["out"], "주의 표시": d["flagged"], "맞힘": d["hit"],
                     "이상을 잡은 비율": pct(d["recall"]), "주의가 맞은 비율": pct(d["precision"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def tab_overview(meta: dict) -> None:
    c, s, p = meta["config"], meta["split"], meta["profile"]
    model = meta.get("model") or c["model"]  # 예전 run 에는 학습한 모델 기록이 없다
    a, b, d, e = st.columns(4)
    a.metric("학습 행", f"{s['train_rows']:,}")
    b.metric("검증 행", f"{s['valid_rows']:,}")
    d.metric("신규(예측 대상)", f"{s['new_rows']:,}")
    e.metric("모델 입력 Feature", len(meta["feature_columns"]["model"]))
    st.markdown(
        f"- 모델 버전: `{meta['model_version']}`\n"
        f"- 본 모델: {model['algorithm']} `{model['params']}`{' (자동 튜닝)' if model.get('tuning') else ''}\n"
        f"- 실행 일시(UTC): {meta['created_at']}\n"
        f"- 타깃: {len(meta['targets'])}개 지점, 단위 {c['targets']['unit']}"
    )
    st.subheader("분할 구간")
    st.dataframe(pd.DataFrame(
        [{"구간": label, "행": s[f"{k}_rows"], "시작": (s[f"{k}_time"] or ["-", "-"])[0],
          "끝": (s[f"{k}_time"] or ["-", "-"])[1]}
         for k, label in (("train", "학습"), ("valid", "검증"), ("new", "신규"))]
    ), hide_index=True, width="stretch")
    st.subheader("데이터 요약 (학습 구간)")
    st.markdown(
        f"- 입력 컬럼 {p['input_columns']}개 (숫자 {p['numeric_inputs']}, "
        f"범주 {', '.join(p['categorical_inputs']) or '없음'})\n"
        f"- 결측이 있는 입력 컬럼 {p['columns_with_missing']}개, 50% 이상 결측 "
        f"{len(p['columns_missing_ge_50pct'])}개, 상수 컬럼 {len(p['constant_columns'])}개"
    )
    st.subheader("Feature 연산자")
    st.dataframe(pd.DataFrame(
        [{"순서": i, "연산자": o["name"], "파라미터": str(o["params"])}
         for i, o in enumerate(c["features"]["operators"], 1)]
    ), hide_index=True, width="stretch")
    llm = c.get("llm_proposal")
    if llm:
        st.caption(f"LLM 제안({llm['model']}, {llm['backend']})을 사람이 승인한 설정 · {llm['approved_at']}")
        st.dataframe(pd.DataFrame(llm["reasons"]), hide_index=True, width="stretch")
        if llm["rejected"]:
            st.markdown("거부된 제안")
            st.dataframe(pd.DataFrame(
                [{"연산자": r["name"], "파라미터": str(r["params"]), "이유": r["why"]} for r in llm["rejected"]]
            ), hide_index=True, width="stretch")
    st.subheader("Validator 로그")
    if meta["validation_issues"]:
        st.dataframe(pd.DataFrame(meta["validation_issues"]), hide_index=True, width="stretch")
    else:
        st.success("에러·경고 없음")
    for r in meta["row_filter_log"]:
        st.caption(f"학습·검증 제외: {r['column']} 규칙으로 {r['dropped']}행")


def tab_predictions(run_dir: Path, meta: dict) -> None:
    preds = data.load_predictions(run_dir)
    if preds is None:
        st.info("이 run에는 predictions.csv가 없습니다. '설정 · 실행' 탭에서 새로 실행하세요.")
        return
    st.caption("예측값은 계측 전 추정치이며 실측값이 아닙니다.")
    idc = meta["config"]["dataset"]["id_column"]
    tc = meta["config"]["dataset"]["time_column"]
    thr = meta["config"]["report"]["ood_min_features"]
    pc = [PRED_PREFIX + t for t in meta["targets"]]
    mp = preds[preds["predictor"] == "model"]

    summary = mp[[idc] + ([tc] if tc else []) + ["ood_input_count"]].copy()
    summary["예측 평균"] = mp[pc].mean(axis=1)
    summary["예측 최소"] = mp[pc].min(axis=1)
    summary["예측 최대"] = mp[pc].max(axis=1)
    summary["범위 밖 경고"] = summary["ood_input_count"] >= thr

    a, b = st.columns(2)
    a.metric("예측 웨이퍼", f"{len(mp):,}")
    b.metric(f"범위 밖 입력 {thr}개 이상", f"{int(summary['범위 밖 경고'].sum()):,}")

    only = st.checkbox("경고 웨이퍼만 보기")
    view = summary[summary["범위 밖 경고"]] if only else summary
    if view.empty:
        st.info("경고 웨이퍼가 없습니다.")
        return
    st.dataframe(view.rename(columns={"ood_input_count": "범위 밖 입력 수"}),
                 hide_index=True, width="stretch", height=260)

    wid = st.selectbox("웨이퍼 선택", view[idc].tolist())
    measured = data.load_run_measured(meta)
    prof = data.wafer_profile(preds, measured, meta, wid)
    if wafer_layout(meta):
        show_wafers(prof, meta, f"{idc} {wid}")
    fig = go.Figure()
    for name, color in (("예측", PRED_COLOR), ("실측", MEASURED_COLOR)):
        if name in prof:
            fig.add_scatter(x=prof["지점"], y=prof[name], name=name, mode="lines+markers",
                            line=dict(color=color, width=2), marker=dict(size=8),
                            hovertemplate="%{y:.4g}")
    fig.update_layout(hovermode="x unified", showlegend=True)
    fig.update_xaxes(dtick=1)
    show(fig, f"타깃 값 (단위 {meta['config']['targets']['unit']})", "지점")
    if "실측" not in prof:
        st.caption("실측 데이터 파일이 없어 예측만 표시합니다.")
    with st.expander("지점별 값 표"):
        st.dataframe(prof, hide_index=True, width="stretch")
    st.download_button("predictions.csv 내려받기", (run_dir / "predictions.csv").read_bytes(),
                       "predictions.csv", "text/csv")


def tab_post(run_dir: Path, meta: dict) -> None:
    path = run_dir / "post_metrics.json"
    if not path.exists():
        st.info("아직 사후 보고서가 없습니다.")
        if (run_dir / "predictions.csv").exists() and st.button("사후 보고서 생성"):
            code, out = data.run_cli("post-report", str(run_dir.resolve()))
            if code:
                st.error(out)
            else:
                st.rerun()
        return
    st.caption("신규 구간 실측과 사전 예측의 비교입니다.")
    metric_section(data.read_json(path), meta["targets"])
    cand_path = run_dir / "retrain_candidates.csv"
    if cand_path.exists():
        cand = pd.read_csv(cand_path)
        st.subheader("큰 오차 순 웨이퍼")
        st.dataframe(cand.drop(columns=meta["targets"]).sort_values("abs_err_max", ascending=False).head(50),
                     hide_index=True, width="stretch")
        st.caption(f"재학습 후보(실측값) {len(cand):,}행. 모델 교체는 사람 승인 후에만 합니다.")


def tab_reports(run_dir: Path) -> None:
    found = False
    for name, label in (("pre_report.md", "사전 보고서"), ("post_report.md", "사후 보고서")):
        text = data.read_text(run_dir / name)
        if text is None:
            continue
        found = True
        with st.expander(label):
            st.download_button(f"{name} 내려받기", text, name, "text/markdown", key=name)
            # 상대 경로 그림은 브라우저에서 깨지므로 본문에서 빼고 SVG 를 직접 그린다.
            st.markdown(re.sub(r"!\[[^\]]*\]\([^)]*\.svg\)", "", text), unsafe_allow_html=True)
            for svg in re.findall(r"!\[[^\]]*\]\((wafer_map_\w+\.svg)\)", text):
                if (content := data.read_text(run_dir / svg)) is not None:
                    st.image(content)
    if not found:
        st.info("보고서가 없습니다.")


def tab_execute() -> None:
    configs = data.list_configs()
    if not configs:
        st.info("configs/ 에 YAML 설정이 없습니다.")
        return
    cfg = st.selectbox("회사 설정", configs, format_func=lambda p: p.name)
    with st.expander("YAML 내용"):
        st.code(cfg.read_text(encoding="utf-8"), language="yaml")
    a, b = st.columns(2)
    check = a.button("설정·데이터 검사 (validate)", width="stretch")
    train = b.button("학습·예측 실행 (run)", type="primary", width="stretch")
    if check or train:
        args = ("validate", str(cfg)) if check else ("run", str(cfg), "--runs-dir", str(data.runs_dir()))
        with st.spinner("실행 중입니다. 학습은 1분 안팎, 후보를 비교하는 설정(selection)은 10분 넘게 걸릴 수 있습니다."):
            code, out = data.run_cli(*args)
        st.session_state["last_output"] = (code, out)
        if train and not code:
            st.session_state["pending_run"] = data.list_runs()[0]  # 새 run을 선택하도록
            st.rerun()
    if "last_output" in st.session_state:
        code, out = st.session_state["last_output"]
        (st.error if code else st.success)("실패" if code else "완료")
        st.code(out or "(출력 없음)")
    st.subheader("등록된 연산자")
    st.dataframe(pd.DataFrame(list_operators().items(), columns=["이름", "설명"]),
                 hide_index=True, width="stretch")
    st.caption("등록된 알고리즘: " + ", ".join(list_algorithms()))


def select_run(runs: list[Path], metas: dict[Path, dict]) -> Path:
    """사이드바에서 기업 -> 요소 -> 실행 결과 순으로 고른다."""
    groups, names = data.companies(), data.labels()
    company_of = {p: m["config"]["company"] for p, m in metas.items()}
    owner = {c: g for g, items in groups.items() for c in items}
    have = set(company_of.values())
    order = [c for items in groups.values() for c in items if c in have]
    order += sorted(have - set(order))
    # 예측 결과가 있는 항목을 앞에 둔다 (저장소 example_run 만 있는 항목이 기본 선택이 되지 않게).
    ready = {company_of[p] for p in runs if (p / "predictions.csv").exists()}
    order.sort(key=lambda c: c not in ready)

    pending = st.session_state.pop("pending_run", None)  # 방금 실행한 run 을 보여준다
    if pending in metas:
        c = company_of[pending]
        st.session_state["company_select"] = owner.get(c, c)
        st.session_state[f"item_{owner.get(c, c)}"] = c
        st.session_state[f"run_{c}"] = pending

    group = st.sidebar.selectbox("기업", list(dict.fromkeys(owner.get(c, c) for c in order)), key="company_select")
    item = st.sidebar.selectbox("요소", [c for c in order if owner.get(c, c) == group],
                                format_func=lambda c: names.get(c, c), key=f"item_{group}")
    found = [p for p in runs if company_of[p] == item]  # 최신 순
    key = f"run_{item}"
    if st.session_state.get(key) not in found:
        st.session_state[key] = next((p for p in found if (p / "predictions.csv").exists()), found[0])
    return st.sidebar.selectbox(
        "실행 결과 (run)", found, key=key,
        format_func=lambda p: f"{p.name} (저장소 예시)" if p.name == "example_run" else p.name)


def main() -> None:
    st.set_page_config(page_title="OSAF 프로토타입", layout="wide")
    st.title("OSAF — OpenSemi Agent Framework")

    runs = data.list_runs()
    run_dir = meta = None
    if runs:
        metas = {p: data.read_json(p / "metadata.json") for p in runs}
        run_dir = select_run(runs, metas)
        meta = metas[run_dir]
        c = meta["config"]
        st.sidebar.markdown(f"**{c['company']}** / {c['process']}")
        st.caption(f"데이터: {c['data_source']}")

    glance, *tabs = st.tabs(["한눈에 보기", "개요", "검증 성능", "사전 예측", "사후 진단", "보고서", "설정 · 실행"])
    with tabs[5]:
        tab_execute()
    if meta is None:
        with glance:
            st.info("실행 결과가 없습니다. '설정 · 실행' 탭에서 실행하세요.")
        return
    with glance:
        tab_glance(run_dir, meta, runs)
    with tabs[0]:
        tab_overview(meta)
    with tabs[1]:
        if meta.get("selection"):
            selection_section(meta["selection"])
            st.subheader("본 모델과 기준선")
        st.caption("검증 구간 성능 (지점 평균)")
        metric_section(meta["valid_metrics"], meta["targets"])
    with tabs[2]:
        tab_predictions(run_dir, meta)
    with tabs[3]:
        tab_post(run_dir, meta)
    with tabs[4]:
        tab_reports(run_dir)


main()
