import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api";
import Markdown from "../Markdown";

// 기업 사용자 화면에서는 모델을 설명하는 부분을 보여주지 않는다. 보고서 파일 자체는 그대로 둔다.
const HIDDEN_SECTIONS = ["데이터 요약", "Feature 설정", "성능 (", "입력 정보"];
const HIDDEN_LINES = ["- 모델 버전:", "- 데이터 파일 MD5:", "- 학습 데이터 파일 MD5:"];

function withoutModelInfo(text: string): string {
  let hidden = false;
  return text
    .split("\n")
    .filter((line) => {
      if (line.startsWith("## ")) hidden = HIDDEN_SECTIONS.some((t) => line.slice(3).startsWith(t));
      return !hidden && !HIDDEN_LINES.some((p) => line.startsWith(p));
    })
    .join("\n")
    .replace("전체는 `predictions.csv`", "전체는 '예측 결과 전체 내려받기'")
    .replace("예측값은 `predictions.csv`(is_prediction=True)에만 저장되고", "예측값은 실측값과 따로 저장되고");
}

/** 보고서 열람. 내용과 수치는 run 폴더의 보고서 파일에서 모델 설명만 뺀 것이다. */
export default function RunDetailPage() {
  const { runId = "" } = useParams();
  const { data, isLoading, error } = useQuery({ queryKey: ["run", runId], queryFn: () => api.run(runId) });
  const [tab, setTab] = useState<"pre" | "post">("pre");
  const report = data && (tab === "pre" ? data.pre_report : data.post_report);

  return (
    <>
      <div>
        <Link to="/runs">
          {/* 글꼴의 ← 는 가늘어서 직접 그린 굵은 화살표를 쓴다. */}
          <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true" style={{ verticalAlign: "-2px", marginRight: 6 }}>
            <path d="M0 8 7.5 1v4H16v6H7.5v4Z" />
          </svg>
          보고서 목록
        </Link>
        <h1>보고서</h1>
        <p className="muted">{runId}</p>
      </div>
      {isLoading && <div className="card empty">불러오는 중…</div>}
      {error && <div className="msg error" role="alert">{error.message}</div>}
      {data && (
        <>
          {data.has_predictions && (
            <div>
              <a className="button-link" href={`/api/runs/${encodeURIComponent(runId)}/predictions.csv`} download={`${runId}_predictions.csv`}>
                ⬇ 예측 결과 전체 내려받기 (CSV)
              </a>
            </div>
          )}
          <div className="tabs">
            <button className={tab === "pre" ? "small" : "small ghost"} aria-pressed={tab === "pre"} onClick={() => setTab("pre")}>
              사전 보고서
            </button>
            <button className={tab === "post" ? "small" : "small ghost"} aria-pressed={tab === "post"} onClick={() => setTab("post")}>
              사후 보고서
            </button>
          </div>
          <section className="card">
            {report ? (
              <Markdown text={withoutModelInfo(report)} images={data.wafer_maps} />
            ) : (
              <div className="empty">{tab === "pre" ? "사전 보고서가 없습니다." : "실측 비교(사후 보고서)가 아직 없습니다."}</div>
            )}
          </section>
        </>
      )}
    </>
  );
}
