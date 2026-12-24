import { useQuery } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import ReportTabs from "../ReportTabs";
import { api, type RunField, type RunSummary } from "../api";
import { SortHead, sortRows, useSort } from "../sortable";
import { formatTime as when } from "../time";

/** 1 이상은 소수 둘째, 그 아래는 셋째 자리. 0.01보다 작은 값(비저항·면저항)은 2.55×10⁻⁵처럼 지수로 줄여 쓴다. */
const num = (x: number) => {
  const size = Math.abs(x);
  if (size >= 1) return x.toFixed(2);
  if (size >= 0.01 || x === 0) return x.toFixed(3);
  const [mantissa, exp] = x.toExponential(2).split("e");
  return `${mantissa}×10${[...String(Number(exp))].map((c) => (c === "-" ? "⁻" : "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(c)])).join("")}`;
};
const show = (f: RunField) => (f.kind === "metric" && typeof f.value === "number" ? num(f.value) : f.value);

type ReportFilter = "all" | "pre" | "post" | "both";

/** 사전·사후·사전+사후는 서로 겹치지 않는다 (사전 = 사전만, 사후 = 사후만). */
const matchesReport = (r: RunSummary, f: ReportFilter) =>
  f === "all" || (r.has_pre_report === (f !== "post") && r.has_post_report === (f !== "pre"));

interface Column {
  key: string;
  label: string;
  width: number; // px. 표가 더 넓으면 비율대로 늘어난다
  value: (r: RunSummary) => string | number | null; // 정렬 기준. null이면 값 없음
  cell?: (r: RunSummary) => ReactNode; // 없으면 value를 그대로 보인다
  num?: boolean;
  center?: boolean;
  noSort?: boolean;
}

/** 보고서가 있으면 초록, 없으면 회색. 화면 읽기 도구에는 있음/없음을 알려 준다. */
function ReportBadge({ label, has }: { label: string; has: boolean }) {
  const text = `${label} 보고서 ${has ? "있음" : "없음"}`;
  return <span className={has ? "badge active" : "badge"} aria-label={text}>{label}</span>;
}

const field = (r: RunSummary, key: string) => r.fields.find((f) => f.key === key);

/**
 * 대상·생성 시각·보고서 여부·보고서 ID만 고정하고, 나머지 열은 서버가 보낸 항목으로 만든다.
 * 데이터 설명(info)이 모든 실행에서 같으면 열 대신 표 위 요약으로 보낸다.
 */
function layout(runs: RunSummary[]): { columns: Column[]; common: RunField[] } {
  const seen = new Map<string, RunField>();
  runs.forEach((r) => r.fields.forEach((f) => seen.has(f.key) || seen.set(f.key, f)));
  const common = [...seen.values()].filter(
    (f) => f.kind === "info" && runs.every((r) => field(r, f.key)?.value === f.value));
  const dynamic: Column[] = [...seen.values()].filter((f) => !common.includes(f)).map((f) => {
    const numeric = typeof f.value === "number";
    return {
      key: f.key, label: f.label, num: numeric, width: f.label.length > 8 ? 160 : 110,
      value: (r) => field(r, f.key)?.value ?? null,
      cell: (r) => { const v = field(r, f.key); return v ? show(v) : "-"; },
    };
  });
  const filled = (c: Column) => runs.filter((r) => field(r, c.key)).length;
  return {
    common,
    columns: [
      { key: "target", label: "대상", width: 110, center: true, noSort: true, value: (r) => r.target },
      { key: "created_at", label: "생성 시각", width: 130, center: true, value: (r) => r.created_at, cell: (r) => when(r.created_at) },
      { key: "report", label: "보고서 여부", width: 120, center: true, noSort: true, value: () => null,
        cell: (r) => (<>
        <ReportBadge label="사전" has={r.has_pre_report} />{" "}
        <ReportBadge label="사후" has={r.has_post_report} />
      </>) },
      { key: "run_id", label: "보고서 ID", width: 220, value: (r) => r.run_id,
        cell: (r) => <Link to={`/runs/${encodeURIComponent(r.run_id)}`}>{r.run_id}</Link> },
      // 여기부터는 항목 이름을 정해 두지 않고 데이터에서 읽는다. 값이 있는 실행이 많은 항목이 앞에 온다.
      ...[...dynamic].sort((a, b) => filled(b) - filled(a)),
    ],
  };
}

/** 수치는 서버가 run 파일에서 읽은 값을 그대로 보여 준다 (화면에서 계산하지 않는다). 정렬·검색은 보이는 순서만 바꾼다. */
export default function RunsPage() {
  const { data, isLoading, error } = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  const [query, setQuery] = useState("");
  const [report, setReport] = useState<ReportFilter>("all");
  const [target, setTarget] = useState(""); // "" = 전체
  const { sort, onSort } = useSort<string>({ key: "created_at", asc: false }); // 기본: 최근 실행이 위
  // 검색·필터로 열이 바뀌지 않게, 걸러내기 전의 전체 결과로 정한다.
  const { columns, common } = layout(data ?? []);
  const q = query.trim().toLowerCase();
  const targets = [...new Set((data ?? []).map((r) => r.target))].sort((a, b) => a.localeCompare(b, "ko"));
  const shown = sortRows(
    (data ?? []).filter((r) => matchesReport(r, report) && (!target || r.target === target)
      && (!q || [r.run_id, r.target].some((v) => v.toLowerCase().includes(q)))),
    sort, (r, k) => columns.find((c) => c.key === k)?.value(r) ?? null);

  return (
    <>
      <ReportTabs />
      <div>
        <h1>보고서</h1>
        <p className="muted">검증 구간 기준 지표입니다. 단위는 미기재, 공개 데이터 1건 또는 합성 데이터 기준 결과입니다.</p>
      </div>
      <section className="card">
        <h2>보고서 목록 {data && <span className="muted">{shown.length === data.length ? `${data.length}건` : `${shown.length} / ${data.length}건`}</span>}</h2>
        <div className="row filters" style={{ marginBottom: 12 }}>
          <label><span>검색</span>
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="보고서 ID·대상" />
          </label>
          <label style={{ flex: "0 0 140px", minWidth: 0 }}><span>대상</span>
            <select value={target} onChange={(e) => setTarget(e.target.value)}>
              <option value="">전체</option>
              {targets.map((t) => <option key={t} value={t}>{t}</option>)}
            </select>
          </label>
          <label style={{ flex: "0 0 140px", minWidth: 0 }}><span>보고서 여부</span>
            <select value={report} onChange={(e) => setReport(e.target.value as ReportFilter)}>
              <option value="all">전체</option><option value="pre">사전</option><option value="post">사후</option><option value="both">사전 + 사후</option>
            </select>
          </label>
        </div>
        {common.length > 0 && (
          <p className="muted" style={{ marginBottom: 12 }}>{common.map((f) => `${f.label} ${f.value}`).join(" · ")}</p>
        )}
        {isLoading && <div className="empty">불러오는 중…</div>}
        {error && <div className="msg error">{error.message}</div>}
        {data && data.length === 0 && <div className="empty">아직 보고서가 없습니다.</div>}
        {data && data.length > 0 && shown.length === 0 && <div className="empty">조건에 맞는 보고서가 없습니다.</div>}
        {shown.length > 0 && (
          <div className="table-wrap stable">
            <table className="data-table" style={{ minWidth: columns.reduce((sum, c) => sum + c.width, 0) }}>
              <colgroup>
                {columns.map((c) => <col key={c.key} style={{ width: c.width }} />)}
              </colgroup>
              <thead>
                <tr>
                  {columns.map((c) => c.noSort
                    ? <th key={c.key} className={c.center ? "col-center" : undefined}>{c.label}</th>
                    : <SortHead key={c.key} label={c.label} k={c.key} sort={sort} onSort={onSort} num={c.num} center={c.center} />)}
                </tr>
              </thead>
              <tbody>
                {shown.map((r) => (
                  <tr key={r.run_id}>
                    {columns.map((c) => (
                      <td key={c.key} className={c.num ? "num" : c.center ? "col-center" : undefined}>
                        {c.cell ? c.cell(r) : c.value(r) ?? "-"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
