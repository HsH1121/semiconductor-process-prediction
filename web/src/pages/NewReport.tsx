import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import ReportTabs from "../ReportTabs";

const quote = (v: string) => (/[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
const toCsv = (rows: string[][]) => rows.map((r) => r.map(quote).join(",")).join("\r\n") + "\r\n";

/** 새 사전 보고서 작성: 예측 대상을 고르고 입력값을 직접 쓰거나 CSV로 올린다. 모델은 대상별로 가장 최근에 학습한 것을 쓴다. */
export default function NewReportPage() {
  const nav = useNavigate();
  const qc = useQueryClient();
  const { data: runs } = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  // 예측 대상(run 설정의 company 값)마다 모델 하나. 목록은 최근 것이 앞이라 처음 만난 것이 최신이다.
  const models = (runs ?? []).filter((r, i, all) => r.can_predict && all.findIndex((o) => o.can_predict && o.company === r.company) === i);
  const [picked, setPicked] = useState("");
  const model = models.find((r) => r.company === picked) ?? models[0];
  const base = model?.run_id ?? "";
  const spec = useQuery({ queryKey: ["input-spec", base], queryFn: () => api.inputSpec(base), enabled: !!base });
  const [mode, setMode] = useState<"form" | "csv">("csv");
  const [wafers, setWafers] = useState<Record<string, string>[]>([{}]);
  const [file, setFile] = useState<File | null>(null);

  const create = useMutation({
    mutationFn: (csv: string) => api.createReport(base, csv),
    onSuccess: async (r) => {
      await qc.invalidateQueries({ queryKey: ["runs"] });
      nav(`/runs/${encodeURIComponent(r.run_id)}`);
    },
  });

  const s = spec.data;
  const columns = s ? [s.id_column, ...(s.time_column ? [s.time_column] : []), ...s.inputs] : [];
  const set = (i: number, column: string, value: string) =>
    setWafers((w) => w.map((row, k) => (k === i ? { ...row, [column]: value } : row)));

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (mode === "csv") {
      if (file) create.mutate(await file.text());
    } else {
      create.mutate(toCsv([columns, ...wafers.map((w) => columns.map((c) => w[c] ?? ""))]));
    }
  };

  const download = () => {
    const url = URL.createObjectURL(new Blob(["\ufeff" + toCsv([columns])], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "input_template.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <>
      <ReportTabs />
      <div>
        <h1>보고서 작성</h1>
        <p className="muted">계측 전 웨이퍼의 입력값을 넣으면 사전 보고서를 만듭니다.</p>
      </div>
      {runs && models.length === 0 && <div className="card empty">예측에 쓸 수 있는 학습 모델이 없습니다.</div>}
      {models.length > 0 && (
        <form className="card report-form" onSubmit={submit}>
          {models.length > 1 ? (
            <label>
              예측 대상
              <select value={model?.company} onChange={(e) => { setPicked(e.target.value); setWafers([{}]); setFile(null); create.reset(); }}>
                {models.map((r) => <option key={r.company} value={r.company}>{r.target}</option>)}
              </select>
            </label>
          ) : (
            <h2 style={{ margin: 0 }}>예측 대상: {model?.target}</h2>
          )}
          <div className="tabs" role="group" aria-label="입력 방식">
            <button type="button" className={mode === "csv" ? "small" : "small ghost"} aria-pressed={mode === "csv"} onClick={() => setMode("csv")}>CSV 파일</button>
            <button type="button" className={mode === "form" ? "small" : "small ghost"} aria-pressed={mode === "form"} onClick={() => setMode("form")}>직접 입력</button>
          </div>
          {spec.error && <div className="msg error" role="alert">{spec.error.message}</div>}
          {s && mode === "form" && (
            <>
              <p className="muted">
                입력 {s.inputs.length}개. 모르는 값은 비워 두면 결측으로 처리합니다. 인자가 많으면 CSV 파일이 편합니다.
              </p>
              {wafers.map((w, i) => (
                <fieldset key={i} style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 12, minWidth: 0 }}>
                  <legend className="muted">웨이퍼 {i + 1}</legend>
                  <div style={{ display: "grid", gap: 10, gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))", maxHeight: 420, overflowY: "auto", padding: 2 }}>
                    {columns.map((c) => (
                      <label key={c} style={{ alignContent: "end", overflowWrap: "anywhere" }}>
                        {c}
                        <input value={w[c] ?? ""} required={c === s.id_column} onChange={(e) => set(i, c, e.target.value)}
                          inputMode={c === s.id_column || c === s.time_column || s.categorical.includes(c) ? "text" : "decimal"} />
                      </label>
                    ))}
                  </div>
                  {wafers.length > 1 && (
                    <button type="button" className="ghost small" style={{ marginTop: 10 }} onClick={() => setWafers((x) => x.filter((_, k) => k !== i))}>삭제</button>
                  )}
                </fieldset>
              ))}
              <div><button type="button" className="ghost small" onClick={() => setWafers((x) => [...x, {}])}>웨이퍼 추가</button></div>
            </>
          )}
          {s && mode === "csv" && (
            <>
              <div><button type="button" className="download" onClick={download}>⬇ 입력 양식 내려받기</button></div>
              <label>
                입력 CSV <span className="muted">첫 줄은 컬럼 이름, 한 줄에 웨이퍼 한 장</span>
                <input type="file" accept=".csv,text/csv" required onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
              </label>
            </>
          )}
          {create.error && <div className="msg error" role="alert">{create.error.message}</div>}
          <div>
            <button type="submit" disabled={!s || create.isPending}>{create.isPending ? "만드는 중…" : "사전 보고서 만들기"}</button>
          </div>
        </form>
      )}
    </>
  );
}
