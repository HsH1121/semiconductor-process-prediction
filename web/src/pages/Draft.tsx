import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api, type ColumnRole, type DraftSource } from "../api";

const ROLES: Record<ColumnRole, string> = {
  id: "웨이퍼 ID",
  time: "시간",
  group: "묶음 (lot)",
  target: "타깃 (예측할 값)",
  input: "입력",
  leakage: "누수 (공정 후에 앎)",
  exclude: "제외",
  unknown: "모름 (입력에서 뺌)",
};

/** 기업 어드민: 데이터셋 + 설명 문서 -> 컬럼 역할 초안 -> 사람 확인 -> YAML 저장. */
export default function Draft() {
  const datasets = useQuery({ queryKey: ["admin-files", "datasets"], queryFn: () => api.files("datasets") });
  const docs = useQuery({ queryKey: ["admin-files", "docs"], queryFn: () => api.files("docs") });
  const usable = (names: { name: string }[] | undefined, ext: RegExp) => (names ?? []).filter((f) => ext.test(f.name));
  const dataFiles = usable(datasets.data?.files, /\.(csv|tsv|txt)$/i);
  const docFiles = usable(docs.data?.files, /\.(md|txt)$/i);

  const [dataset, setDataset] = useState("");
  const [doc, setDoc] = useState("");
  const load = useMutation({ mutationFn: () => api.draftSource(dataset, doc) });

  return (
    <>
      <section className="card">
        <h2>1. 자료 선택</h2>
        <p className="muted">데이터셋과 데이터 설명 문서 탭에 올린 파일에서 고릅니다. 지금은 CSV·TSV 데이터와 .md·.txt 문서를 읽습니다.</p>
        <div className="row" style={{ margin: "12px 0" }}>
          <label>
            데이터셋
            <select value={dataset} onChange={(e) => { setDataset(e.target.value); load.reset(); }}>
              <option value="">선택하세요</option>
              {dataFiles.map((f) => <option key={f.name}>{f.name}</option>)}
            </select>
          </label>
          <label>
            설명 문서 <span className="muted">없어도 됩니다</span>
            <select value={doc} onChange={(e) => { setDoc(e.target.value); load.reset(); }}>
              <option value="">없음</option>
              {docFiles.map((f) => <option key={f.name}>{f.name}</option>)}
            </select>
          </label>
          <button disabled={!dataset || load.isPending} onClick={() => load.mutate()}>
            {load.isPending ? "읽는 중…" : "컬럼 읽기"}
          </button>
        </div>
        {load.error && <div className="msg error" role="alert">{load.error.message}</div>}
      </section>
      {load.data && <Editor key={load.submittedAt} dataset={dataset} source={load.data} />}
    </>
  );
}

function Editor({ dataset, source }: { dataset: string; source: DraftSource }) {
  const names = source.columns.map((c) => c.name);
  const [process, setProcess] = useState("");
  const [docText, setDocText] = useState(source.doc_text);
  const [aliases, setAliases] = useState<Record<string, string>>(() => Object.fromEntries(names.map((n) => [n, n])));
  const [consent, setConsent] = useState(false);
  const [roles, setRoles] = useState<Record<string, ColumnRole>>(() => Object.fromEntries(names.map((n) => [n, "unknown"])));
  const [reasons, setReasons] = useState<Record<string, string>>({});
  const [filter, setFilter] = useState<"all" | ColumnRole>("all");
  const [search, setSearch] = useState("");
  const [meta, setMeta] = useState({ data_source: "", unit: "", suffix: "", split: "time" as "time" | "group" });
  const [confirmed, setConfirmed] = useState(false);

  const body = () => ({
    dataset,
    process,
    doc_text: docText,
    send: names.map((name) => ({ name, alias: aliases[name] })),
  });
  const preview = useMutation({ mutationFn: () => api.draftPreview({ ...body(), consent: false }) });
  const suggest = useMutation({
    mutationFn: () => api.draftSuggest({ ...body(), consent }),
    onSuccess: (r) => {
      setRoles(Object.fromEntries(r.columns.map((c) => [c.name, c.role])));
      setReasons(Object.fromEntries(r.columns.map((c) => [c.name, c.reason])));
      setConfirmed(false);
    },
  });
  const save = useMutation({
    mutationFn: () =>
      api.draftSave({
        dataset,
        process,
        ...meta,
        unit: meta.unit || "미기재",
        roles: names.map((name) => ({ name, role: roles[name] })),
        confirmed,
      }),
  });

  // 보낼 내용이 바뀌면 미리보기와 동의를 다시 받는다.
  const changed = () => {
    preview.reset();
    setConsent(false);
  };
  const rename = (next: Record<string, string>) => {
    setAliases(next);
    changed();
  };
  const hideAll = () => {
    const width = String(names.length).length;
    rename(Object.fromEntries(names.map((n, i) => [n, `X${String(i + 1).padStart(width, "0")}`])));
  };
  const download = () => {
    if (!save.data) return;
    const url = URL.createObjectURL(new Blob([save.data.yaml], { type: "text/yaml" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = save.data.name;
    a.click();
    URL.revokeObjectURL(url);
  };

  const count = (r: ColumnRole) => names.filter((n) => roles[n] === r).length;
  const shown = source.columns.filter(
    (c) => (filter === "all" || roles[c.name] === filter) && c.name.toLowerCase().includes(search.toLowerCase()),
  );

  return (
    <>
      <section className="card">
        <h2>2. 외부로 보낼 내용</h2>
        <p className="muted">
          자동 제안을 쓰면 공정 이름, 설명 문서, 컬럼의 보낼 이름·자료형·결측 비율·고유값 수가 외부 LLM(Anthropic)에 전송됩니다.
          데이터 값은 보내지 않습니다. 쓰지 않고 아래 표에서 직접 지정해도 됩니다.
        </p>
        <label>
          공정 이름
          <input value={process} maxLength={100} placeholder="예: PVD_AlCu" onChange={(e) => { setProcess(e.target.value); changed(); }} />
        </label>
        <label>
          설명 문서 본문 <span className="muted">보내면 안 되는 내용은 지우세요</span>
          <textarea rows={8} value={docText} onChange={(e) => { setDocText(e.target.value); changed(); }} />
        </label>
        <div className="row" style={{ margin: "8px 0" }}>
          <button type="button" className="small ghost" onClick={hideAll}>컬럼 이름 모두 X01로 가리기</button>
          <button type="button" className="small ghost" onClick={() => rename(Object.fromEntries(names.map((n) => [n, n])))}>원래 이름으로</button>
          <button type="button" className="small ghost" disabled={!process || preview.isPending} onClick={() => preview.mutate()}>보낼 내용 보기</button>
        </div>
        <p className="muted">보낼 이름은 아래 표에서 하나씩 바꿀 수 있습니다. 이름을 가릴수록 제안이 부정확해집니다. 본문 속 컬럼 이름도 같이 바뀝니다.</p>
        {preview.error && <div className="msg error" role="alert">{preview.error.message}</div>}
        {preview.data && <pre className="preview">{preview.data.prompt}</pre>}
        <label className="check">
          <input type="checkbox" checked={consent} disabled={!preview.data} onChange={(e) => setConsent(e.target.checked)} />
          위 내용을 외부 LLM에 보내는 데 동의합니다.
        </label>
        <div><button disabled={!consent || suggest.isPending} onClick={() => suggest.mutate()}>
          {suggest.isPending ? "제안 받는 중… (몇 분 걸릴 수 있습니다)" : "자동 제안 받기"}
        </button></div>
        {suggest.error && <div className="msg error" role="alert">{suggest.error.message}</div>}
        {suggest.data && <div className="msg ok" role="status">제안을 받았습니다 ({suggest.data.model}). 아래 표에서 하나씩 확인하세요.</div>}
      </section>

      <section className="card">
        <h2>3. 컬럼 역할 확인</h2>
        <p className="muted">행 {source.rows.toLocaleString()}개, 컬럼 {names.length}개. 누수와 타깃은 반드시 직접 확인하세요.</p>
        <div className="row" style={{ margin: "8px 0" }}>
          <label>
            역할
            <select value={filter} onChange={(e) => setFilter(e.target.value as "all" | ColumnRole)}>
              <option value="all">전체 ({names.length})</option>
              {(Object.keys(ROLES) as ColumnRole[]).map((r) => <option key={r} value={r}>{ROLES[r]} ({count(r)})</option>)}
            </select>
          </label>
          <label>
            컬럼 검색
            <input value={search} onChange={(e) => setSearch(e.target.value)} />
          </label>
          <label>
            보이는 {shown.length}개 한꺼번에 지정
            <select value="" onChange={(e) => {
              const role = e.target.value as ColumnRole;
              setRoles({ ...roles, ...Object.fromEntries(shown.map((c) => [c.name, role])) });
              setConfirmed(false);
            }}>
              <option value="">선택</option>
              {(Object.keys(ROLES) as ColumnRole[]).map((r) => <option key={r} value={r}>{ROLES[r]}</option>)}
            </select>
          </label>
        </div>
        <div className="table-wrap tall">
          <table>
            <thead><tr><th>컬럼</th><th>자료형</th><th className="num">결측</th><th className="num">고유값</th><th>역할</th><th>근거</th><th>보낼 이름</th></tr></thead>
            <tbody>
              {shown.map((c) => (
                <tr key={c.name}>
                  <td>{c.name}</td>
                  <td>{c.type === "number" ? "숫자" : "문자"}</td>
                  <td className="num">{Math.round(c.missing * 100)}%</td>
                  <td className="num">{c.unique.toLocaleString()}</td>
                  <td>
                    <select aria-label={`${c.name} 역할`} value={roles[c.name]} onChange={(e) => {
                      setRoles({ ...roles, [c.name]: e.target.value as ColumnRole });
                      setConfirmed(false);
                    }}>
                      {(Object.keys(ROLES) as ColumnRole[]).map((r) => <option key={r} value={r}>{ROLES[r]}</option>)}
                    </select>
                  </td>
                  <td className="muted">{reasons[c.name]}</td>
                  <td><input aria-label={`${c.name} 보낼 이름`} value={aliases[c.name]} maxLength={100} onChange={(e) => rename({ ...aliases, [c.name]: e.target.value })} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <h2>4. 저장</h2>
        <div className="row" style={{ margin: "8px 0" }}>
          <label>
            데이터 출처 <span className="muted">보고서에 표시</span>
            <input value={meta.data_source} maxLength={300} onChange={(e) => setMeta({ ...meta, data_source: e.target.value })} />
          </label>
          <label>
            타깃 단위
            <input value={meta.unit} maxLength={30} placeholder="미기재" onChange={(e) => setMeta({ ...meta, unit: e.target.value })} />
          </label>
          <label>
            대상 구분자 <span className="muted">대상이 여러 개일 때. 예: rs</span>
            <input value={meta.suffix} maxLength={12} onChange={(e) => setMeta({ ...meta, suffix: e.target.value.toLowerCase().replace(/[^a-z0-9]/g, "") })} />
          </label>
          <label>
            분할 방식
            <select value={meta.split} onChange={(e) => setMeta({ ...meta, split: e.target.value as "time" | "group" })}>
              <option value="time">시간순</option>
              <option value="group">lot 단위</option>
            </select>
          </label>
        </div>
        <label className="check">
          <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
          타깃 {count("target")}개, 입력 {count("input")}개, 누수 {count("leakage")}개, 제외 {count("exclude") + count("unknown")}개를 확인했습니다.
        </label>
        <div><button disabled={!confirmed || !process || !meta.data_source || save.isPending} onClick={() => save.mutate()}>
          {save.isPending ? "검사 중…" : "검사하고 YAML 저장"}
        </button></div>
        {(!process || !meta.data_source) && <p className="muted">공정 이름과 데이터 출처를 입력해야 저장할 수 있습니다.</p>}
        {save.error && <div className="msg error" role="alert">{save.error.message}</div>}
        {save.data && (
          <>
            <div className="msg ok" role="status">{save.data.name} 저장. 학습은 위의 "학습" 탭에서 시작합니다.</div>
            {save.data.warnings.map((w) => <div key={w} className="msg note">{w}</div>)}
            <div><button type="button" className="small" onClick={download}>YAML 내려받기</button></div>
            <pre className="preview">{save.data.yaml}</pre>
          </>
        )}
      </section>
    </>
  );
}
