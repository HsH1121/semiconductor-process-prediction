import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { api, type CompanyRow } from "../api";
import { copyText } from "../clipboard";
import { formatTime as when } from "../time";
import { SortHead, sortRows, useSort } from "../sortable";

interface Handoff { name: string; code: string; admin: string; password: string }

function CopyButton({ text, label = "복사" }: { text: string; label?: string }) {
  const [done, setDone] = useState<boolean | null>(null);
  const click = async () => {
    setDone(await copyText(text));
    setTimeout(() => setDone(null), 1500);
  };
  return (
    <button type="button" className="ghost small" onClick={click}>
      {done === null ? label : done ? "복사됨" : "복사 실패"}
    </button>
  );
}

/** 만든 직후에만 보이는 전달 정보. 서버는 코드·비밀번호를 다시 보여 주지 않는다. */
function HandoffCard({ h }: { h: Handoff }) {
  const [email, setEmail] = useState("");
  const url = `${window.location.origin}/login`;
  const all = [
    `[OSAF 계정 정보] ${h.name}`,
    `접속 주소: ${url}`,
    `기업 코드: ${h.code}`,
    `아이디: ${h.admin}`,
    `초기 비밀번호: ${h.password}  (첫 로그인에서 반드시 변경해야 합니다)`,
  ].join("\n");

  // 메일 프로그램을 여는 방식이라 서버는 이메일 주소를 받지도, 저장하지도, 메일을 보내지도 않는다.
  const mail = (subject: string, body: string) => {
    window.location.href = `mailto:${encodeURIComponent(email)}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
  };
  const rows: [string, string][] = [["기업 코드", h.code], ["아이디", h.admin], ["초기 비밀번호", h.password]];

  return (
    <div className="msg note" style={{ marginTop: 16, display: "grid", gap: 10 }} role="status">
      <strong>{h.name} 생성 완료. 아래 정보를 기업 어드민에게 전달하세요.</strong>
      <span className="muted">이 화면을 벗어나면 다시 볼 수 없습니다.</span>
      {rows.map(([label, value]) => (
        <div className="kv" key={label}>
          <span className="muted">{label}</span>
          <span className="code">{value}</span>
          <CopyButton text={value} />
        </div>
      ))}
      <div><CopyButton text={all} label="전체 복사" /></div>
      <div className="row" style={{ marginTop: 4 }}>
        <label>이메일로 전달
          <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="admin@company.com" />
        </label>
        <button type="button" className="ghost" disabled={!email}
          onClick={() => mail(`[OSAF] ${h.name} 기업 코드`, `접속 주소: ${url}\n기업 코드: ${h.code}\n\n아이디와 초기 비밀번호는 별도로 전달됩니다.`)}>
          코드 메일
        </button>
        <button type="button" className="ghost" disabled={!email}
          onClick={() => mail(`[OSAF] ${h.name} 계정 정보`, `아이디: ${h.admin}\n초기 비밀번호: ${h.password}\n\n첫 로그인에서 비밀번호를 반드시 변경해야 합니다. 기업 코드는 별도로 전달됩니다.`)}>
          아이디·비밀번호 메일
        </button>
      </div>
      <span className="muted">코드와 비밀번호는 서로 다른 메일이나 경로로 보내는 것을 권장합니다.</span>
    </div>
  );
}

type Mode = "reissue" | "suspend" | "restore" | "delete";

const NO_REASON = "사유 없음";
const reasonOf = (c: CompanyRow) => c.suspend_reason ?? NO_REASON;
/** 정지 사유 선택지. 맨 위가 기본(사유 없음), "기타"를 고르면 직접 쓴다. */
const REASONS = ["계약 종료", "보안 점검", "사용자 요청"] as const;
const OTHER = "__other";
const MAX_REASON = 10; // 서버(api/manage.py MAX_REASON)와 같아야 한다. 목록의 상태 배지 한 줄에 들어가는 길이

const MODES: Record<Mode, { label: string; needsName: boolean; danger: boolean; text: (c: CompanyRow) => string }> = {
  reissue: { label: "코드 재발급", needsName: false, danger: false,
    text: () => "새 기업 코드를 발급합니다. 이전 코드로는 이 기업의 누구도 로그인·가입할 수 없게 됩니다." },
  suspend: { label: "정지", needsName: true, danger: true,
    text: () => "정지하면 이 기업의 모든 계정이 로그인할 수 없고, 이미 로그인한 사람도 바로 로그아웃됩니다. 언제든 사용을 재개할 수 있습니다." },
  restore: { label: "사용 재개", needsName: false, danger: false,
    text: (c) => `정지를 풀어 이 기업이 다시 로그인할 수 있게 합니다. (정지 사유: ${reasonOf(c)})` },
  delete: { label: "삭제", needsName: true, danger: true,
    text: (c) => `정지 사유: ${reasonOf(c)}. 기업과 소속 계정 ${c.admins + c.members}개가 영구 삭제되며 되돌릴 수 없습니다. 올린 데이터셋·데이터 설명 문서도 함께 삭제됩니다. 실행 결과 파일은 지워지지 않고, 같은 이름·식별자는 다시 쓸 수 없습니다.` },
};


const modesFor = (c: CompanyRow): Mode[] => (c.is_active ? ["reissue", "suspend"] : ["restore", "delete"]);

/** 행 안에 바로 보이는 관리 버튼. 누르면 그 행 아래에 확인 칸이 펼쳐진다. */
function ManageButtons({ company, open, onPick }: { company: CompanyRow; open: Mode | null; onPick: (m: Mode | null) => void }) {
  return (
    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", justifyContent: "center" }}>
      {modesFor(company).map((m) => (
        <button key={m} type="button" className={open === m ? "small" : MODES[m].danger ? "small danger" : "small ghost"}
          aria-pressed={open === m} onClick={() => onPick(open === m ? null : m)}>{MODES[m].label}</button>
      ))}
    </div>
  );
}

/** 위험한 작업은 설명을 보여 주고, 기업명을 그대로 입력하고, 내 비밀번호를 다시 확인한다. */
function ManageForm({ company, mode, onDone, onClose }: {
  company: CompanyRow; mode: Mode; onDone: (msg: string, code: string | null) => void; onClose: () => void;
}) {
  const qc = useQueryClient();
  const [typed, setTyped] = useState("");
  const [pw, setPw] = useState("");
  const [choice, setChoice] = useState("");   // "" = 사유 없음, REASONS 중 하나, OTHER = 직접 입력
  const [other, setOther] = useState("");
  const reason = choice === OTHER ? other.trim() : choice; // 비어 있으면 서버가 "사유 없음"으로 저장
  const info = MODES[mode];

  const act = useMutation({
    mutationFn: async (): Promise<string | null> => {
      const s = company.slug;
      if (mode === "suspend") await api.suspendCompany(s, { name: typed, password: pw, reason });
      else if (mode === "restore") await api.restoreCompany(s, { password: pw });
      else if (mode === "delete") await api.deleteCompany(s, { name: typed, password: pw });
      else return (await api.reissueCode(s, { password: pw })).code;
      return null;
    },
    onSuccess: (code) => {
      qc.invalidateQueries({ queryKey: ["companies"] });
      onDone(`${company.name}: ${info.label} 처리했습니다.`, code);
    },
  });

  const waiting = mode === "delete" && !!company.delete_available_at && new Date(company.delete_available_at) > new Date();
  const nameOk = !info.needsName || typed.split(/\s+/).filter(Boolean).join(" ") === company.name;

  return (
    <form style={{ display: "grid", gap: 8, maxWidth: 520 }} onSubmit={(e) => { e.preventDefault(); act.mutate(); }}>
      <div className={`msg ${info.danger ? "error" : "note"}`}>{info.text(company)}</div>
      {waiting && (
        <div className="msg error" role="status">삭제는 {when(company.delete_available_at!)} 이후에 할 수 있습니다. (정지 후 대기 시간)</div>
      )}
      {mode === "suspend" && (
        <>
          <label>정지 사유
            <select value={choice} onChange={(e) => setChoice(e.target.value)}>
              <option value="">{NO_REASON}</option>
              {REASONS.map((r) => <option key={r} value={r}>{r}</option>)}
              <option value={OTHER}>기타 (직접 입력)</option>
            </select>
          </label>
          {choice === OTHER && (
            <label>사유 직접 입력 <span className="muted">비워 두면 "{NO_REASON}"으로 저장됩니다 · 최대 {MAX_REASON}자 ({other.trim().length}/{MAX_REASON})</span>
              <input value={other} maxLength={MAX_REASON} onChange={(e) => setOther(e.target.value)} autoComplete="off" autoFocus />
            </label>
          )}
        </>
      )}
      {info.needsName && (
        <label>확인을 위해 기업명 “{company.name}”을 그대로 입력
          <input value={typed} onChange={(e) => setTyped(e.target.value)} autoComplete="off" />
        </label>
      )}
      <label>내 비밀번호 확인
        <input type="password" value={pw} onChange={(e) => setPw(e.target.value)} autoComplete="current-password" />
      </label>
      {act.error && <div className="msg error" role="alert">{act.error.message}</div>}
      <div style={{ display: "flex", gap: 8 }}>
        <button type="submit" className={info.danger ? "danger" : undefined} disabled={act.isPending || !pw || !nameOk || waiting}>
          {act.isPending ? "처리 중…" : `${info.label} 실행`}
        </button>
        <button type="button" className="ghost" onClick={onClose}>취소</button>
      </div>
    </form>
  );
}

type SortKey = "name" | "code" | "created" | "status" | "members";
type StatusFilter = "all" | "active" | "suspended";

const sortValue = (c: CompanyRow, k: SortKey): string | number | null =>
  k === "members" ? c.members : k === "status" ? (c.is_active ? 0 : 1) : /* 오름차순이면 사용 중이 위 */ k === "code" ? c.code : k === "created" ? c.created_at : c.name;

const TABS = [{ id: "list", label: "기업 목록" }, { id: "register", label: "기업 등록" }] as const;

export default function SuperPage() {
  // 탭은 주소(?tab=)에 둬서 새로고침해도 유지된다. 입력 중인 폼과 방금 만든 전달 카드는 이 컴포넌트의 상태라 탭을 오가도 남는다.
  const [params, setParams] = useSearchParams();
  const tab = params.get("tab") === "register" ? "register" : "list";
  const goTab = (id: string) => setParams(id === "list" ? {} : { tab: id }, { replace: true });
  const qc = useQueryClient();
  const { data, isLoading, error } = useQuery({ queryKey: ["companies"], queryFn: api.companies });

  const [name, setName] = useState("");
  const [slug, setSlug] = useState("");
  const [code, setCode] = useState("");
  const [admin, setAdmin] = useState("");
  const [password, setPassword] = useState("");
  const [handoff, setHandoff] = useState<Handoff | null>(null);
  const [nameOk, setNameOk] = useState<boolean | null>(null); // 기업명 중복 확인 결과

  const checkName = useMutation({
    mutationFn: () => api.checkCompany(name.trim()),
    onSuccess: (r) => setNameOk(r.available),
  });

  const gen = useMutation({
    mutationFn: api.generate,
    onSuccess: (g, which: "code" | "password") => {
      if (which === "code") setCode(g.company_code);
      else setPassword(g.password);
    },
  });

  const create = useMutation({
    mutationFn: async (): Promise<Handoff> => {
      const g = !code || !password ? await api.generate() : null; // 비어 있는 것만 난수로 채운다
      const finalCode = code || g!.company_code;
      const finalPw = password || g!.password;
      const made = await api.addCompany({
        name, slug: slug || undefined, company_code: finalCode, admin_username: admin, admin_password: finalPw,
      });
      return { name: made.name, code: finalCode, admin, password: finalPw };
    },
    onSuccess: (h) => {
      setHandoff(h);
      setName(""); setSlug(""); setCode(""); setAdmin(""); setPassword(""); setNameOk(null);
      qc.invalidateQueries({ queryKey: ["companies"] });
    },
  });

  const submit = (e: FormEvent) => { e.preventDefault(); setHandoff(null); create.mutate(); };

  // 기업 목록 검색·정렬 (이름·코드에서 찾고, 머리글을 눌러 정렬)
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const { sort, onSort } = useSort<SortKey>({ key: "name", asc: true });
  const [openAct, setOpenAct] = useState<{ id: number; mode: Mode } | null>(null);
  const [notice, setNotice] = useState<{ msg: string; code: string | null } | null>(null);
  const q = query.trim().toLowerCase();
  const shown = sortRows(
    (data ?? []).filter((c) => (statusFilter === "all" || (statusFilter === "active") === !!c.is_active)
      && (!q || [c.name, c.code].some((v) => v.toLowerCase().includes(q)))),
    sort, sortValue);

  return (
    <>
      <div>
        <h1>기업 관리</h1>
      </div>

      <div className="tabs" role="tablist" aria-label="기업 관리">
        {TABS.map((t) => (
          <button key={t.id} type="button" role="tab" id={`tab-${t.id}`} aria-selected={tab === t.id} aria-controls={`panel-${t.id}`}
            className={tab === t.id ? "small" : "small ghost"} onClick={() => goTab(t.id)}>{t.label}</button>
        ))}
      </div>

      {tab === "register" && <section className="card" role="tabpanel" id="panel-register" aria-labelledby="tab-register">
        <h2>기업 추가</h2>
        <form onSubmit={submit} style={{ display: "grid", gap: 14 }}>
          <div className="row">
            <label>기업명
              <input value={name} onChange={(e) => { setName(e.target.value); setNameOk(null); }} placeholder="A사"
                required maxLength={64} />
            </label>
            <button type="button" className="ghost" disabled={!name.trim() || checkName.isPending}
              onClick={() => checkName.mutate()}>중복 확인</button>
          </div>
          {nameOk !== null && (
            <div className={`msg ${nameOk ? "ok" : "error"}`} role="status">
              {nameOk ? "사용할 수 있는 기업명입니다." : "이미 있는 기업명입니다."}
            </div>
          )}
          {checkName.error && <div className="msg error" role="alert">{checkName.error.message}</div>}
          <label>어드민 아이디
            <input value={admin} onChange={(e) => setAdmin(e.target.value)} autoComplete="off" minLength={3}
              maxLength={32} pattern="[A-Za-z0-9._\-]+" required />
          </label>
          <details>
            <summary className="muted" style={{ cursor: "pointer" }}>
              고급 설정 — 식별자·기업 코드·어드민 비밀번호 직접 지정 (비우면 모두 자동 생성)
            </summary>
            <div style={{ display: "grid", gap: 14, marginTop: 10 }}>
              <label>식별자 <span className="muted">비우면 기업명으로 자동 생성</span>
                <input value={slug} onChange={(e) => setSlug(e.target.value)} placeholder="company_a"
                  pattern="[a-z][a-z0-9_]{0,31}" title="영문 소문자로 시작, 소문자·숫자·밑줄" />
              </label>
              <div className="row">
                <label>기업 코드 <span className="muted">비우면 자동 생성</span>
                  <input className="code-input" value={code} onChange={(e) => setCode(e.target.value)} placeholder="XXXXX"
                    autoComplete="off" spellCheck={false} minLength={5} />
                </label>
                <button type="button" className="ghost" onClick={() => gen.mutate("code")} disabled={gen.isPending}>
                  생성
                </button>
              </div>
              <div className="row">
                <label>어드민 비밀번호 <span className="muted">비우면 자동 생성</span>
                  <input className="code-input" value={password} onChange={(e) => setPassword(e.target.value)}
                    autoComplete="off" spellCheck={false} minLength={10} />
                </label>
                <button type="button" className="ghost" onClick={() => gen.mutate("password")} disabled={gen.isPending}>
                  생성
                </button>
              </div>
            </div>
          </details>
          <div>
            <button type="submit" disabled={create.isPending}>{create.isPending ? "만드는 중…" : "기업 만들기"}</button>
          </div>
          {(create.error || gen.error) && <div className="msg error" role="alert">{(create.error ?? gen.error)?.message}</div>}
        </form>
        {handoff && <HandoffCard h={handoff} />}
      </section>}

      {tab === "list" && <section className="card" role="tabpanel" id="panel-list" aria-labelledby="tab-list">
        <h2>기업 목록 {data && <span className="muted">{shown.length === data.length ? `${data.length}곳` : `${shown.length} / ${data.length}곳`}</span>}</h2>
        <div className="row" style={{ marginBottom: 12 }}>
          <label>검색
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="기업명·코드" />
          </label>
          <label style={{ flex: "0 0 140px", minWidth: 0 }}>상태
            <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value as StatusFilter)}>
              <option value="all">전체</option><option value="active">사용 중</option><option value="suspended">정지</option>
            </select>
          </label>
        </div>
        {notice && (
          <div className="msg ok kv" role="status" style={{ margin: "16px 0" }}>
            {notice.msg}
            {notice.code && <>새 기업 코드 <span className="code" style={{ fontSize: 16 }}>{notice.code}</span> <CopyButton text={notice.code} /></>}
          </div>
        )}
        {isLoading && <div className="empty">불러오는 중…</div>}
        {error && <div className="msg error">{error.message}</div>}
        {data && data.length === 0 && <div className="empty">등록된 기업이 없습니다.</div>}
        {data && data.length > 0 && shown.length === 0 && <div className="empty">조건에 맞는 기업이 없습니다.</div>}
        {shown.length > 0 && (
          <div className="table-wrap stable">
            <table className="data-table company-table">
              <colgroup>
                <col style={{ width: "18%" }} /><col style={{ width: "15%" }} /><col style={{ width: "10%" }} />
                <col style={{ width: "20%" }} /><col style={{ width: "18%" }} /><col style={{ width: "19%" }} />
              </colgroup>
              <thead>
                <tr>
                  <SortHead label="기업명" k="name" sort={sort} onSort={onSort} />
                  <SortHead label="기업 코드" k="code" sort={sort} onSort={onSort} center />
                  <SortHead label="사용자 수" k="members" sort={sort} onSort={onSort} num />
                  <SortHead label="상태" k="status" sort={sort} onSort={onSort} center />
                  <SortHead label="등록 시각" k="created" sort={sort} onSort={onSort} center />
                  <th className="col-center">관리</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((c) => (
                  <Fragment key={c.id}>
                  <tr className={c.is_active ? undefined : "is-suspended"}>
                    <td>{c.name}{c.admins === 0 && <span className="badge disabled" style={{ marginLeft: 8 }} title="어드민이 없어 아무도 로그인할 수 없습니다">어드민 없음</span>}</td>
                    <td className="col-center">
                      <span className="code-cell"><span className="code" style={{ fontSize: 15 }}>{c.code}</span><CopyButton text={c.code} /></span>
                    </td>
                    <td className="num">{c.members}</td>
                    <td className="col-center">
                      {/* 정지 중이면 사유까지 한 줄로: "정지 (보안 점검)". 길면 말줄임, 정지 시각·전체 사유는 마우스를 올리면. */}
                      <span className={`badge ${c.is_active ? "active" : "disabled"}`}
                        style={{ display: "inline-block", maxWidth: "100%", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", verticalAlign: "middle" }}
                        title={c.is_active ? undefined : `정지 ${c.suspended_at ? when(c.suspended_at) : ""}\n사유: ${reasonOf(c)}`}>
                        {c.is_active ? "사용 중" : `정지 (${reasonOf(c)})`}
                      </span>
                    </td>
                    <td className="col-center" style={{ whiteSpace: "nowrap" }}>{c.created_at ? when(c.created_at, true) : "-"}</td>
                    <td className="col-center">
                      <ManageButtons company={c} open={openAct?.id === c.id ? openAct.mode : null}
                        onPick={(m) => { setNotice(null); setOpenAct(m ? { id: c.id, mode: m } : null); }} />
                    </td>
                  </tr>
                  {openAct?.id === c.id && (
                    <tr>
                      <td colSpan={6} className="expand">
                        <ManageForm key={`${c.id}-${openAct.mode}`} company={c} mode={openAct.mode}
                          onClose={() => setOpenAct(null)}
                          onDone={(msg, code) => { setOpenAct(null); setNotice({ msg, code }); }} />
                      </td>
                    </tr>
                  )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>}
    </>
  );
}
