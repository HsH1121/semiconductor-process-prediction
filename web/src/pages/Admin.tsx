import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, type ManagedUser } from "../api";

const STATUS_LABEL = { pending: "승인 대기", active: "사용 중", disabled: "정지" } as const;
const ROLE_LABEL = { super: "프로젝트 어드민", admin: "기업 어드민", member: "사용자" } as const;
const FILTERS = ["all", "pending", "active", "disabled"] as const;
type Filter = (typeof FILTERS)[number];

type Action = { label: string; status: "active" | "disabled"; className: string; confirm?: string };

/** 상태별로 할 수 있는 일. 거절·정지는 되돌릴 수 있지만 바로 로그인이 막히므로 확인을 받는다. */
function actionsFor(u: ManagedUser): Action[] {
  if (u.role !== "member") return [];
  if (u.status === "pending")
    return [
      { label: "승인", status: "active", className: "small" },
      { label: "거절", status: "disabled", className: "small danger", confirm: `${u.username} 님의 가입 신청을 거절할까요?` },
    ];
  if (u.status === "active")
    return [{ label: "정지", status: "disabled", className: "small danger", confirm: `${u.username} 계정을 정지할까요? 로그인 중이면 바로 차단됩니다.` }];
  return [{ label: "복구", status: "active", className: "small ghost" }];
}

/** 자기 기업 사용자의 가입 신청을 승인·거절하고, 사용을 정지·복구한다. */
export default function AdminPage() {
  const qc = useQueryClient();
  const { data, isLoading, error } = useQuery({ queryKey: ["admin-users"], queryFn: api.adminUsers });
  const [filter, setFilter] = useState<Filter>("all");
  const [keyword, setKeyword] = useState("");
  const set = useMutation({
    mutationFn: (v: { id: number; status: "active" | "disabled"; done: string }) => api.setStatus(v.id, v.status),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["admin-users"] }),
  });

  const count = (f: Filter) => data?.filter((u) => f === "all" || u.status === f).length ?? 0;
  const pending = count("pending");
  const word = keyword.trim().toLowerCase();
  const rows = data?.filter(
    (u) => (filter === "all" || u.status === filter) && u.username.toLowerCase().includes(word),
  );

  const run = (u: ManagedUser, a: Action) => {
    if (a.confirm && !window.confirm(a.confirm)) return;
    set.mutate({ id: u.id, status: a.status, done: `${u.username}: ${a.label} 처리했습니다.` });
  };

  return (
    <>
      <div>
        <h1>사용자 관리</h1>
        <p className="muted">
          {!data ? "가입 신청을 승인하고 계정 상태를 관리합니다." : pending > 0 ? `승인 대기 ${pending}명` : "승인 대기 중인 신청이 없습니다."}
        </p>
      </div>
      <section className="card">
        <div className="row" style={{ marginBottom: 12 }}>
          <div className="tabs" role="group" aria-label="상태 필터">
            {FILTERS.map((f) => (
              <button
                key={f}
                className={filter === f ? "small" : "small ghost"}
                aria-pressed={filter === f}
                onClick={() => setFilter(f)}
              >
                {f === "all" ? "전체" : STATUS_LABEL[f]} {count(f)}
              </button>
            ))}
          </div>
          <label>
            아이디 검색
            <input value={keyword} onChange={(e) => setKeyword(e.target.value)} placeholder="아이디 일부 입력" />
          </label>
        </div>
        {isLoading && <div className="empty">불러오는 중…</div>}
        {(error || set.error) && <div className="msg error" role="alert">{(error ?? set.error)?.message}</div>}
        {set.isSuccess && <div className="msg ok" role="status">{set.variables.done}</div>}
        {rows && rows.length === 0 && <div className="empty">조건에 맞는 사용자가 없습니다.</div>}
        {rows && rows.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead><tr><th>아이디</th><th>구분</th><th>상태</th><th>신청일</th><th /></tr></thead>
              <tbody>
                {rows.map((u) => (
                  <tr key={u.id}>
                    <td>{u.username}</td>
                    <td>{ROLE_LABEL[u.role]}</td>
                    <td><span className={`badge ${u.status}`}>{STATUS_LABEL[u.status]}</span></td>
                    <td>{u.created_at.slice(0, 10)}</td>
                    <td className="actions">
                      {actionsFor(u).length === 0 && <span className="muted">-</span>}
                      {actionsFor(u).map((a) => (
                        <button key={a.label} className={a.className} disabled={set.isPending} onClick={() => run(u, a)}>
                          {a.label}
                        </button>
                      ))}
                    </td>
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
