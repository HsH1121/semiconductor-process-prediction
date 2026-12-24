export type Role = "super" | "admin" | "member";

export interface User {
  id: number;
  username: string;
  role: Role;
  company_id: number | null;
  company_slug: string | null;
  company_name: string | null;
  must_change_password: boolean;
}

/** 로그인 직후 보낼 곳. 초기 비밀번호면 변경 화면이 먼저. */
export const homeFor = (u: User) =>
  u.must_change_password ? "/change-password" : u.role === "super" ? "/super" : "/runs";

export interface RunField {
  kind: "info" | "metric";
  key: string;
  label: string;
  value: string | number;
}

export interface RunSummary {
  run_id: string;
  company: string;
  process: string | null;
  created_at: string;
  model_version: string | null;
  targets: number;
  fields: RunField[]; // 목록 표에 그릴 항목. 무엇이 올지는 실행 결과에 따라 다르다
  valid: { mae: number | null; rmse: number | null; r2: number | null };
  has_predictions: boolean;
  target: string; // 무엇을 예측했는지 (두께, 비저항 등)
  has_pre_report: boolean;
  has_post_report: boolean;
  can_predict: boolean; // 이 학습 결과의 모델로 새 보고서를 만들 수 있는지
}

export interface InputSpec {
  id_column: string;
  time_column: string | null;
  inputs: string[];
  categorical: string[];
}

export interface RunDetail extends RunSummary {
  pre_report: string | null;
  post_report: string | null;
  wafer_maps: Record<string, string>; // 파일 이름 -> SVG 원문
}

export interface ManagedUser {
  id: number;
  username: string;
  role: Role;
  status: "pending" | "active" | "disabled";
  created_at: string;
}

export interface CompanyRow {
  id: number;
  slug: string;
  name: string;
  is_active: number;
  admins: number;
  members: number;
  code: string; // 기업 코드 원문
  suspended_at: string | null; // 정지한 시각 (정지 중일 때만)
  suspend_reason: string | null; // 정지 사유 (정지 중일 때만, 비웠으면 "사유 없음")
  created_at: string | null; // 등록 시각 (기록되기 전에 만든 기업은 가장 먼저 만든 계정의 시각, 없으면 null)
  delete_available_at: string | null; // 이 시각 이후에 삭제할 수 있다 (정지 중일 때만)
}

export type FileKind = "datasets" | "docs";

export interface FileList {
  files: { name: string; size: number; uploaded_at: string }[];
  extensions: string[];
  max_bytes: number;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export type ColumnRole = "id" | "time" | "group" | "target" | "input" | "leakage" | "exclude" | "unknown";
export interface DraftSource {
  columns: { name: string; type: "number" | "text"; missing: number; unique: number }[];
  rows: number;
  skiprows: number;
  doc_text: string;
}
export interface DraftSend {
  dataset: string;
  process: string;
  doc_text: string;
  send: { name: string; alias: string }[];
  consent: boolean;
}
export interface DraftSave {
  dataset: string;
  process: string;
  data_source: string;
  unit: string;
  suffix: string;
  split: "time" | "group";
  roles: { name: string; role: ColumnRole }[];
  confirmed: boolean;
}

async function request<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const res = await fetch(path, {
    ...init,
    credentials: "same-origin",
    headers: init?.json !== undefined ? { "Content-Type": "application/json" } : init?.headers,
    body: init?.json !== undefined ? JSON.stringify(init.json) : init?.body,
  });
  if (!res.ok) {
    let detail = "요청에 실패했습니다.";
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (res.status === 422) detail = "입력값을 확인하세요. (아이디 3자 이상, 비밀번호 10자 이상)";
    } catch {
      /* 본문이 JSON이 아니면 기본 메시지 */
    }
    throw new ApiError(res.status, detail);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

const filePath = (kind: FileKind, name?: string) =>
  `/api/admin/files/${kind}${name === undefined ? "" : `/${encodeURIComponent(name)}`}`;

const post = <T,>(path: string, json?: unknown) => request<T>(path, { method: "POST", json: json ?? {} });

export const api = {
  me: () => request<User>("/api/auth/me").catch((e) => (e instanceof ApiError && e.status === 401 ? null : Promise.reject(e))),
  login: (b: { company_code: string; username: string; password: string }) => post<User>("/api/auth/login", b),
  signup: (b: { company_code: string; username: string; password: string }) =>
    post<{ message: string }>("/api/auth/signup", b),
  logout: () => post<void>("/api/auth/logout"),
  runs: () => request<RunSummary[]>("/api/runs"),
  run: (id: string) => request<RunDetail>(`/api/runs/${encodeURIComponent(id)}`),
  inputSpec: (id: string) => request<InputSpec>(`/api/runs/${encodeURIComponent(id)}/input-spec`),
  createReport: (id: string, csv: string) => post<{ run_id: string }>(`/api/runs/${encodeURIComponent(id)}/predictions`, { csv }),
  adminUsers: () => request<ManagedUser[]>("/api/admin/users"),
  setStatus: (id: number, status: "active" | "disabled") => post(`/api/admin/users/${id}/status`, { status }),
  files: (kind: FileKind) => request<FileList>(filePath(kind)),
  uploadFile: (kind: FileKind, file: File) =>
    request(filePath(kind, file.name), {
      method: "PUT",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    }),
  deleteFile: (kind: FileKind, name: string) => request<void>(filePath(kind, name), { method: "DELETE" }),
  fileUrl: filePath,
  draftSource: (dataset: string, doc: string) =>
    request<DraftSource>(`/api/admin/drafts/source?${new URLSearchParams(doc ? { dataset, doc } : { dataset })}`),
  draftPreview: (b: DraftSend) => post<{ prompt: string }>("/api/admin/drafts/preview", b),
  draftSuggest: (b: DraftSend) =>
    post<{ model: string; columns: { name: string; role: ColumnRole; reason: string }[] }>("/api/admin/drafts/suggest", b),
  draftSave: (b: DraftSave) => post<{ name: string; yaml: string; warnings: string[] }>("/api/admin/drafts/save", b),
  trainConfigs: () => request<string[]>("/api/admin/train/configs"),
  train: (b: { config: string; datasets: string[] }) => post<{ run_id: string }>("/api/admin/train", b),
  companies: () => request<CompanyRow[]>("/api/super/companies"),
  generate: () => post<{ company_code: string; password: string }>("/api/super/generate"),
  suspendCompany: (slug: string, b: { name: string; password: string; reason?: string }) =>
    post(`/api/super/companies/${encodeURIComponent(slug)}/suspend`, b),
  restoreCompany: (slug: string, b: { password: string }) =>
    post(`/api/super/companies/${encodeURIComponent(slug)}/restore`, b),
  deleteCompany: (slug: string, b: { name: string; password: string }) =>
    post(`/api/super/companies/${encodeURIComponent(slug)}/delete`, b),
  reissueCode: (slug: string, b: { password: string }) =>
    post<{ slug: string; code: string }>(`/api/super/companies/${encodeURIComponent(slug)}/reissue-code`, b),
  checkCompany: (name: string) =>
    request<{ available: boolean }>(`/api/super/check-company?name=${encodeURIComponent(name)}`),
  checkUsername: (b: { company_code: string; username: string }) =>
    post<{ available: boolean }>("/api/auth/check-username", b),
  addCompany: (b: {
    slug?: string;
    name: string;
    company_code: string;
    admin_username: string;
    admin_password: string;
  }) => post<{ slug: string; name: string; admin_username: string }>("/api/super/companies", b),
  changePassword: (b: { current_password: string; new_password: string; new_username?: string }) =>
    post<User>("/api/auth/change-password", b),
};
