import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link, Navigate, useNavigate } from "react-router-dom";
import { api, homeFor } from "../api";
import { ThemeToggle } from "../theme";

/** 첫 화면. 기업 인증 코드 + 아이디 + 비밀번호. 프로젝트 어드민도 코드에 admin을 넣어 같은 화면에서 로그인한다. */
export default function LoginPage() {
  const nav = useNavigate();
  const qc = useQueryClient();
  const { data: me, isLoading } = useQuery({ queryKey: ["me"], queryFn: api.me });
  const [code, setCode] = useState("");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");

  const login = useMutation({
    mutationFn: () => api.login({ company_code: code, username, password }),
    onSuccess: (user) => {
      qc.setQueryData(["me"], user);
      nav(homeFor(user), { replace: true });
    },
  });

  if (!isLoading && me) return <Navigate to={homeFor(me)} replace />;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    login.mutate();
  };

  return (
    <div className="center">
      <div className="theme-corner"><ThemeToggle /></div>
      <div className="auth">
        <div>
          <span className="logo">OSAF</span>
          <h1 style={{ marginTop: 12 }}>로그인</h1>
          <p className="muted">기업 인증 코드, 아이디, 비밀번호를 입력하세요.</p>
        </div>
        <form className="card" onSubmit={submit}>
          <label>
            기업 인증 코드
            <input value={code} onChange={(e) => setCode(e.target.value)} placeholder="XXXXX"
              autoComplete="off" spellCheck={false} required />
          </label>
          <label>
            아이디
            <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required />
          </label>
          <label>
            비밀번호
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)}
              autoComplete="current-password" required />
          </label>
          {login.error && <div className="msg error" role="alert">{login.error.message}</div>}
          <button type="submit" disabled={login.isPending}>{login.isPending ? "확인 중…" : "로그인"}</button>
        </form>
        <p className="muted" style={{ textAlign: "center" }}>
          계정이 없나요? <Link to="/signup">가입 신청</Link>
        </p>
      </div>
    </div>
  );
}
