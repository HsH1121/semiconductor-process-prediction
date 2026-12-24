import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { api, homeFor } from "../api";
import { useLogout } from "../session";
import { ThemeToggle } from "../theme";

/** 발급받은 초기 비밀번호로 처음 로그인했을 때 나오는 화면. 바꾸기 전에는 다른 화면으로 갈 수 없다. */
export default function ChangePasswordPage() {
  const nav = useNavigate();
  const qc = useQueryClient();
  const logout = useLogout();
  const { data: me, isLoading } = useQuery({ queryKey: ["me"], queryFn: api.me });
  const [current, setCurrent] = useState("");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [local, setLocal] = useState<string | null>(null);

  const change = useMutation({
    mutationFn: () =>
      api.changePassword({
        current_password: current,
        new_password: password,
        ...(username && username !== me?.username ? { new_username: username } : {}),
      }),
    onSuccess: (user) => {
      qc.setQueryData(["me"], user);
      nav(homeFor(user), { replace: true });
    },
  });

  if (isLoading) return null;
  if (!me) return <Navigate to="/login" replace />;
  if (!me.must_change_password) return <Navigate to={homeFor(me)} replace />;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (password !== confirm) return setLocal("새 비밀번호가 일치하지 않습니다.");
    setLocal(null);
    change.mutate();
  };

  return (
    <div className="center">
      <div className="theme-corner"><ThemeToggle /></div>
      <div className="auth">
        <div>
          <span className="logo">OSAF</span>
          <h1 style={{ marginTop: 12 }}>비밀번호 설정</h1>
          <p className="muted">발급받은 초기 비밀번호입니다. 새 비밀번호를 설정해야 계속할 수 있습니다.</p>
        </div>
        <form className="card" onSubmit={submit}>
          <label>
            아이디 <span className="muted">바꾸려면 입력 (선택)</span>
            <input value={username} onChange={(e) => setUsername(e.target.value)} placeholder={me.username}
              autoComplete="username" minLength={3} maxLength={32} pattern="[A-Za-z0-9._\-]+" />
          </label>
          <label>
            현재(초기) 비밀번호
            <input type="password" value={current} onChange={(e) => setCurrent(e.target.value)}
              autoComplete="current-password" required />
          </label>
          <label>
            새 비밀번호 <span className="muted">10자 이상</span>
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)}
              autoComplete="new-password" minLength={10} required />
          </label>
          <label>
            새 비밀번호 확인
            <input type="password" value={confirm} onChange={(e) => setConfirm(e.target.value)}
              autoComplete="new-password" required />
          </label>
          {(local || change.error) && <div className="msg error" role="alert">{local ?? change.error?.message}</div>}
          <button type="submit" disabled={change.isPending}>{change.isPending ? "변경 중…" : "변경하고 계속"}</button>
        </form>
        <p className="muted" style={{ textAlign: "center" }}>
          <button className="ghost small" onClick={logout}>로그아웃</button>
        </p>
      </div>
    </div>
  );
}
