import { useMutation } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { ThemeToggle } from "../theme";

/** 기업 사용자 가입 신청. 바로 가입되지 않고 기업 어드민이 승인해야 로그인할 수 있다. */
export default function SignupPage() {
  const [code, setCode] = useState("");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [local, setLocal] = useState<string | null>(null);
  const [idOk, setIdOk] = useState<boolean | null>(null); // 아이디 중복 확인 결과

  const checkId = useMutation({
    mutationFn: () => api.checkUsername({ company_code: code, username }),
    onSuccess: (r) => setIdOk(r.available),
  });

  const signup = useMutation({ mutationFn: () => api.signup({ company_code: code, username, password }) });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (password !== confirm) return setLocal("비밀번호가 일치하지 않습니다.");
    setLocal(null);
    signup.mutate();
  };

  return (
    <div className="center">
      <div className="theme-corner"><ThemeToggle /></div>
      <div className="auth">
        <div>
          <span className="logo">OSAF</span>
          <h1 style={{ marginTop: 12 }}>가입 신청</h1>
          <p className="muted">기업 어드민이 승인하면 로그인할 수 있습니다.</p>
        </div>
        {signup.isSuccess ? (
          <div className="card">
            <div className="msg ok" role="status">{signup.data.message}</div>
            <Link to="/login">로그인 화면으로</Link>
          </div>
        ) : (
          <form className="card" onSubmit={submit}>
            <label>
              기업 인증 코드
              <input value={code} onChange={(e) => { setCode(e.target.value); setIdOk(null); }} placeholder="XXXXX"
                autoComplete="off" spellCheck={false} required />
            </label>
            <div className="row">
              <label>
                아이디 <span className="muted">영문·숫자·. _ - 3~32자</span>
                <input value={username} onChange={(e) => { setUsername(e.target.value); setIdOk(null); }}
                  autoComplete="username" minLength={3} maxLength={32} pattern="[A-Za-z0-9._\-]+" required />
              </label>
              <button type="button" className="ghost" disabled={!code || username.length < 3 || checkId.isPending}
                onClick={() => checkId.mutate()}>중복 확인</button>
            </div>
            {idOk !== null && (
              <div className={`msg ${idOk ? "ok" : "error"}`} role="status">
                {idOk ? "사용할 수 있는 아이디입니다." : "이미 사용 중인 아이디입니다."}
              </div>
            )}
            {checkId.error && <div className="msg error" role="alert">{checkId.error.message}</div>}
            <label>
              비밀번호 <span className="muted">10자 이상</span>
              <input type="password" value={password} onChange={(e) => setPassword(e.target.value)}
                autoComplete="new-password" minLength={10} required />
            </label>
            <label>
              비밀번호 확인
              <input type="password" value={confirm} onChange={(e) => setConfirm(e.target.value)}
                autoComplete="new-password" required />
            </label>
            {(local || signup.error) && <div className="msg error" role="alert">{local ?? signup.error?.message}</div>}
            <button type="submit" disabled={signup.isPending}>{signup.isPending ? "접수 중…" : "가입 신청"}</button>
          </form>
        )}
        {!signup.isSuccess && <p className="muted" style={{ textAlign: "center" }}><Link to="/login">로그인으로 돌아가기</Link></p>}
      </div>
    </div>
  );
}
