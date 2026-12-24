import { useQuery } from "@tanstack/react-query";
import { Navigate, NavLink, Outlet, Route, Routes } from "react-router-dom";
import { api, homeFor, type Role } from "./api";
import AdminPage from "./pages/Admin";
import ChangePasswordPage from "./pages/ChangePassword";
import FilesPage from "./pages/Files";
import LoginPage from "./pages/Login";
import NewReportPage from "./pages/NewReport";
import RunDetailPage from "./pages/RunDetail";
import RunsPage from "./pages/Runs";
import SignupPage from "./pages/Signup";
import SuperPage from "./pages/Super";
import { useLogout } from "./session";
import { ThemeToggle } from "./theme";

const ROLE_LABEL: Record<Role, string> = { super: "프로젝트 어드민", admin: "기업 어드민", member: "사용자" };

/** 로그인하지 않았거나 권한이 없으면 첫 화면(로그인)으로 보낸다. */
function Protected({ roles }: { roles: Role[] }) {
  const { data: me, isLoading } = useQuery({ queryKey: ["me"], queryFn: api.me });
  if (isLoading) return null;
  if (!me) return <Navigate to="/login" replace />;
  if (me.must_change_password) return <Navigate to="/change-password" replace />;
  if (!roles.includes(me.role)) return <Navigate to={homeFor(me)} replace />;
  return <Shell />;
}

function Shell() {
  const { data: me } = useQuery({ queryKey: ["me"], queryFn: api.me });
  const logout = useLogout();
  if (!me) return null;
  return (
    <>
      <header className="header">
        <div className="header-inner">
          <span className="logo">OSAF</span>
          <nav className="nav">
            {me.role !== "super" && <NavLink to="/runs">보고서</NavLink>}
            {me.role === "admin" && <NavLink to="/admin">사용자 승인</NavLink>}
            {me.role === "admin" && <NavLink to="/files">데이터·문서</NavLink>}
            {me.role === "super" && <NavLink to="/super">기업 관리</NavLink>}
          </nav>
          <div className="who">
            <span>
              {me.company_name ? `${me.company_name} · ` : ""}
              {me.username} ({ROLE_LABEL[me.role]})
            </span>
            <ThemeToggle />
            <button className="ghost small" onClick={logout}>로그아웃</button>
          </div>
        </div>
      </header>
      <main className="page">
        <Outlet />
      </main>
    </>
  );
}

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route path="/signup" element={<SignupPage />} />
      <Route path="/change-password" element={<ChangePasswordPage />} />
      <Route element={<Protected roles={["admin", "member"]} />}>
        <Route path="/runs" element={<RunsPage />} />
        <Route path="/runs/new" element={<NewReportPage />} />
        <Route path="/runs/:runId" element={<RunDetailPage />} />
      </Route>
      <Route element={<Protected roles={["admin"]} />}>
        <Route path="/admin" element={<AdminPage />} />
        <Route path="/files" element={<FilesPage />} />
      </Route>
      <Route element={<Protected roles={["super"]} />}>
        <Route path="/super" element={<SuperPage />} />
      </Route>
      <Route path="*" element={<Navigate to="/login" replace />} />
    </Routes>
  );
}
