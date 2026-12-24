import { NavLink } from "react-router-dom";

const TABS = [
  { to: "/runs", title: "보고서 목록", text: "만든 보고서를 찾아 읽습니다." },
  { to: "/runs/new", title: "보고서 작성", text: "입력값을 넣어 사전 보고서를 만듭니다." },
];

/** 보고서 화면 맨 위의 큰 탭. 사용자가 하는 일 두 가지를 바로 고를 수 있게 한다. */
export default function ReportTabs() {
  return (
    <nav className="report-tabs" aria-label="보고서">
      {TABS.map((t) => (
        <NavLink key={t.to} to={t.to} end>
          <strong>{t.title}</strong>
          <span>{t.text}</span>
        </NavLink>
      ))}
    </nav>
  );
}
