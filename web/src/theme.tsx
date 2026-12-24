import { useState } from "react";

type Theme = "light" | "dark";
const KEY = "osaf-theme";

function initial(): Theme {
  const saved = localStorage.getItem(KEY);
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function apply(theme: Theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem(KEY, theme);
}

// 모듈을 불러오는 순간 적용해서 첫 화면이 깜빡이지 않게 한다.
apply(initial());

export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(() => document.documentElement.dataset.theme as Theme);
  const toggle = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    apply(next);
    setTheme(next);
  };
  return (
    <button className="ghost small" onClick={toggle} aria-label="화면 모드 전환">
      {theme === "dark" ? "라이트 모드" : "다크 모드"}
    </button>
  );
}
