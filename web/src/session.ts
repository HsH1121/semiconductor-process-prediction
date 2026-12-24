import { useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { api } from "./api";

/**
 * 로그아웃: 서버 쿠키를 지우고, 화면의 로그인 상태를 즉시 비운 뒤 로그인 화면으로 간다.
 * queryClient.clear()만 쓰면 이미 화면에 붙어 있는 `me` 조회가 다시 요청하지 않아 화면이 그대로 남는다.
 */
export function useLogout() {
  const qc = useQueryClient();
  const nav = useNavigate();
  return async () => {
    try {
      await api.logout();
    } finally {
      qc.removeQueries({ predicate: (q) => q.queryKey[0] !== "me" }); // 이전 사용자의 데이터 제거
      qc.setQueryData(["me"], null);
      nav("/login", { replace: true });
    }
  };
}
