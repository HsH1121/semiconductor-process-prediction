/** 시각 표기: 24시간제 `2026-12-22 09:33` (브라우저의 현지 시간). withSeconds 면 `09:33:12`. 길이가 늘 같아서 표 열 너비를 정하기 쉽다. */
export function formatTime(iso: string, withSeconds = false): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "-";
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}${withSeconds ? `:${p(d.getSeconds())}` : ""}`;
}
