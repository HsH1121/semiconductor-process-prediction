import { useState } from "react";

/** 표 정렬 공용 부품. 총 어드민 기업 표와 실행 결과 표가 같이 쓴다. 표 스타일은 styles.css 의 `.data-table`. */
export interface SortState<K extends string> { key: K; asc: boolean }

/** 머리글을 누르면 그 열로 정렬하고, 같은 열을 다시 누르면 방향이 바뀐다. */
export function useSort<K extends string>(initial: SortState<K>) {
  const [sort, setSort] = useState<SortState<K>>(initial);
  const onSort = (key: K) => setSort((s) => ({ key, asc: s.key === key ? !s.asc : true }));
  return { sort, onSort };
}

/** null 은 방향과 관계없이 항상 맨 아래로 보낸다 (지표가 없는 실행이 맨 위에 오지 않게). */
export function sortRows<T, K extends string>(
  rows: T[], sort: SortState<K>, value: (row: T, key: K) => string | number | null,
): T[] {
  const dir = sort.asc ? 1 : -1;
  return [...rows].sort((a, b) => {
    const x = value(a, sort.key);
    const y = value(b, sort.key);
    if (x === null && y === null) return 0;
    if (x === null) return 1;
    if (y === null) return -1;
    if (typeof x === "number" && typeof y === "number") return dir * (x - y);
    return dir * String(x).localeCompare(String(y), "ko");
  });
}

/** 정렬 가능한 머리글. 위아래 삼각형을 항상 보이고 정렬 중인 방향만 강조한다 (모양·폭이 변하지 않는다). */
export function SortHead<K extends string>({ label, k, sort, onSort, num, center }: {
  label: string; k: K; sort: SortState<K>; onSort: (k: K) => void; num?: boolean; center?: boolean;
}) {
  const on = sort.key === k;
  const arrow = (
    <span className="sort-arrow" aria-hidden="true">
      <i className={on && sort.asc ? "on" : ""}>▲</i>
      <i className={on && !sort.asc ? "on" : ""}>▼</i>
    </span>
  );
  return (
    <th className={num ? "num" : center ? "col-center sortable" : undefined} aria-sort={on ? (sort.asc ? "ascending" : "descending") : "none"}>
      <button type="button" onClick={() => onSort(k)} title="눌러서 정렬"
        style={{ background: "none", border: 0, padding: 0, color: on ? "var(--accent)" : "inherit", font: "inherit",
          fontWeight: 600, cursor: "pointer" }}>
        {label}{arrow}
      </button>
    </th>
  );
}
