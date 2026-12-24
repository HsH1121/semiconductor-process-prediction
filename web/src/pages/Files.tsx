import { useState } from "react";
import AdminFiles from "./AdminFiles";
import Draft from "./Draft";
import Train from "./Train";

const SECTIONS = { datasets: "데이터셋", docs: "데이터 설명 문서", draft: "설정 초안", train: "학습" } as const;
type Section = keyof typeof SECTIONS;

/** 기업 어드민: 우리 기업의 데이터셋과 데이터 설명 문서. */
export default function FilesPage() {
  const [section, setSection] = useState<Section>("datasets");
  return (
    <>
      <div>
        <h1>데이터·문서</h1>
        <p className="muted">우리 기업의 데이터셋과 데이터 설명 문서를 등록합니다.</p>
      </div>
      <div className="tabs" role="group" aria-label="파일 종류">
        {(Object.keys(SECTIONS) as Section[]).map((s) => (
          <button key={s} className={section === s ? "small" : "small ghost"} aria-pressed={section === s} onClick={() => setSection(s)}>
            {SECTIONS[s]}
          </button>
        ))}
      </div>
      {section === "draft" ? <Draft /> : section === "train" ? <Train /> : <AdminFiles key={section} kind={section} />}
    </>
  );
}
