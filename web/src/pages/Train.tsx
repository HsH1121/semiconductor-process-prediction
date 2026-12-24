import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";

/** 기업 어드민: 저장한 설정과 데이터셋을 골라 학습한다. */
export default function Train() {
  const client = useQueryClient();
  const configs = useQuery({ queryKey: ["train-configs"], queryFn: api.trainConfigs });
  const datasets = useQuery({ queryKey: ["admin-files", "datasets"], queryFn: () => api.files("datasets") });
  const dataFiles = (datasets.data?.files ?? []).filter((f) => /\.(csv|tsv|txt)$/i.test(f.name));

  const [config, setConfig] = useState("");
  const [picked, setPicked] = useState<string[]>([]);
  const train = useMutation({
    mutationFn: () => api.train({ config, datasets: picked }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["runs"] }),
  });
  const toggle = (name: string) => {
    setPicked(picked.includes(name) ? picked.filter((n) => n !== name) : [...picked, name]);
    train.reset();
  };

  return (
    <section className="card">
      <h2>학습</h2>
      <label>
        설정 <span className="muted">설정 초안 탭에서 저장한 것</span>
        <select value={config} onChange={(e) => { setConfig(e.target.value); train.reset(); }}>
          <option value="">선택하세요</option>
          {configs.data?.map((n) => <option key={n}>{n}</option>)}
        </select>
      </label>
      <div role="group" aria-label="데이터셋" style={{ margin: "12px 0" }}>
        <strong>데이터셋</strong>
        {dataFiles.map((f) => (
          <label key={f.name} className="check">
            <input type="checkbox" checked={picked.includes(f.name)} onChange={() => toggle(f.name)} />
            {f.name}
          </label>
        ))}
      </div>
      <p className="muted">새 실측 데이터는 기존 파일과 함께 고르면 합쳐서 다시 학습합니다. 최근 구간 일부는 평가용으로 남깁니다.</p>
      <div>
        <button disabled={!config || picked.length === 0 || train.isPending} onClick={() => train.mutate()}>
          {train.isPending ? "학습 중… (몇 분 걸릴 수 있습니다)" : "학습"}
        </button>
      </div>
      {configs.error && <div className="msg error" role="alert">{configs.error.message}</div>}
      {train.error && <div className="msg error" role="alert">{train.error.message}</div>}
      {train.data && (
        <div className="msg ok" role="status">
          학습을 마쳤습니다. <Link to={`/runs/${encodeURIComponent(train.data.run_id)}`}>결과 보기</Link>
        </div>
      )}
    </section>
  );
}
