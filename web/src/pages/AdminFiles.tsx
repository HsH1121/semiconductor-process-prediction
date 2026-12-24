import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef } from "react";
import { api, type FileKind } from "../api";

const TEXT: Record<FileKind, { title: string; help: string }> = {
  datasets: { title: "데이터셋", help: "우리 기업의 데이터 파일을 보관합니다. 올린 파일이 학습에 바로 쓰이지는 않습니다." },
  docs: { title: "데이터 설명 문서", help: "데이터셋의 컬럼과 공정을 설명하는 문서를 보관합니다." },
};

const size = (b: number) =>
  b >= 1024 * 1024 ? `${(b / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`;

/** 기업 어드민의 파일 보관함 (데이터셋·데이터 설명 문서 탭). */
export default function AdminFiles({ kind }: { kind: FileKind }) {
  const qc = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const key = ["admin-files", kind];
  const { data, isLoading, error } = useQuery({ queryKey: key, queryFn: () => api.files(kind) });
  const refresh = () => qc.invalidateQueries({ queryKey: key });

  const upload = useMutation({
    // 여러 파일은 하나씩 올린다. 실패하면 거기서 멈추고 어느 파일인지 알려 준다.
    mutationFn: async (files: File[]) => {
      for (const f of files) {
        if (data && f.size > data.max_bytes) throw new Error(`${f.name}: 최대 ${size(data.max_bytes)}까지 올릴 수 있습니다.`);
        try {
          await api.uploadFile(kind, f);
        } catch (e) {
          throw new Error(`${f.name}: ${(e as Error).message}`);
        }
      }
      return files.length;
    },
    onSettled: () => {
      if (input.current) input.current.value = "";
      return refresh();
    },
  });
  const remove = useMutation({ mutationFn: (name: string) => api.deleteFile(kind, name), onSuccess: refresh });
  const failed = error ?? upload.error ?? remove.error;

  return (
    <section className="card">
      <h2>{TEXT[kind].title}</h2>
      <p className="muted">{TEXT[kind].help}</p>
      <div className="row" style={{ margin: "12px 0" }}>
        <label>
          파일 올리기{data && ` (${data.extensions.join(", ")} · 파일당 ${size(data.max_bytes)} 이하)`}
          <input
            ref={input}
            type="file"
            multiple
            accept={data?.extensions.join(",")}
            disabled={!data || upload.isPending}
            onChange={(e) => {
              const files = Array.from(e.target.files ?? []);
              if (files.length) upload.mutate(files);
            }}
          />
        </label>
      </div>
      {upload.isPending && <div className="msg note" role="status">올리는 중…</div>}
      {upload.isSuccess && <div className="msg ok" role="status">{upload.data}개 파일을 올렸습니다.</div>}
      {failed && <div className="msg error" role="alert">{failed.message}</div>}
      {isLoading && <div className="empty">불러오는 중…</div>}
      {data && data.files.length === 0 && <div className="empty">아직 올린 파일이 없습니다.</div>}
      {data && data.files.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead><tr><th>파일 이름</th><th className="num">크기</th><th>올린 날</th><th /></tr></thead>
            <tbody>
              {data.files.map((f) => (
                <tr key={f.name}>
                  <td><a href={api.fileUrl(kind, f.name)} download={f.name}>{f.name}</a></td>
                  <td className="num">{size(f.size)}</td>
                  <td>{new Date(f.uploaded_at).toLocaleDateString("ko-KR")}</td>
                  <td className="actions">
                    <button
                      className="small danger"
                      disabled={remove.isPending}
                      onClick={() => window.confirm(`${f.name} 파일을 삭제할까요? 되돌릴 수 없습니다.`) && remove.mutate(f.name)}
                    >
                      삭제
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
