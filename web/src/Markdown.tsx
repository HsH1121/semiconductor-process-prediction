import type { ReactNode } from "react";

/**
 * run 보고서(osaf/reports.py)가 쓰는 문법만 그리는 작은 Markdown 렌더러:
 * 제목, 목록(들여쓰기 2칸 = 하위), 표, 인용, `코드`, <details>, 이미지.
 * HTML을 끼워 넣지 않으므로 보고서 속 문자열은 모두 글자로만 보인다.
 */
export default function Markdown({ text, images }: { text: string; images: Record<string, string> }) {
  return <div className="report">{blocks(text.split(/\r?\n/), images)}</div>;
}

const inline = (s: string): ReactNode[] =>
  s.split(/(`[^`]*`)/).map((part, i) => (part.startsWith("`") && part.length > 1 ? <code key={i}>{part.slice(1, -1)}</code> : part));

/** 표 한 줄을 칸으로 나눈다. `코드` 안의 |는 구분자가 아니다. */
const cells = (line: string) => (line.trim().slice(1, -1).match(/(`[^`]*`|[^|`]|`)+|(?<=\||^)(?=\||$)/g) ?? []).map((c) => c.trim());

const LIST = /^(\s*)- (.*)$/;

function blocks(lines: string[], images: Record<string, string>): ReactNode[] {
  const out: ReactNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const key = out.length;
    const heading = /^(#{1,4}) (.*)$/.exec(line);
    const image = /^!\[([^\]]*)\]\(([^)]+)\)$/.exec(line);
    const details = /^<details><summary>(.*)<\/summary>$/.exec(line);

    if (!line.trim()) {
      i++;
    } else if (heading) {
      const Tag = `h${heading[1].length}` as "h1" | "h2" | "h3" | "h4";
      out.push(<Tag key={key}>{inline(heading[2])}</Tag>);
      i++;
    } else if (details) {
      const end = lines.indexOf("</details>", i + 1);
      const stop = end < 0 ? lines.length : end;
      out.push(
        <details key={key}>
          <summary>{details[1]}</summary>
          {blocks(lines.slice(i + 1, stop), images)}
        </details>,
      );
      i = stop + 1;
    } else if (image) {
      const svg = images[image[2]];
      // <img>로 넣으면 SVG 안의 스크립트가 실행되지 않는다.
      out.push(
        svg ? (
          <div className="table-wrap" key={key}>
            <img alt={image[1]} src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`} />
          </div>
        ) : (
          <p className="muted" key={key}>{image[1]} 파일이 없습니다.</p>
        ),
      );
      i++;
    } else if (line.startsWith("|")) {
      const rows: string[] = [];
      while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
      const [head, rule = "", ...body] = rows;
      const align = cells(rule).map((c) => (c.endsWith(":") ? "num" : undefined));
      out.push(
        <div className="table-wrap" key={key}>
          <table>
            <thead>
              <tr>{cells(head).map((c, j) => <th className={align[j]} key={j}>{inline(c)}</th>)}</tr>
            </thead>
            <tbody>
              {body.map((r, k) => (
                <tr key={k}>{cells(r).map((c, j) => <td className={align[j]} key={j}>{inline(c)}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
    } else if (LIST.test(line)) {
      const items: { depth: number; text: string }[] = [];
      let m: RegExpExecArray | null;
      while (i < lines.length && (m = LIST.exec(lines[i]))) {
        items.push({ depth: m[1].length, text: m[2] });
        i++;
      }
      out.push(
        <ul key={key}>
          {items.map((it, k) => <li key={k} style={it.depth ? { marginLeft: it.depth * 10 } : undefined}>{inline(it.text)}</li>)}
        </ul>,
      );
    } else if (line.startsWith("> ")) {
      out.push(<blockquote key={key}>{inline(line.slice(2))}</blockquote>);
      i++;
    } else {
      out.push(<p key={key}>{inline(line)}</p>);
      i++;
    }
  }
  return out;
}
