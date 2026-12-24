"""측정 지점 값을 웨이퍼 모양(SVG)으로 그린다.

실제 좌표가 없는 데이터용 개략도다. 'spiral' 배치는 "번호가 클수록 외곽"(1번 = 중심)만
반영하며 각도·반경은 임의다. 그림에도 그렇게 적는다. 지점 사이 값은 보간하지 않는다.
"""
from __future__ import annotations

import math
from html import escape

import numpy as np

SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = ["#1b64be", "#6aabf1", "#efefef", "#ee8a8a", "#dc3c3d"]
NOTE = "개략도: 실제 좌표 비공개. 1번이 중심, 번호가 클수록 외곽 (각도·간격은 임의)"

_WAFER_R, _POINT_R, _DOT, _TURNS = 100.0, 86.0, 10.5, 2.2
_CELL_W, _CELL_H, _LABEL_W = 220, 236, 130


def spiral_positions(n: int) -> list[tuple[float, float]]:
    """웨이퍼 중심 기준 (x, y). 반경은 지점 번호에 따라 단조 증가한다."""
    out = []
    for i in range(n):
        s = math.sqrt(i / (n - 1)) if n > 1 else 0.0
        a = 2 * math.pi * _TURNS * s - math.pi / 2
        out.append((_POINT_R * s * math.cos(a), _POINT_R * s * math.sin(a)))
    return out


def _color(v: float, lo: float, hi: float, ramp: list[str]) -> str:
    t = 0.5 if hi <= lo else min(max((v - lo) / (hi - lo), 0.0), 1.0)
    x = t * (len(ramp) - 1)
    k = min(int(x), len(ramp) - 2)
    a, b = (np.array([int(c[j:j + 2], 16) for j in (1, 3, 5)]) for c in (ramp[k], ramp[k + 1]))
    return "#" + "".join(f"{int(round(c)):02x}" for c in a + (b - a) * (x - k))


def _ink(fill: str) -> str:
    r, g, b = (int(fill[j:j + 2], 16) for j in (1, 3, 5))
    return "#191919" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "#ffffff"


def _text(x: float, y: float, s: str, size: int = 12, fill: str = "#191919", anchor: str = "middle") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>'


def _wafer(cx: float, cy: float, values: np.ndarray, lo: float, hi: float, ramp: list[str]) -> list[str]:
    r = _WAFER_R
    # 아래쪽 노치가 있는 웨이퍼 외곽선
    out = [f'<path d="M {cx - 7} {cy + r - .3} L {cx} {cy + r - 9} L {cx + 7} {cy + r - .3} '
           f'A {r} {r} 0 1 0 {cx - 7} {cy + r - .3} Z" fill="#f9f9f9" stroke="#c2c2c2" stroke-width="1.5"/>']
    for i, ((dx, dy), v) in enumerate(zip(spiral_positions(len(values)), values), 1):
        ok = np.isfinite(v)
        fill = _color(float(v), lo, hi, ramp) if ok else "#ffffff"
        out.append(f'<g><title>지점 {i}: {f"{v:.3f}" if ok else "결측"}</title>'
                   f'<circle cx="{cx + dx:.1f}" cy="{cy + dy:.1f}" r="{_DOT}" fill="{fill}" stroke="#8a8a8a" stroke-width=".6"/>'
                   f'{_text(cx + dx, cy + dy + 3.5, str(i), 10, _ink(fill))}</g>')
    return out


def _legend(x: float, y: float, lo: float, hi: float, ramp: list[str], label: str, gid: str) -> list[str]:
    stops = "".join(f'<stop offset="{i / (len(ramp) - 1):.3f}" stop-color="{c}"/>' for i, c in enumerate(ramp))
    return [f'<defs><linearGradient id="{gid}">{stops}</linearGradient></defs>',
            _text(x, y - 6, label, 11, "#666666", "start"),
            f'<rect x="{x}" y="{y}" width="180" height="10" rx="2" fill="url(#{gid})" stroke="#c2c2c2" stroke-width=".5"/>',
            _text(x, y + 23, f"{lo:.2f}", 11, "#666666", "start"),
            _text(x + 180, y + 23, f"{hi:.2f}", 11, "#666666", "end")]


def render(title: str, columns: list[str], rows: list[tuple[str, list[np.ndarray]]],
           unit: str, error_column: int | None = None,
           error_limit: float | None = None) -> str:
    """rows: (행 이름, 열마다 지점 값). error_column 열은 0 중심 diverging 색을 쓴다.

    error_limit: 오차 색의 끝값(±). 넘는 값은 끝색으로 표시한다. 없으면 그림 안의 최대 |오차|.
    값 열은 모두 같은 색 범위를 써서 웨이퍼·예측·실측을 직접 비교할 수 있다.
    """
    vals = np.concatenate([v for _, cells in rows for j, v in enumerate(cells) if j != error_column])
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    lim = 0.0
    if error_column is not None:
        lim = error_limit or float(np.nanmax(np.abs(np.concatenate([c[error_column] for _, c in rows])))) or 1.0
    width = max(_LABEL_W + _CELL_W * len(columns), 560)
    height = 70 + _CELL_H * len(rows) + 80
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="sans-serif">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           _text(12, 22, title, 15, anchor="start"),
           _text(12, 40, NOTE, 11, "#666666", "start")]
    out += [_text(_LABEL_W + _CELL_W * j + _CELL_W / 2, 62, c, 13) for j, c in enumerate(columns)]
    for i, (name, cells) in enumerate(rows):
        cy = 70 + _CELL_H * i + _CELL_H / 2
        out += [_text(12, cy - 6 + 16 * k, part, 12, anchor="start") for k, part in enumerate(name.split("\n"))]
        for j, v in enumerate(cells):
            cx = _LABEL_W + _CELL_W * j + _CELL_W / 2
            if j == error_column:
                out += _wafer(cx, cy, v, -lim, lim, DIVERGING)
            else:
                out += _wafer(cx, cy, v, lo, hi, SEQUENTIAL)
    ly = height - 48
    out += _legend(12, ly, lo, hi, SEQUENTIAL, f"측정 값 (단위 {unit})", "seq")
    if error_column is not None:
        out += _legend(260, ly, -lim, lim, DIVERGING, "오차 = 예측 − 실측" + (" (범위 밖은 끝색)" if error_limit else ""), "div")
    return "\n".join(out + ["</svg>", ""])
