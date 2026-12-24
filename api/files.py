"""기업 어드민의 데이터셋·데이터 설명 문서 보관함.

- 파일은 data/company_files/<기업 식별자>/<종류>/ 에 저장한다 (OSAF_FILES_DIR로 변경). data/는 커밋되지 않는다.
- 기업은 토큰에서만 정한다 (요청으로 받지 않음). 올리기·목록·내려받기·삭제 모두 기업 어드민만 가능하다.
- 업로드 본문은 파일 바이트 그대로(application/octet-stream)다. 같은 이름은 덮어쓰지 않는다.
- 보관만 한다. 검색·외부 전송·학습 연결은 없다.
"""
from __future__ import annotations

import os
import re
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from .config import ROOT

Kind = Literal["datasets", "docs"]
EXTENSIONS: dict[str, tuple[str, ...]] = {
    "datasets": (".csv", ".tsv", ".txt", ".json", ".parquet", ".xlsx", ".zip"),
    "docs": (".pdf", ".md", ".txt", ".docx", ".pptx", ".xlsx"),
}
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.IGNORECASE)  # Windows 장치 이름
MAX_NAME = 120


def files_dir() -> Path:
    return Path(os.environ.get("OSAF_FILES_DIR") or ROOT / "data" / "company_files")


def max_bytes() -> int:
    return int(float(os.environ.get("OSAF_MAX_UPLOAD_MB", "200")) * 1024 * 1024)


def _check_name(name: str) -> str:
    """경로가 섞인 이름, 숨김 파일, Windows에서 만들 수 없는 이름을 거부한다."""
    if (not name or len(name) > MAX_NAME or _BAD_CHARS.search(name) or _RESERVED.match(name)
            or name[0] in ". " or name[-1] in ". "):
        raise HTTPException(422, "사용할 수 없는 파일 이름입니다.")
    return name


def _folder(slug: str, kind: str) -> Path:
    return files_dir() / slug / kind


def _existing(slug: str, kind: str, name: str) -> Path:
    path = _folder(slug, kind) / _check_name(name)
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "파일을 찾을 수 없습니다.")
    return path


def _info(path: Path) -> dict:
    st = path.stat()
    return {"name": path.name, "size": st.st_size,
            "uploaded_at": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()}


def make_router(company_admin: Callable[..., Any]) -> APIRouter:
    """권한 확인 의존성은 main에서 받는다 (순환 import 방지)."""
    router = APIRouter(prefix="/api/admin/files")

    @router.get("/{kind}")
    def list_files(kind: Kind, user: Any = Depends(company_admin)) -> dict:
        folder = _folder(user.company_slug, kind)
        items = [_info(p) for p in folder.glob("*")
                 if p.is_file() and not p.is_symlink() and not p.name.startswith(".")]  # .으로 시작 = 업로드 중
        return {"files": sorted(items, key=lambda f: f["uploaded_at"], reverse=True),
                "extensions": list(EXTENSIONS[kind]), "max_bytes": max_bytes()}

    @router.put("/{kind}/{name}", status_code=201)
    async def upload(kind: Kind, name: str, request: Request, user: Any = Depends(company_admin)) -> dict:
        # 이 Content-Type은 다른 사이트의 폼으로는 보낼 수 없다.
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "파일은 application/octet-stream으로 보내야 합니다.")
        _check_name(name)
        if Path(name).suffix.lower() not in EXTENSIONS[kind]:
            raise HTTPException(422, f"올릴 수 있는 형식: {', '.join(EXTENSIONS[kind])}")
        folder = _folder(user.company_slug, kind)
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / name
        duplicate = HTTPException(409, "같은 이름의 파일이 있습니다. 삭제한 뒤 다시 올리세요.")
        if dest.exists():
            raise duplicate
        limit = max_bytes()
        too_large = HTTPException(413, f"파일이 너무 큽니다. 최대 {limit // (1024 * 1024)} MB입니다.")
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            raise too_large
        tmp = folder / f".upload-{uuid.uuid4().hex}"
        try:
            size = 0
            with tmp.open("xb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise too_large
                    f.write(chunk)
            if size == 0:
                raise HTTPException(422, "빈 파일은 올릴 수 없습니다.")
            try:
                os.link(tmp, dest)  # 이미 있으면 실패한다 (rename은 OS에 따라 덮어씀)
            except FileExistsError:
                raise duplicate
        finally:
            tmp.unlink(missing_ok=True)
        return _info(dest)

    @router.get("/{kind}/{name}")
    def download(kind: Kind, name: str, user: Any = Depends(company_admin)) -> FileResponse:
        path = _existing(user.company_slug, kind, name)
        return FileResponse(path, filename=path.name, media_type="application/octet-stream",
                            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})

    @router.delete("/{kind}/{name}", status_code=204)
    def delete(kind: Kind, name: str, user: Any = Depends(company_admin)) -> None:
        _existing(user.company_slug, kind, name).unlink()

    return router
