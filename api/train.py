"""기업 어드민: 저장한 설정 + 데이터셋 -> 학습 (학습 버튼).

- 데이터셋을 여러 개 고르면 행을 이어 붙여 처음부터 다시 학습한다 (기존 데이터 + 새 실측).
- 학습할 때마다 새 실행 결과(run)가 생긴다. 기존 모델은 바꾸거나 지우지 않는다.
- 설정의 데이터 경로는 쓰지 않고, 화면에서 고른 우리 기업 보관함 파일로 바꿔 넣는다.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from osaf.config import CompanyConfig
from osaf.experiment import run
from osaf.loader import PREDICTION_FLAG
from osaf.validator import ConfigValidationError

from . import audit, drafts, files
from .config import runs_dir

_busy = threading.Lock()  # 학습은 한 번에 하나만


class TrainBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: str
    datasets: list[str] = Field(min_length=1, max_length=20)


def _config_dir(slug: str) -> Path:
    return files.files_dir() / slug / "configs"


def _merge(slug: str, names: list[str]) -> tuple[Path, dict]:
    """고른 데이터셋을 (학습에 쓸 파일, 읽기 옵션)으로 만든다. 2개 이상이면 새 파일로 합친다."""
    if len(set(names)) != len(names):
        raise HTTPException(422, "같은 데이터셋을 두 번 고를 수 없습니다.")
    paths = [drafts._file(slug, "datasets", n, drafts.DATA_EXT) for n in names]
    options = [drafts._read_options(p) for p in paths]
    frames = []
    for p, o in zip(paths, options):
        try:  # 값을 바꾸지 않고 옮기기 위해 모두 글자로 읽는다
            df = pd.read_csv(p, dtype=str, keep_default_na=False, **o)
        except (ValueError, pd.errors.ParserError) as e:
            raise HTTPException(422, f"데이터 파일을 읽지 못했습니다: {p.name}: {e}")
        if PREDICTION_FLAG in df.columns:
            raise HTTPException(422, f"예측 결과 파일은 학습 데이터로 쓸 수 없습니다: {p.name}")
        if frames and set(df.columns) != set(frames[0].columns):
            raise HTTPException(422, f"컬럼이 '{names[0]}'와 달라 합칠 수 없습니다: {p.name}")
        frames.append(df)
    if len(paths) == 1:
        return paths[0], options[0]
    folder = files.files_dir() / slug / "merged"  # 예측 화면이 학습 데이터를 다시 읽으므로 남겨 둔다
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.csv"
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    return out, {"sep": ",", "skiprows": 0, "encoding": "utf-8"}


def train(slug: str, body: TrainBody) -> Path:
    path = _config_dir(slug) / files._check_name(body.config)
    if path.suffix != ".yaml" or not path.is_file() or path.is_symlink():
        raise HTTPException(404, "설정을 찾을 수 없습니다.")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    company = str(raw.get("company", ""))
    if company != slug and not company.startswith(f"{slug}_"):
        raise HTTPException(404, "설정을 찾을 수 없습니다.")
    if raw.get("plugins"):
        raise HTTPException(422, "plugin을 쓰는 설정은 웹에서 학습할 수 없습니다.")
    data, options = _merge(slug, body.datasets)
    raw["dataset"] = {**raw["dataset"], "path": data.resolve().as_posix(), "read": options}
    try:
        return run(CompanyConfig.model_validate(raw), runs_dir())
    except (ConfigValidationError, ValueError, TypeError, KeyError) as e:
        raise HTTPException(422, f"학습 실패: {str(e)[:1000]}")


def make_router(company_admin: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/api/admin/train")

    @router.get("/configs")
    def configs(user: Any = Depends(company_admin)) -> list[str]:
        found = [p for p in _config_dir(user.company_slug).glob("*.yaml") if p.is_file() and not p.is_symlink()]
        return [p.name for p in sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)]

    @router.post("", status_code=201)
    def start(body: TrainBody, user: Any = Depends(company_admin)) -> dict:
        if not _busy.acquire(blocking=False):
            raise HTTPException(409, "다른 학습이 진행 중입니다. 끝난 뒤 다시 누르세요.")
        try:
            run_dir = train(user.company_slug, body)
        finally:
            _busy.release()
        audit.log("model.train", user.username, slug=user.company_slug, run_id=run_dir.name,
                  config=body.config, datasets=body.datasets)
        return {"run_id": run_dir.name}

    return router
