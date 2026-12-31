"""重訓流程的路由：標註、訓練包、匯入結果與切換模型。"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from src.api.routes import PipelineDep, get_worker, save_body
from src.config import PROJECT_ROOT
from src.training.models import ModelVersion
from src.training.scenes import FrameLabels
from src.training.service import ORIGINAL, TrainingService
from src.uploads import clean_name, remove_file

logger = logging.getLogger(__name__)

RETRAIN_HTML = PROJECT_ROOT / "web" / "retrain.html"
LABEL_HTML = PROJECT_ROOT / "training" / "label_template.html"
MAX_IMPORT_BYTES = 2 * 1024**3

router = APIRouter()


class StreamRequest(BaseModel):
    """以目前播放的影片為對象的操作。"""

    stream_id: str


class VersionRequest(BaseModel):
    """模型版本；``original`` 為設定檔中的模型。"""

    version: str

    @property
    def id(self) -> str | None:
        """版本編號，設定檔中的模型為 None。"""
        return None if self.version == ORIGINAL else self.version


class LabelsRequest(BaseModel):
    """各畫面的標註，以檔名為鍵。"""

    frames: dict[str, FrameLabels] = Field(max_length=5000)


def get_training(pipeline: PipelineDep) -> TrainingService:
    """取得重訓流程；此設定檔不支援時回傳 409。"""
    if pipeline.training is None:
        raise HTTPException(409, "目前的設定檔沒有釣客分析，無法使用重訓流程")
    return pipeline.training


TrainingDep = Annotated[TrainingService, Depends(get_training)]


@router.get("/retrain", include_in_schema=False)
async def retrain_page() -> FileResponse:
    """重訓流程頁面。"""
    return FileResponse(RETRAIN_HTML, media_type="text/html")


@router.get("/label/{scene_id}", include_in_schema=False)
def label_page(scene_id: str, training: TrainingDep) -> HTMLResponse:
    """標註頁面；與單檔標註工具共用同一份範本，差別是直接存到伺服器。"""
    scene = training.scenes.get(scene_id)
    if scene is None:
        raise HTTPException(404, "找不到這個場景")
    data = training.label_page(scene)
    if not data["frames"]:
        raise HTTPException(409, "這個場景還沒有可以標註的畫面，請先準備標註畫面")
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = LABEL_HTML.read_text(encoding="utf-8").replace("__DATA__", payload)
    return HTMLResponse(page, headers={"Cache-Control": "no-store"})


@router.get("/api/training")
def training_status(training: TrainingDep) -> dict[str, Any]:
    """場景、模型版本與背景工作的狀態。"""
    return training.status()


@router.post("/api/training/flags")
async def flag_frame(
    body: StreamRequest, pipeline: PipelineDep, training: TrainingDep
) -> dict[str, bool]:
    """將目前播放的畫面加入標註；已加入過時 ``added`` 為 False。"""
    worker = get_worker(pipeline, body.stream_id)
    frame = worker.latest_frame
    if worker.angler is None or frame is None:
        raise HTTPException(409, "目前沒有可以標記的畫面")
    added = await _run(training.flag, worker.video_source, frame)
    return {"added": added}


@router.post("/api/training/prepare", status_code=202)
async def prepare(
    body: StreamRequest, pipeline: PipelineDep, training: TrainingDep
) -> dict[str, Any]:
    """從目前的影片挑選畫面並產生初步的框。"""
    worker = get_worker(pipeline, body.stream_id)
    if worker.angler is None:
        raise HTTPException(409, "此串流未啟用釣客分析")
    if pipeline.analyzing:
        raise HTTPException(409, "預先分析或其他工作正在執行，請稍候")
    _start(training.start_prepare, worker.video_source)
    return await asyncio.to_thread(training.status)


@router.delete("/api/training/job")
async def cancel_job(training: TrainingDep) -> dict[str, Any]:
    """取消執行中的背景工作；已完成的部分會保留。"""
    await training.cancel()
    return await asyncio.to_thread(training.status)


@router.get("/api/training/scenes/{scene_id}/images/{file}.jpg")
def scene_image(scene_id: str, file: str, training: TrainingDep) -> FileResponse:
    """標註畫面。"""
    path = training.scenes.image_path(scene_id, file)
    if path is None:
        raise HTTPException(404, "找不到畫面")
    return FileResponse(path, media_type="image/jpeg")


@router.put("/api/training/scenes/{scene_id}/labels", status_code=204)
async def save_labels(scene_id: str, body: LabelsRequest, training: TrainingDep) -> None:
    """儲存人工修正的標註。"""
    await _run(training.scenes.save_labels, scene_id, body.frames)


@router.delete("/api/training/scenes/{scene_id}")
async def remove_scene(scene_id: str, training: TrainingDep) -> dict[str, Any]:
    """刪除場景與標註；無法復原。"""
    if training.busy:
        raise HTTPException(409, "還有工作在執行，請稍候再刪除")
    await _run(training.scenes.remove, scene_id)
    return await asyncio.to_thread(training.status)


@router.get("/api/training/package")
async def download_package(training: TrainingDep) -> FileResponse:
    """下載訓練包：所有場景已完成的標註，加上目前模型的 .pt。"""
    path, name = await _run(training.build_package)
    return FileResponse(
        path, media_type="application/zip", filename=name,
        background=BackgroundTask(remove_file, path),
    )


@router.put("/api/training/import")
async def import_zip(
    name: Annotated[str, Query(min_length=1, max_length=255)],
    request: Request,
    training: TrainingDep,
) -> dict[str, Any]:
    """匯入 Colab 的結果或先前的標註；匯入模型不會自動啟用。請求內容即為 zip 本身。"""
    directory = training.registry.directory
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"import-{uuid.uuid4().hex}.tmp"
    try:
        await save_body(request, path, MAX_IMPORT_BYTES)
        result = await _run(training.import_zip, path, clean_name(name))
    except ClientDisconnect as error:
        raise HTTPException(400, "上傳已取消") from error
    except OSError as error:
        logger.exception("無法匯入 zip")
        raise HTTPException(507, "無法儲存檔案，請確認磁碟空間") from error
    finally:
        await asyncio.to_thread(remove_file, path)
    kind = "version" if isinstance(result, ModelVersion) else "scene"
    return {"kind": kind, "id": result.id}


@router.post("/api/training/check", status_code=202)
async def check_version(
    body: VersionRequest, pipeline: PipelineDep, training: TrainingDep
) -> dict[str, Any]:
    """以驗證畫面實測指定版本，並和使用中的版本比較。"""
    if pipeline.analyzing:
        raise HTTPException(409, "預先分析或其他工作正在執行，請稍候")
    _start(training.start_check, body.id)
    return await asyncio.to_thread(training.status)


@router.put("/api/training/active")
async def activate(
    body: VersionRequest, pipeline: PipelineDep, training: TrainingDep
) -> dict[str, Any]:
    """啟用或退回某個模型版本，立即生效，不需重新啟動。"""
    try:
        await pipeline.use_models(body.id)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    return await asyncio.to_thread(training.status)


async def _run(function: Any, *args: Any) -> Any:
    """在執行緒中執行，並將使用者可以處理的問題轉為 409。"""
    try:
        return await asyncio.to_thread(function, *args)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


def _start(function: Any, *args: Any) -> None:
    """啟動背景工作；必須留在 event loop 執行緒。"""
    try:
        function(*args)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
