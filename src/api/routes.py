"""REST、MJPEG 與首頁路由。"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.config import PROJECT_ROOT, AnglerMode, Location, RoiPolygon
from src.events import DetectionEvent
from src.pipeline import Pipeline, StreamWorker, angler_stats, playback_stats

INDEX_HTML = PROJECT_ROOT / "web" / "index.html"
MJPEG_BOUNDARY = "frame"

router = APIRouter()


class HealthResponse(BaseModel):
    """服務健康狀態；有任一啟用中的串流未連線時為 degraded。"""

    status: str
    uptime_seconds: float
    mock_mode: bool
    providers: list[str]
    streams_connected: int
    streams_enabled: int


class PlaybackInfo(BaseModel):
    """影片檔的播放狀態。"""

    paused: bool
    position_seconds: float
    duration_seconds: float


class PlaybackRequest(BaseModel):
    """播放控制；省略的欄位維持不變。"""

    paused: bool | None = None
    position_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class StreamInfo(BaseModel):
    """串流資訊；url 已隱藏帳號密碼。"""

    id: str
    name: str
    url: str
    enabled: bool
    status: str
    fps: float
    capture_fps: float
    location: Location
    roi_polygons: list[RoiPolygon]
    playback: PlaybackInfo | None = None      # 只有影片檔才有
    mode: AnglerMode | None = None            # 只有釣客分析串流才有
    modes: list[AnglerMode] = []
    detect_seconds: float | None = None


class ModeRequest(BaseModel):
    """切換釣客分析模式。"""

    mode: AnglerMode


def get_pipeline(request: Request) -> Pipeline:
    """取得應用程式的 Pipeline。"""
    pipeline: Pipeline = request.app.state.pipeline
    return pipeline


PipelineDep = Annotated[Pipeline, Depends(get_pipeline)]


@router.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """回傳前端頁面。"""
    if not INDEX_HTML.is_file():
        raise HTTPException(404, "找不到 web/index.html；API 文件請見 /docs")
    return FileResponse(INDEX_HTML, media_type="text/html")


@router.get("/api/health")
async def health(pipeline: PipelineDep) -> HealthResponse:
    """回報服務與串流概況。"""
    workers = pipeline.workers.values()
    connected = sum(worker.status.value == "connected" for worker in workers)
    return HealthResponse(
        status="ok" if connected == len(workers) else "degraded",
        uptime_seconds=round(time.monotonic() - pipeline.started_at, 1),
        mock_mode=pipeline.config.model.mock_mode,
        providers=pipeline.detector.providers,
        streams_connected=connected,
        streams_enabled=len(workers),
    )


@router.get("/api/streams")
async def list_streams(pipeline: PipelineDep) -> list[StreamInfo]:
    """列出所有串流，包含停用中的串流。"""
    result: list[StreamInfo] = []
    for stream in pipeline.config.streams:
        worker = pipeline.workers.get(stream.id)
        result.append(
            StreamInfo(
                id=stream.id,
                name=stream.name or stream.id,
                url=stream.safe_url,
                enabled=stream.enabled,
                status=worker.status.value if worker else "disabled",
                fps=round(worker.fps, 1) if worker else 0.0,
                capture_fps=round(worker.capture_fps, 1) if worker else 0.0,
                location=stream.location,
                roi_polygons=stream.roi_polygons,
                playback=playback_stats(worker.playback) if worker else None,
                **(angler_stats(worker) if worker else {}),
            )
        )
    return result


async def _mjpeg_frames(worker: StreamWorker) -> AsyncIterator[bytes]:
    """產生 multipart 影像片段；客戶端較慢時自動跳到最新畫面。"""
    worker.viewers += 1
    try:
        seq = worker.jpeg_seq  # 從下一張新畫面開始，不送出先前留下的舊畫面
        while (item := await worker.next_jpeg(seq)) is not None:
            seq, data = item
            header = (
                f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                f"Content-Length: {len(data)}\r\n\r\n"
            )
            yield header.encode() + data + b"\r\n"
    finally:
        worker.viewers -= 1


def _get_worker(pipeline: Pipeline, stream_id: str) -> StreamWorker:
    """取得執行中的串流；停用回傳 409，不存在回傳 404。"""
    worker = pipeline.workers.get(stream_id)
    if worker is None:
        if any(stream.id == stream_id for stream in pipeline.config.streams):
            raise HTTPException(409, f"串流已停用：{stream_id}")
        raise HTTPException(404, f"找不到串流：{stream_id}")
    return worker


@router.put("/api/streams/{stream_id}/mode")
async def set_mode(stream_id: str, body: ModeRequest, pipeline: PipelineDep) -> ModeRequest:
    """切換即時辨識（live）或預先分析（replay）。"""
    worker = _get_worker(pipeline, stream_id)
    if worker.angler is None:
        raise HTTPException(409, "此串流未啟用釣客分析")
    try:
        worker.angler.set_mode(body.mode)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    return body


@router.put("/api/streams/{stream_id}/playback")
async def set_playback(
    stream_id: str, body: PlaybackRequest, pipeline: PipelineDep
) -> PlaybackInfo:
    """暫停、繼續或跳轉影片檔；超過片長時停在最後一格。所有觀看者共用同一播放進度。"""
    state = playback_stats(
        _get_worker(pipeline, stream_id).control(body.paused, body.position_seconds)
    )
    if state is None:
        raise HTTPException(409, "只有影片檔可以控制播放")
    return PlaybackInfo(**state)


@router.get("/api/streams/{stream_id}/mjpeg", response_class=StreamingResponse)
async def stream_mjpeg(stream_id: str, pipeline: PipelineDep) -> StreamingResponse:
    """以 MJPEG 輸出標註後的即時影像。"""
    worker = _get_worker(pipeline, stream_id)
    return StreamingResponse(
        _mjpeg_frames(worker),
        media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.get("/api/events")
async def list_events(
    pipeline: PipelineDep, limit: Annotated[int, Query(ge=1, le=1000)] = 50
) -> list[DetectionEvent]:
    """取得最近事件，由新到舊排列。"""
    return pipeline.store.recent(limit)
