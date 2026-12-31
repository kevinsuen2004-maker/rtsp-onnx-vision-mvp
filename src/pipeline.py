"""串接擷取、推論、事件與輸出。

每路串流有一條處理執行緒負責 CPU 密集工作；事件與 JPEG 透過
``call_soon_threadsafe`` 交回 event loop，因此 loop 端的狀態不需要加鎖。
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.analysis_job import AnalysisJob
from src.angler import Analysis, AnglerDetector, AnglerView, LiveAngler, load_analysis
from src.api.ws import EventHub
from src.capture import FpsCounter, Frame, Playback, RtspReader, StreamStatus
from src.config import AnglerConfig, AnglerMode, AppConfig, StreamAnglerConfig, StreamConfig
from src.events import DetectionEvent, EventStore, RuleEngine, WebhookNotifier
from src.inference import Detection, Detector, annotate, annotate_anglers
from src.training.models import ModelRegistry
from src.training.service import TrainingService, VideoSource
from src.uploads import UploadedVideo, UploadStore, remove_file

logger = logging.getLogger(__name__)


class AnglerStage:
    """單一串流的釣客分析，可在即時辨識與預先分析之間切換。"""

    def __init__(
        self,
        stream: StreamConfig,
        detector: AnglerDetector,
        config: AnglerConfig,
        is_suspended: Callable[[], bool] = lambda: False,
        model_id: str | None = None,
    ) -> None:
        assert stream.angler is not None
        self._is_suspended = is_suspended  # True 時暫停即時辨識，把 CPU 留給預先分析
        self._suspended = False
        self._model_id = model_id  # 預先分析檔必須由同一版模型產生
        self.live = LiveAngler(detector, config, stream.id)
        self.replay_error: str | None = None
        self._analysis = self._load(stream)
        self._mode: AnglerMode = "live"
        self._applied: AnglerMode = "live"
        self._timeline: int | None = None
        if stream.angler.mode == "replay":
            if self._analysis is not None:
                self._mode = "replay"
            else:
                logger.warning("[%s] %s；改用即時辨識", stream.id, self.replay_error)

    @property
    def mode(self) -> AnglerMode:
        """目前模式。"""
        return self._mode

    @property
    def modes(self) -> list[AnglerMode]:
        """可以使用的模式。"""
        return ["live"] if self._analysis is None else ["live", "replay"]

    def set_mode(self, mode: AnglerMode) -> None:
        """切換模式，下一張畫面開始生效。"""
        if mode not in self.modes:
            raise ValueError(self.replay_error or f"無法使用的模式：{mode}")
        self._mode = mode

    def use_analysis(self, analysis: Analysis) -> None:
        """套用剛完成的預先分析，並切換到該模式。"""
        self._analysis = analysis
        self.set_mode("replay")

    def process(self, frame: Frame) -> tuple[AnglerView, AnglerMode]:
        """取得一張畫面的分析結果與所用模式；只由處理執行緒呼叫。"""
        mode = self._mode
        # 切換模式、跳轉或重頭播放後畫面不連續，舊的追蹤框必須清掉
        if mode != self._applied or frame.timeline != self._timeline:
            self.live.reset()
            self._applied, self._timeline = mode, frame.timeline
        if mode == "replay" and self._analysis is not None:
            return self._analysis.at(frame.position), mode
        suspended = self._is_suspended()
        if suspended != self._suspended:  # 暫停期間沒有追蹤，前後的狀態不可混用
            self.live.reset()
            self._suspended = suspended
        if suspended:
            return AnglerView([], [], []), mode
        now = frame.timestamp if frame.media_time is None else frame.media_time
        return self.live.process(frame.image, now, frame.position), mode

    def _load(self, stream: StreamConfig) -> Analysis | None:
        """讀取預先分析檔；無法使用時記錄原因，仍可即時辨識。"""
        assert stream.angler is not None
        path = stream.angler.analysis_path
        if path is None:
            self.replay_error = "未設定預先分析檔"
        elif stream.source_type != "file":
            self.replay_error = "預先分析只適用於影片檔"
        elif not path.is_file():
            self.replay_error = f"找不到預先分析檔 {path.name}，請先執行 scripts/analyze_video.py"
        else:
            try:
                return load_analysis(path, Path(stream.source), self._model_id)
            except ValueError as error:
                self.replay_error = str(error)
                logger.warning("[%s] %s", stream.id, error)
        return None


class StreamWorker:
    """單一串流的處理執行緒。"""

    def __init__(
        self,
        stream: StreamConfig,
        detector: Detector,
        rules: RuleEngine,
        on_event: Callable[[DetectionEvent], None],
        jpeg_quality: int,
        loop: asyncio.AbstractEventLoop,
        angler: AnglerStage | None = None,
        upload: UploadedVideo | None = None,
    ) -> None:
        self.stream = stream
        self.upload = upload  # 正在播放的上傳影片；None 代表設定檔中的來源
        self.angler = angler
        self.viewers = 0  # MJPEG 觀看人數；為 0 時略過繪圖與編碼以節省 CPU
        self._detector = detector
        self._rules = rules
        self._on_event = on_event
        self._jpeg_quality = jpeg_quality
        self._loop = loop
        self._reader = RtspReader(stream, max_side=stream.upload_max_side if upload else None)
        self._fps = FpsCounter()
        self._stop_event = threading.Event()
        self._closing = False
        self._latest: Frame | None = None
        self._jpeg = b""
        self._jpeg_seq = 0
        self._jpeg_updated = asyncio.Event()
        self._thread = threading.Thread(target=self._run, name=f"worker-{stream.id}", daemon=True)

    @property
    def status(self) -> StreamStatus:
        """來源連線狀態。"""
        return self._reader.status

    @property
    def fps(self) -> float:
        """完成偵測的處理 FPS。"""
        return self._fps.value

    @property
    def capture_fps(self) -> float:
        """來源抓幀 FPS。"""
        return self._reader.fps

    @property
    def playback(self) -> Playback | None:
        """影片檔的播放狀態；其他來源為 None。"""
        return self._reader.playback

    def control(
        self, paused: bool | None = None, position_seconds: float | None = None
    ) -> Playback | None:
        """暫停、繼續或跳轉影片；無法控制的來源回傳 None。"""
        return self._reader.control(paused, position_seconds)

    @property
    def latest_frame(self) -> Frame | None:
        """最近處理的原始畫面（未畫框）；還沒有畫面時為 None。"""
        return self._latest

    @property
    def video_source(self) -> VideoSource:
        """目前播放的來源，供標註使用。"""
        is_file = self.stream.source_type == "file"
        path = Path(self.stream.source) if is_file else None
        name = self.upload.name if self.upload else path.name if path else self.stream.id
        return VideoSource(name, path, self.stream.upload_max_side if self.upload else None)

    @property
    def jpeg_seq(self) -> int:
        """最新 JPEG 的序號。"""
        return self._jpeg_seq

    def start(self) -> None:
        """啟動抓幀與處理執行緒。"""
        if self.angler is not None:
            self.angler.live.start()
        self._reader.start()
        self._thread.start()

    def stop(self) -> None:
        """停止並等待兩條執行緒結束（阻塞呼叫）。"""
        self._stop_event.set()
        self._reader.stop()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            logger.warning("[%s] 處理執行緒未能及時結束", self.stream.id)
        if self.angler is not None:
            self.angler.live.stop()

    def close_viewers(self) -> None:
        """結束所有 MJPEG 觀看者；必須在 event loop 執行緒呼叫。"""
        self._closing = True
        self._jpeg_updated.set()

    async def next_jpeg(self, last_seq: int) -> tuple[int, bytes] | None:
        """等待比 ``last_seq`` 更新的 JPEG；服務關閉時回傳 None。"""
        while not self._closing and self._jpeg_seq <= last_seq:
            await self._jpeg_updated.wait()
        return None if self._closing else (self._jpeg_seq, self._jpeg)

    def _run(self) -> None:
        """執行緒主迴圈：永遠處理最新一幀，來不及處理的畫面直接略過。"""
        last_seq = 0
        while not self._stop_event.is_set():
            try:
                frame = self._reader.wait_next(last_seq, timeout=1.0)
                if frame is not None:
                    last_seq = frame.seq
                    self._process(frame)
                elif self.viewers and self.status is not StreamStatus.CONNECTED:
                    self._publish_jpeg(self._placeholder())
            except Exception:  # 單幀失敗不應終止整路串流
                logger.exception("[%s] 處理畫面時發生錯誤", self.stream.id)
                self._stop_event.wait(1.0)

    def _process(self, frame: Frame) -> None:
        """偵測、評估規則，並在有人觀看時輸出標註畫面。"""
        self._latest = frame
        if self.angler is not None:
            self._process_anglers(self.angler, frame)
            return
        detections = self._detector.detect(frame.image, frame.timestamp)
        self._emit_events(detections, frame)
        if self.viewers:
            self._publish_jpeg(
                annotate(frame.image, detections, self.stream.roi_polygons, self.fps)
            )

    def _process_anglers(self, stage: AnglerStage, frame: Frame) -> None:
        """釣客分析：只有疑似釣客會產生事件。"""
        view, mode = stage.process(frame)
        self._emit_events(view.anglers, frame)
        if self.viewers:
            status = "PAUSED" if frame.paused else f"FPS {self.fps:.1f}"
            status += ("  PRE-ANALYZED" if mode == "replay" else "")
            self._publish_jpeg(
                annotate_anglers(frame.image, view.people, view.anglers, view.rods, status)
            )

    def _emit_events(self, detections: list[Detection], frame: Frame) -> None:
        """評估規則並送出事件；暫停時畫面不變，不計 FPS 也不重複通知。"""
        if frame.paused:
            return
        self._fps.tick()
        height, width = frame.image.shape[:2]
        for event in self._rules.evaluate(detections, (width, height), frame.timestamp):
            self._post(self._on_event, event)

    def _placeholder(self) -> np.ndarray:
        """斷線時的提示畫面，避免觀看者誤把舊畫面當成即時影像。"""
        image = np.full((360, 640, 3), 32, dtype=np.uint8)
        cv2.putText(image, f"{self.stream.id}: {self.status.value}", (24, 185),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
        return image

    def _publish_jpeg(self, image: np.ndarray) -> None:
        """編碼 JPEG 並交給 event loop。"""
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
        if ok:
            self._post(self._set_jpeg, buffer.tobytes())

    def _set_jpeg(self, data: bytes) -> None:
        """更新最新 JPEG 並喚醒所有等待者（在 event loop 執行）。"""
        self._jpeg = data
        self._jpeg_seq += 1
        self._jpeg_updated.set()
        if not self._closing:
            self._jpeg_updated = asyncio.Event()

    def _post(self, callback: Callable[..., None], *args: Any) -> None:
        """從處理執行緒排程 callback 到 event loop；停止後不再排程。"""
        if not self._stop_event.is_set():
            self._loop.call_soon_threadsafe(callback, *args)


def angler_stats(worker: StreamWorker) -> dict[str, Any]:
    """釣客分析的模式與偵測耗時；一般串流皆為 None 或空清單。"""
    stage = worker.angler
    if stage is None:
        return {"mode": None, "modes": [], "detect_seconds": None}
    seconds = stage.live.detect_seconds if stage.mode == "live" else None
    return {
        "mode": stage.mode,
        "modes": stage.modes,
        "detect_seconds": None if seconds is None else round(seconds, 2),
    }


def playback_stats(playback: Playback | None) -> dict[str, Any] | None:
    """播放狀態的 API 格式；無法控制播放的來源為 None。"""
    if playback is None:
        return None
    return {
        "paused": playback.paused,
        "position_seconds": round(playback.position_seconds, 3),
        "duration_seconds": round(playback.duration_seconds, 3),
    }


def upload_stream(stream: StreamConfig, video: UploadedVideo) -> StreamConfig:
    """將串流的來源換成上傳影片，沿用相同的模型與規則。

    原本的預先分析檔不適用，改用上傳影片自己的，還沒分析過就即時辨識。拍攝地點
    未知，座標標為示範，避免 WebGIS 端當成真實位置。
    """
    return stream.model_copy(update={
        "url": str(video.path),
        "location": stream.location.model_copy(update={"is_demo": True}),
        "angler": StreamAnglerConfig(
            mode="replay" if video.analysis_path.is_file() else "live",
            analysis_path=video.analysis_path,
        ) if stream.angler else None,
    })


class Pipeline:
    """管理所有串流、事件暫存、廣播與通知；必須在 event loop 中建立。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.started_at = time.monotonic()
        registry = ModelRegistry(config)
        active = registry.apply()  # 使用中的模型版本，沒有時即為設定檔中的模型
        self.detector = Detector(active.model)
        self._anglers: AnglerDetector | None = None
        self.training: TrainingService | None = None
        if config.angler and active.angler and any(s.enabled and s.angler for s in config.streams):
            cv2.setNumThreads(1)  # 光流的影像小，多執行緒反而與推論搶 CPU
            self._anglers = AnglerDetector(
                self.detector, Detector(active.angler.rod_model), config.angler
            )
            self.training = TrainingService(config, registry)
        self.store = EventStore(config.events.max_history)
        self.hub = EventHub()
        webhook_url = config.events.webhook_url
        self._notifier = WebhookNotifier(str(webhook_url) if webhook_url else None)
        self._stats_task: asyncio.Task[None] | None = None
        self._loop = asyncio.get_running_loop()
        self._streams = {stream.id: stream for stream in config.streams if stream.enabled}
        self.uploads = {
            stream.id: UploadStore(config.uploads.dir / stream.id)
            for stream in self._streams.values()
            if stream.angler or not config.model.mock_mode  # 模擬偵測框與上傳內容無關，不開放
        }
        self._jobs: dict[str, AnalysisJob] = {}  # 每路串流最近一次的預先分析
        self._changing_models = asyncio.Lock()
        self._switching = {stream_id: asyncio.Lock() for stream_id in self._streams}
        self.workers: dict[str, StreamWorker] = {
            stream_id: self._create_worker(stream_id) for stream_id in self._streams
        }

    def _create_worker(self, stream_id: str, upload: UploadedVideo | None = None) -> StreamWorker:
        """建立尚未啟動的處理執行緒，播放設定檔中的來源或上傳影片。"""
        config = self.config
        stream = self._streams[stream_id]
        if upload is not None:
            stream = upload_stream(stream, upload)
        stage = (
            AnglerStage(
                stream, self._anglers, config.angler, lambda: self.analyzing, self._model_id
            )
            if stream.angler and self._anglers and config.angler
            else None
        )
        if upload is not None and stage is not None and "replay" not in stage.modes:
            remove_file(upload.analysis_path)  # 檔案損壞或不存在，讓使用者可以重新分析
        return StreamWorker(
            stream=stream,
            detector=self.detector,
            rules=RuleEngine(
                stream,
                config.events.cooldown_seconds,
                source_name=upload.name if upload else None,
            ),
            on_event=self._handle_event,
            jpeg_quality=config.server.jpeg_quality,
            loop=self._loop,
            angler=stage,
            upload=upload,
        )

    async def play_new_upload(self, stream_id: str, video: UploadedVideo) -> None:
        """改播新上傳的影片，並刪除被取代的舊影片。"""
        async with self._switching[stream_id]:
            previous = self.uploads[stream_id].commit(video)
            job = self._jobs.pop(stream_id, None)
            if job is not None:
                job.cancel()
            await self._switch(stream_id, video)
        # 舊影片停止播放與分析後才能刪除；分析收尾需要同一把鎖，因此在鎖外等待
        if job is not None:
            await job.wait()
        if previous is not None:
            await asyncio.to_thread(previous.remove)

    async def select_source(self, stream_id: str, use_upload: bool) -> None:
        """在設定檔中的來源與上傳影片之間切換；沒有上傳影片時拋出 ValueError。"""
        async with self._switching[stream_id]:
            store = self.uploads.get(stream_id)
            video = store.current if store and use_upload else None
            if use_upload and video is None:
                raise ValueError("還沒有上傳影片")
            if self.workers[stream_id].upload != video:
                await self._switch(stream_id, video)

    async def _switch(self, stream_id: str, upload: UploadedVideo | None) -> None:
        """以新的處理執行緒取代舊的，並等舊的釋放影片檔。"""
        worker = await asyncio.to_thread(self._create_worker, stream_id, upload)
        old, self.workers[stream_id] = self.workers[stream_id], worker
        worker.start()
        old.close_viewers()
        await asyncio.to_thread(old.stop)

    @property
    def _model_id(self) -> str | None:
        return self.training.registry.active if self.training else None

    async def use_models(self, version_id: str | None) -> None:
        """改用另一個模型版本，影片從頭播放；無法切換時拋出 ValueError，維持原本的模型。

        上傳影片的預先分析檔由舊模型產生，切換後會刪除，需要重新分析。
        """
        training, angler = self.training, self.config.angler
        if training is None or angler is None:
            raise ValueError("目前的設定檔沒有釣客分析")
        async with self._changing_models:
            if self.analyzing:
                raise ValueError("預先分析或其他工作正在執行，請等它完成再切換模型")
            registry = training.registry
            if version_id == registry.active:
                return
            chosen = registry.apply(version_id, original=version_id is None)
            assert chosen.angler is not None
            try:
                people = await asyncio.to_thread(Detector, chosen.model)
                rods = await asyncio.to_thread(Detector, chosen.angler.rod_model)
            except Exception as error:  # ONNX Runtime 的例外沒有共同的公開類別
                logger.exception("無法載入模型版本 %s", version_id)
                raise ValueError("無法載入這個模型版本") from error
            if self.analyzing:  # 載入期間可能有人開始分析，其結果會標錯版本
                raise ValueError("預先分析正在執行，請等它完成再切換模型")
            registry.set_active(version_id)
            self.detector = people
            self._anglers = AnglerDetector(people, rods, angler)
            for stream_id in self._streams:
                async with self._switching[stream_id]:
                    await self._switch(stream_id, self.workers[stream_id].upload)

    @property
    def analyzing(self) -> bool:
        """是否有預先分析、挑選標註畫面或驗證正在執行。"""
        if self.training is not None and self.training.busy:
            return True
        return any(job.running for job in tuple(self._jobs.values()))

    def start_analysis(self, stream_id: str) -> None:
        """在背景預先分析上傳影片；無法開始時拋出 ValueError。

        一次只執行一個，期間所有串流暫停即時辨識，避免互搶 CPU 而兩邊都變慢。
        """
        store = self.uploads.get(stream_id)
        video = store.current if store else None
        angler = self.config.angler
        if angler is None or self._anglers is None or self._streams[stream_id].angler is None:
            raise ValueError("此串流未啟用釣客分析")
        if video is None:
            raise ValueError("還沒有上傳影片")
        if video.analysis_path.is_file():
            raise ValueError("這支影片已經分析過")
        if self.analyzing:
            raise ValueError("已有其他工作正在執行，請稍候")
        job = AnalysisJob(
            video, self._anglers, angler, self._streams[stream_id].upload_max_side, self._model_id
        )
        self._jobs[stream_id] = job
        job.start(lambda analysis: self._finish_analysis(stream_id, job, analysis))

    async def cancel_analysis(self, stream_id: str) -> None:
        """取消執行中的預先分析；沒有執行中的分析時不做任何事。"""
        job = self._jobs.get(stream_id)
        if job is not None and job.running:
            job.cancel()
            await job.wait()

    async def _finish_analysis(
        self, stream_id: str, job: AnalysisJob, analysis: Analysis
    ) -> None:
        """分析完成且影片仍在播放時，立即改用分析結果。"""
        async with self._switching[stream_id]:  # 避免與切換來源交錯而漏掉
            worker = self.workers[stream_id]
            if not job.cancelled and worker.upload == job.video and worker.angler:
                worker.angler.use_analysis(analysis)

    def _analysis_stats(self, stream_id: str, video: UploadedVideo | None) -> dict[str, Any] | None:
        """上傳影片的預先分析狀態；不適用時為 None。"""
        if video is None or self._streams[stream_id].angler is None:
            return None
        job = self._jobs.get(stream_id)
        if job is not None and job.running:
            remaining = job.remaining_seconds
            return {
                "state": "running",
                "progress": round(job.progress, 3),
                "remaining_seconds": None if remaining is None else round(remaining),
                "error": None,
            }
        return {
            "state": "done" if video.analysis_path.is_file() else "idle",
            "progress": None,
            "remaining_seconds": None,
            "error": job.error if job else None,
        }

    def source_stats(self, stream_id: str) -> dict[str, Any]:
        """影片來源的 API 格式。"""
        store = self.uploads.get(stream_id)
        upload = store.current if store else None
        return {
            "active": "upload" if self.workers[stream_id].upload else "default",
            "default_type": self._streams[stream_id].source_type,
            "upload": {"id": upload.id, "name": upload.name} if upload else None,
            "analysis": self._analysis_stats(stream_id, upload),
            "max_upload_mb": self.config.uploads.max_size_mb if store else None,
        }

    def start(self) -> None:
        """啟動通知、統計與所有串流。"""
        self._notifier.start()
        self._stats_task = asyncio.create_task(self._broadcast_stats(), name="stats-broadcast")
        for worker in self.workers.values():
            worker.start()

    def close_connections(self) -> None:
        """結束不會自行終止的 MJPEG 回應，讓伺服器得以關閉。"""
        for worker in self.workers.values():
            worker.close_viewers()

    async def stop(self) -> None:
        """停止所有執行緒、釋放 VideoCapture，並送完剩餘通知。"""
        self.close_connections()
        if self._stats_task is not None:
            self._stats_task.cancel()
            await asyncio.gather(self._stats_task, return_exceptions=True)
        if self.training is not None:
            await self.training.cancel()
        await asyncio.gather(*(self.cancel_analysis(stream_id) for stream_id in self._streams))
        await asyncio.gather(*(asyncio.to_thread(w.stop) for w in self.workers.values()))
        await self._notifier.stop()

    def _handle_event(self, event: DetectionEvent) -> None:
        """事件進入暫存、WebSocket 與 Webhook。"""
        self.store.append(event)
        self.hub.broadcast("event", event.model_dump(mode="json"))
        self._notifier.submit(event)

    async def _broadcast_stats(self) -> None:
        """每秒廣播各串流的狀態與 FPS。"""
        while True:
            streams = [
                {
                    "stream_id": worker.stream.id,
                    "status": worker.status.value,
                    "fps": round(worker.fps, 1),
                    "capture_fps": round(worker.capture_fps, 1),
                    "playback": playback_stats(worker.playback),
                    "source": self.source_stats(worker.stream.id),
                    **angler_stats(worker),
                }
                for worker in self.workers.values()
            ]
            self.hub.broadcast("stats", {"streams": streams})
            await asyncio.sleep(1.0)
