"""在背景執行上傳影片的預先分析，可回報進度與取消。"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Awaitable, Callable

from src.angler import Analysis, AnglerDetector, save_analysis
from src.angler.replay import AnalysisCancelled, analyze_video
from src.config import AnglerConfig
from src.uploads import UploadedVideo, remove_file

logger = logging.getLogger(__name__)


class AnalysisJob:
    """一次預先分析；除了分析本身，其餘方法都在 event loop 執行緒呼叫。"""

    def __init__(
        self, video: UploadedVideo, detector: AnglerDetector, config: AnglerConfig, max_side: int,
        model_id: str | None = None,
    ) -> None:
        self.video = video
        self.progress = 0.0
        self.error: str | None = None
        self._detector = detector
        self._config = config
        self._max_side = max_side
        self._model_id = model_id
        self._cancelled = threading.Event()
        self._started = time.monotonic()
        self._task: asyncio.Task[None] | None = None

    @property
    def cancelled(self) -> bool:
        """是否已要求取消。"""
        return self._cancelled.is_set()

    @property
    def running(self) -> bool:
        """是否仍在分析；要求取消後立即為 False，不等背景執行緒結束。"""
        return self._task is not None and not self._task.done() and not self.cancelled

    @property
    def remaining_seconds(self) -> float | None:
        """依目前速度估計的剩餘時間；剛開始時未知。"""
        if self.progress <= 0:
            return None
        return (time.monotonic() - self._started) * (1 - self.progress) / self.progress

    def start(self, on_done: Callable[[Analysis], Awaitable[None]]) -> None:
        """開始分析；成功存檔後呼叫 ``on_done``。"""
        self._task = asyncio.create_task(self._run(on_done), name=f"analysis-{self.video.id}")

    def cancel(self) -> None:
        """要求取消；最久會等到目前這次偵測完成才真正停止。"""
        self._cancelled.set()

    async def wait(self) -> None:
        """等待背景執行緒結束並釋放影片檔。"""
        if self._task is not None:
            await asyncio.wait([self._task])

    async def _run(self, on_done: Callable[[Analysis], Awaitable[None]]) -> None:
        try:
            analysis = await asyncio.to_thread(self._analyze)
            await on_done(analysis)
        except AnalysisCancelled:
            pass
        except Exception:  # 失敗時仍可繼續即時辨識
            logger.exception("預先分析失敗：%s", self.video.name)
            self.error = "預先分析失敗，請查看服務的錯誤訊息"
        if self.cancelled:  # 可能在存檔之後才取消
            await asyncio.to_thread(remove_file, self.video.analysis_path)

    def _analyze(self) -> Analysis:
        analysis = analyze_video(
            self.video.path, self._detector, self._config, self._report,
            max_side=self._max_side, should_stop=self._cancelled.is_set,
            model_id=self._model_id,
        )
        save_analysis(analysis, self.video.analysis_path)
        return analysis

    def _report(self, done: int, total: int) -> None:
        self.progress = min(1.0, done / max(total, 1))
