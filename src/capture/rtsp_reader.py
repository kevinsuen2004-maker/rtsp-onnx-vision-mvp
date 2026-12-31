"""背景抓幀執行緒：最新幀覆蓋、斷線自動重連、本地影片循環播放。"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import cv2
import numpy as np

from src.capture.synthetic import SyntheticCapture
from src.config import StreamConfig

logger = logging.getLogger(__name__)

# 強制 RTSP 走 TCP，避免 UDP 掉包造成破圖；使用者可用同名環境變數覆寫。
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

DEFAULT_FILE_FPS = 25.0


class StreamStatus(str, Enum):
    """串流連線狀態。"""

    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class Frame:
    """一幀影像；seq 遞增，可用來判斷是否為新畫面。

    position 為影片檔中的影格編號（從 0 開始），其他來源為 None。
    """

    image: np.ndarray
    timestamp: float
    seq: int
    position: int | None = None


class Capture(Protocol):
    """``cv2.VideoCapture`` 中本模組會用到的介面。"""

    def isOpened(self) -> bool: ...  # noqa: N802
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def get(self, prop: int) -> float: ...
    def set(self, prop: int, value: float) -> bool: ...
    def release(self) -> None: ...


class FpsCounter:
    """以滑動時間窗計算 FPS，可跨執行緒使用。"""

    def __init__(self, window_seconds: float = 2.0) -> None:
        self._window = window_seconds
        self._ticks: deque[float] = deque()
        self._lock = threading.Lock()

    def tick(self) -> None:
        """記錄一幀。"""
        with self._lock:
            self._ticks.append(time.monotonic())
            self._trim()

    @property
    def value(self) -> float:
        """目前 FPS；時間窗內不足兩幀時為 0。"""
        with self._lock:
            self._trim()
            if len(self._ticks) < 2:
                return 0.0
            elapsed = self._ticks[-1] - self._ticks[0]
            return (len(self._ticks) - 1) / elapsed if elapsed > 0 else 0.0

    def _trim(self) -> None:
        cutoff = time.monotonic() - self._window
        while self._ticks and self._ticks[0] < cutoff:
            self._ticks.popleft()


class RtspReader:
    """在獨立執行緒持續讀取影像來源，只保留最新一幀。

    支援 RTSP 等網路串流、本地影片檔（循環播放）與 ``mock://`` 模擬畫面。
    ``VideoCapture`` 的建立、讀取與釋放都在同一條執行緒進行，避免跨執行緒操作。
    """

    def __init__(
        self,
        stream: StreamConfig,
        *,
        initial_backoff: float = 1.0,
        max_backoff: float = 30.0,
        timeout_ms: int = 5000,
    ) -> None:
        self.stream = stream
        self._initial_backoff = initial_backoff
        self._max_backoff = max_backoff
        self._timeout_ms = timeout_ms
        self._stop_event = threading.Event()
        self._new_frame = threading.Condition()
        self._frame: Frame | None = None
        self._seq = 0
        self._status = StreamStatus.STOPPED
        self._fps = FpsCounter()
        self._thread: threading.Thread | None = None

    @property
    def status(self) -> StreamStatus:
        """目前連線狀態。"""
        return self._status

    @property
    def fps(self) -> float:
        """實際抓幀 FPS。"""
        return self._fps.value

    def start(self) -> None:
        """啟動背景執行緒；已在執行時不重複啟動。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._status = StreamStatus.CONNECTING
        self._thread = threading.Thread(
            target=self._run, name=f"capture-{self.stream.id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """通知執行緒結束並等待資源釋放。"""
        self._stop_event.set()
        with self._new_frame:
            self._new_frame.notify_all()
        if self._thread is None:
            return
        # 阻塞中的開啟或讀取最久會等到 OpenCV 逾時
        self._thread.join(timeout=self._timeout_ms / 1000 + 2)
        if self._thread.is_alive():
            logger.warning("[%s] 抓幀執行緒未能及時結束", self.stream.id)

    def latest(self) -> Frame | None:
        """立即取得最新一幀；尚無畫面時回傳 None。"""
        with self._new_frame:
            return self._frame

    def wait_next(self, last_seq: int = 0, timeout: float = 1.0) -> Frame | None:
        """等待比 ``last_seq`` 更新的畫面；逾時或停止時回傳 None。"""
        with self._new_frame:
            self._new_frame.wait_for(
                lambda: self._seq > last_seq or self._stop_event.is_set(), timeout
            )
            if self._stop_event.is_set() or self._seq <= last_seq:
                return None
            return self._frame

    def _run(self) -> None:
        """執行緒主迴圈：讀取直到斷線，再依指數退避重連。"""
        delay = self._initial_backoff
        while not self._stop_event.is_set():
            first_seq = self._seq
            try:
                self._read_until_disconnected()
            except Exception:  # 任何錯誤都不應讓抓幀執行緒永久終止
                logger.exception("[%s] 抓幀發生未預期錯誤", self.stream.id)
            if self._stop_event.is_set():
                break
            if self._seq > first_seq:  # 曾成功取得畫面，退避時間重新計算
                delay = self._initial_backoff
            self._status = StreamStatus.RECONNECTING
            logger.warning(
                "[%s] 來源中斷（%s），%.0f 秒後重連", self.stream.id, self.stream.safe_url, delay
            )
            self._stop_event.wait(delay)
            delay = min(delay * 2, self._max_backoff)
        self._status = StreamStatus.STOPPED

    def _open(self) -> Capture:
        """依來源類型建立 capture。"""
        if self.stream.source_type == "mock":
            return SyntheticCapture()
        if self.stream.source_type == "file":
            return cv2.VideoCapture(self.stream.source)
        return cv2.VideoCapture(
            self.stream.source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self._timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, self._timeout_ms,
            ],
        )

    def _read_until_disconnected(self) -> None:
        """開啟來源並持續讀取，直到斷線或收到停止通知。"""
        capture = self._open()
        try:
            if not capture.isOpened():
                return
            # 網路串流由來源端決定速度；檔案與模擬畫面需自行控制播放速度
            interval = 0.0
            if self.stream.source_type != "network":
                fps = capture.get(cv2.CAP_PROP_FPS)
                interval = 1.0 / (fps if 1.0 <= fps <= 240.0 else DEFAULT_FILE_FPS)
            next_due = time.monotonic()
            position = 0 if self.stream.source_type == "file" else None

            while not self._stop_event.is_set():
                ok, image = capture.read()
                if not ok and self.stream.source_type == "file":
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    position = 0
                    ok, image = capture.read()
                if not ok or image is None:
                    return
                self._publish(image, position)
                if position is not None:
                    position += 1
                if interval:
                    # 落後時從現在重新計時，不以快轉方式追趕
                    next_due = max(next_due + interval, time.monotonic())
                    self._stop_event.wait(next_due - time.monotonic())
        finally:
            capture.release()

    def _publish(self, image: np.ndarray, position: int | None) -> None:
        """以新畫面覆蓋舊畫面，並喚醒等待者。"""
        if self._status is not StreamStatus.CONNECTED:
            logger.info("[%s] 已連線（%s）", self.stream.id, self.stream.safe_url)
            self._status = StreamStatus.CONNECTED
        self._fps.tick()
        with self._new_frame:
            self._seq += 1
            self._frame = Frame(image, time.time(), self._seq, position)
            self._new_frame.notify_all()
