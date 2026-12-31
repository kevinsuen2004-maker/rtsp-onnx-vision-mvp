"""背景抓幀執行緒：最新幀覆蓋、斷線自動重連、本地影片循環播放與播放控制。"""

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
PAUSED_REFRESH_SECONDS = 0.25  # 暫停時重送同一格的間隔，讓新觀看者與背景偵測結果得以顯示


class StreamStatus(str, Enum):
    """串流連線狀態。"""

    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class Frame:
    """一幀影像；seq 遞增，可用來判斷是否為新畫面。

    position 為影片檔中的影格編號（從 0 開始），media_time 為該格在影片中的秒數，
    其他來源皆為 None。timeline 在跳轉或重頭播放時遞增，代表與先前畫面不連續。
    """

    image: np.ndarray
    timestamp: float
    seq: int
    position: int | None = None
    media_time: float | None = None
    timeline: int = 0
    paused: bool = False


@dataclass(frozen=True, slots=True)
class Playback:
    """影片檔的播放狀態。"""

    paused: bool
    position_seconds: float
    duration_seconds: float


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


def limit_size(image: np.ndarray, max_side: int | None) -> np.ndarray:
    """長邊超過上限時等比例縮小，否則原樣回傳。"""
    height, width = image.shape[:2]
    if max_side is None or max(height, width) <= max_side:
        return image
    scale = max_side / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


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
        max_side: int | None = None,
    ) -> None:
        self.stream = stream
        self._max_side = max_side  # 影片檔的長邊上限，None 代表維持原始大小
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

        self._wake = threading.Event()  # 有新的播放指令或要停止時，提早結束等待
        self._control = threading.Lock()  # 保護以下播放狀態
        self._paused = False
        self._seek_target: int | None = None
        self._position = 0
        self._frame_count = 0  # 0 代表不是影片檔或長度未知，無法控制播放
        self._file_fps = DEFAULT_FILE_FPS
        self._timeline = 0

    @property
    def status(self) -> StreamStatus:
        """目前連線狀態。"""
        return self._status

    @property
    def fps(self) -> float:
        """實際抓幀 FPS。"""
        return self._fps.value

    @property
    def playback(self) -> Playback | None:
        """播放狀態；即時串流、模擬畫面或長度未知的影片為 None。"""
        with self._control:
            if not self._frame_count:
                return None
            position = self._position if self._seek_target is None else self._seek_target
            return Playback(
                self._paused, position / self._file_fps, self._frame_count / self._file_fps
            )

    def control(
        self, paused: bool | None = None, position_seconds: float | None = None
    ) -> Playback | None:
        """暫停、繼續或跳轉，並回傳新狀態；無法控制的來源回傳 None。"""
        with self._control:
            if not self._frame_count:
                return None
            if paused is not None:
                self._paused = paused
            if position_seconds is not None:
                target = round(position_seconds * self._file_fps)
                self._seek_target = min(max(target, 0), self._frame_count - 1)
        self._wake.set()
        return self.playback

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
        self._wake.set()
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
            if self.stream.source_type == "file":
                self._play_file(capture)
                return
            # 網路串流由來源端決定速度；模擬畫面需自行控制播放速度
            interval = 0.0
            if self.stream.source_type != "network":
                fps = capture.get(cv2.CAP_PROP_FPS)
                interval = 1.0 / (fps if 1.0 <= fps <= 240.0 else DEFAULT_FILE_FPS)
            next_due = time.monotonic()
            while not self._stop_event.is_set():
                ok, image = capture.read()
                if not ok or image is None:
                    return
                self._publish(image)
                if interval:
                    # 落後時從現在重新計時，不以快轉方式追趕
                    next_due = max(next_due + interval, time.monotonic())
                    self._stop_event.wait(next_due - time.monotonic())
        finally:
            capture.release()

    def _play_file(self, capture: Capture) -> None:
        """循環播放影片檔，並執行暫停與跳轉指令。"""
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if 1.0 <= fps <= 240.0 else DEFAULT_FILE_FPS
        with self._control:
            self._file_fps = fps
            self._frame_count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        self._timeline += 1
        position = 0  # 下一次讀取的影格編號
        shown: np.ndarray | None = None
        next_due = time.monotonic()

        while not self._stop_event.is_set():
            self._wake.clear()  # 必須在讀取指令之前，才不會漏掉剛送達的指令
            with self._control:
                target, paused = self._seek_target, self._paused
            if target is None and paused and shown is not None:
                self._publish(shown, position - 1, paused=True, repeated=True)
                self._wake.wait(PAUSED_REFRESH_SECONDS)
                continue

            if target is not None:
                capture.set(cv2.CAP_PROP_POS_FRAMES, target)
                position = target
                self._timeline += 1
            ok, image = capture.read()
            if not ok:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                position = 0
                self._timeline += 1
                ok, image = capture.read()
            with self._control:
                self._position = position
                if self._seek_target == target:  # 讀取期間又有新的跳轉時保留
                    self._seek_target = None
            if not ok or image is None:
                return
            shown = image = limit_size(image, self._max_side)
            self._publish(image, position, paused=paused)
            position += 1
            # 落後時從現在重新計時，不以快轉方式追趕
            next_due = max(next_due + 1.0 / fps, time.monotonic())
            self._wake.wait(next_due - time.monotonic())

    def _publish(
        self,
        image: np.ndarray,
        position: int | None = None,
        *,
        paused: bool = False,
        repeated: bool = False,
    ) -> None:
        """以新畫面覆蓋舊畫面，並喚醒等待者；重送的畫面不計入 FPS。"""
        if self._status is not StreamStatus.CONNECTED:
            logger.info("[%s] 已連線（%s）", self.stream.id, self.stream.safe_url)
            self._status = StreamStatus.CONNECTED
        if not repeated:
            self._fps.tick()
        media_time = None if position is None else position / self._file_fps
        with self._new_frame:
            self._seq += 1
            self._frame = Frame(
                image, time.time(), self._seq, position, media_time, self._timeline, paused
            )
            self._new_frame.notify_all()
