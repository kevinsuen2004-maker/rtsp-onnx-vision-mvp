"""即時分析：偵測在背景執行，畫面以光流追蹤維持流暢。"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from src.angler.detector import AnglerDetector
from src.angler.geometry import shift
from src.angler.motion import camera_motion, track_boxes, warp_box, warp_line
from src.angler.tracker import AnglerTracker
from src.angler.types import AnglerView, Box, Findings
from src.config import AnglerConfig

logger = logging.getLogger(__name__)

MAX_HOPS = 12         # 補上偵測期間的移動時，最多經過幾步；步距太大會跟丟走動的人
AVERAGE_COUNT = 6     # 耗時取最近幾次平均，因為是否檢查釣竿會差很多
MAX_PENDING = 90      # 偵測期間最多保留的灰階畫面


@dataclass(frozen=True, slots=True)
class _Job:
    generation: int
    image: np.ndarray
    gray: np.ndarray
    known: dict[int, Box]
    anglers: list[Box]
    with_rods: bool


@dataclass(frozen=True, slots=True)
class _Result:
    generation: int
    findings: Findings
    gray: np.ndarray  # findings 座標所對應的畫面


class LiveAngler:
    """單一串流的即時分析器；``process`` 只由串流的處理執行緒呼叫。"""

    def __init__(self, detector: AnglerDetector, config: AnglerConfig, name: str) -> None:
        self._detector = detector
        self._config = config
        self._tracker = AnglerTracker(config.pair_distance_px)
        self._generation = 0
        self._last_position: int | None = None
        self._shape: tuple[int, ...] | None = None
        self._last_submit = float("-inf")
        self._submitted = 0
        self._submitted_position: int | None = None

        self._changed = threading.Condition()  # 保護以下與背景執行緒共用的狀態
        self._job: _Job | None = None
        self._busy = False
        self._result: _Result | None = None
        self._pending: deque[np.ndarray] = deque(maxlen=MAX_PENDING)
        self._stopped = False
        self._durations: deque[float] = deque(maxlen=AVERAGE_COUNT)
        self._thread = threading.Thread(target=self._run, name=f"angler-{name}", daemon=True)

    @property
    def detect_seconds(self) -> float | None:
        """最近幾次偵測的平均耗時；尚未完成過時為 None。"""
        durations = tuple(self._durations)
        return sum(durations) / len(durations) if durations else None

    def start(self) -> None:
        """啟動背景偵測執行緒。"""
        self._thread.start()

    def stop(self) -> None:
        """停止背景偵測執行緒。"""
        with self._changed:
            self._stopped = True
            self._changed.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    def reset(self) -> None:
        """捨棄追蹤狀態；影片重頭播放或切換模式時使用。"""
        self._generation += 1
        self._tracker = AnglerTracker(self._config.pair_distance_px)
        self._last_position = None
        self._last_submit = float("-inf")
        self._submitted = 0
        self._submitted_position = None
        with self._changed:
            self._result = None
            self._pending.clear()

    def process(self, image: np.ndarray, now: float, position: int | None = None) -> AnglerView:
        """處理一張畫面並立即回傳目前狀態，不等待偵測完成。

        Args:
            image: BGR 畫面。
            now: 畫面時間（秒）；影片檔應使用影片中的時間，暫停時才不會繼續計時。
            position: 影片檔的影格編號；倒退代表影片已重頭播放，不變代表暫停中。
        """
        looped = (
            position is not None
            and self._last_position is not None
            and position < self._last_position
        )
        if looped or (self._shape is not None and image.shape != self._shape):
            self.reset()
        self._shape, self._last_position = image.shape, position

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self._tracker.advance(gray, now)
        with self._changed:
            result, self._result = self._result, None
            if self._busy:
                self._pending.append(gray)
        if result is not None and result.generation == self._generation:
            self._tracker.merge(move_findings(result.findings, [result.gray, gray]), now)
        self._submit(image, gray)
        return self._tracker.view()

    def _submit(self, image: np.ndarray, gray: np.ndarray) -> None:
        """背景執行緒閒置且間隔已到時，送出新的偵測工作。

        暫停中的同一格只偵測一次，否則重複的結果會被當成多次確認而誤標釣客。
        """
        if self._last_position is not None and self._last_position == self._submitted_position:
            return
        started = time.monotonic()
        if started - self._last_submit < self._config.detect_interval_seconds:
            return
        with self._changed:
            if self._busy or self._result is not None:
                return
            self._job = _Job(
                self._generation, image, gray, self._tracker.boxes, self._tracker.angler_boxes,
                with_rods=(
                    self._submitted % self._config.live_rod_every == 0
                    or self._tracker.needs_rod_check
                ),
            )
            self._submitted += 1
            self._busy = True
            self._pending.clear()
            self._changed.notify_all()
        self._last_submit = started
        self._submitted_position = self._last_position

    def _run(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._job is not None or self._stopped)
                if self._stopped:
                    return
                job, self._job = self._job, None
            assert job is not None
            result: _Result | None = None
            try:
                result = self._execute(job)
            except Exception:  # 單次失敗不應終止後續偵測
                logger.exception("釣客偵測發生錯誤")
            with self._changed:
                self._busy = False
                if result is not None:
                    self._result = result

    def _execute(self, job: _Job) -> _Result:
        """偵測後，把結果移動到偵測期間最新的畫面。"""
        started = time.perf_counter()
        findings = self._detector.detect(job.image, job.known, job.anglers, job.with_rods)
        self._durations.append(time.perf_counter() - started)
        with self._changed:
            frames = [job.gray, *self._pending]
        path = sample_frames(frames, MAX_HOPS)
        return _Result(job.generation, move_findings(findings, path), path[-1])


def sample_frames(frames: list[np.ndarray], max_hops: int) -> list[np.ndarray]:
    """平均挑選畫面，保留頭尾，相鄰畫面之間最多 ``max_hops`` 步。"""
    last = len(frames) - 1
    hops = min(last, max_hops)
    return [frames[round(i * last / hops)] for i in range(hops + 1)] if hops else frames[:1]


def move_findings(findings: Findings, frames: list[np.ndarray]) -> Findings:
    """讓偵測結果依序跟著畫面移動；跟丟的人物改用鏡頭移動估計。"""
    people, rods = findings.people, findings.rods
    for previous, current in zip(frames, frames[1:]):
        if previous is current or not (people or rods):
            continue
        matrix = camera_motion(previous, current)
        shifts = track_boxes(previous, current, [person.box for person in people])
        moved = []
        for person, step in zip(people, shifts):
            if step is not None:
                moved.append(replace(person, box=shift(person.box, *step)))
            elif matrix is not None:
                moved.append(replace(person, box=warp_box(person.box, matrix)))
            else:
                moved.append(person)
        people = moved
        if matrix is not None and rods:
            rods = [
                replace(rod, box=warp_box(rod.box, matrix), line=warp_line(rod.line, matrix))
                for rod in rods
            ]
    return Findings(people, rods)
