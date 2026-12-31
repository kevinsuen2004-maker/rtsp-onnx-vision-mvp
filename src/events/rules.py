"""ROI 進入判斷與冷卻規則，將偵測結果轉為事件。"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.config import Location, StreamConfig
from src.inference.detector import Detection
from src.inference.visualizer import roi_to_pixels


class DetectionEvent(BaseModel):
    """對外發送的偵測事件（API、WebSocket 與 Webhook 共用同一格式）。"""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    stream_id: str
    timestamp: datetime
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    in_roi: bool
    zone: str | None = None
    location: Location
    source_name: str | None = None  # 來自上傳影片時為檔名，設定檔中的來源為 None


class RuleEngine:
    """單一串流的事件規則。

    有設定 ROI 時，只有中心點落在 ROI 內的物件會產生事件；未設定 ROI 時監看
    整個畫面，事件的 ``in_roi`` 為 False、``zone`` 為 None。同一區域的同一類別
    在冷卻時間內只產生一次事件。
    """

    def __init__(
        self,
        stream: StreamConfig,
        cooldown_seconds: float,
        clock: Callable[[], float] = time.monotonic,
        source_name: str | None = None,
    ) -> None:
        self._source_name = source_name
        self._stream = stream
        self._cooldown = cooldown_seconds
        self._clock = clock  # 使用單調時鐘，不受系統校時影響
        self._last_fired: dict[tuple[str | None, str], float] = {}
        self._polygons: list[tuple[str, np.ndarray]] = []
        self._frame_size: tuple[int, int] | None = None

    def evaluate(
        self, detections: Sequence[Detection], frame_size: tuple[int, int], timestamp: float
    ) -> list[DetectionEvent]:
        """評估一幀的偵測結果。

        Args:
            detections: 該幀的偵測結果。
            frame_size: 畫面 (寬, 高)。
            timestamp: 影像擷取時間（Unix 秒）。
        """
        if frame_size != self._frame_size:
            self._polygons = [
                (zone.name, roi_to_pixels(zone, *frame_size)) for zone in self._stream.roi_polygons
            ]
            self._frame_size = frame_size

        now = self._clock()
        events: list[DetectionEvent] = []
        # 同一幀有多個同類物件時，以信心值最高者代表
        for item in sorted(detections, key=lambda d: d.confidence, reverse=True):
            for zone in self._matching_zones(item):
                if not self._try_fire((zone, item.label), now):
                    continue
                events.append(
                    DetectionEvent(
                        stream_id=self._stream.id,
                        timestamp=datetime.fromtimestamp(timestamp, tz=timezone.utc),
                        label=item.label,
                        confidence=round(item.confidence, 4),
                        bbox=item.bbox,
                        in_roi=zone is not None,
                        zone=zone,
                        location=self._stream.location,
                        source_name=self._source_name,
                    )
                )
        return events

    def _matching_zones(self, item: Detection) -> list[str | None]:
        """回傳物件中心點所在的區域（含邊界）；未設定 ROI 時回傳 ``[None]``。"""
        if not self._polygons:
            return [None]
        return [
            name
            for name, polygon in self._polygons
            if cv2.pointPolygonTest(polygon, item.center, False) >= 0
        ]

    def _try_fire(self, key: tuple[str | None, str], now: float) -> bool:
        """冷卻結束才允許觸發，並記錄觸發時間。"""
        last = self._last_fired.get(key)
        if last is not None and now - last < self._cooldown:
            return False
        self._last_fired[key] = now
        return True
