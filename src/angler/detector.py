"""單張畫面的人物與釣竿偵測，並套用大小與水面規則。

人物以整張畫面放大後辨識一次；釣竿很細，改為只裁切水邊人物附近的區塊辨識，
在保留細節的同時大幅減少推論次數。
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

import cv2
import numpy as np

from src.angler.geometry import WaterMap, diagonal, overlap, shift
from src.angler.types import Box, Findings, Line, Person, Rod
from src.config import AnglerConfig
from src.inference.detector import Detector, nms

MIN_PEOPLE_FOR_SIZE_FILTER = 5  # 人數太少時中位數不可靠
SAME_PERSON_OVERLAP = 0.5
MIN_ROD_LENGTH = 5


class AnglerDetector:
    """組合人物與釣竿模型。"""

    def __init__(self, people: Detector, rods: Detector, config: AnglerConfig) -> None:
        self._people = people
        self._rods = rods
        self._config = config

    def detect(
        self, image: np.ndarray, known: Sequence[Box] = (), anglers: Sequence[Box] = ()
    ) -> Findings:
        """偵測一張 BGR 畫面。

        Args:
            image: 原始畫面。
            known: 追蹤中的人物框；與其重疊的低信心偵測仍會保留，用來更新位置。
            anglers: 已標為釣客的框，附近一定會檢查釣竿。
        """
        water = WaterMap(image)
        limit = self._config.water_near_px
        people = [
            Person(box, score, water.is_near(box, limit))
            for box, score in self._find_people(image, water, known)
        ]
        targets = [person.box for person in people if person.near_water]
        targets += [box for box in anglers if water.is_near(box, limit)]
        rods = [
            Rod(box, line, water.is_near(box, limit))
            for box, line in self._find_rods(image, targets)
        ]
        return Findings(people, rods)

    def _find_people(
        self, image: np.ndarray, water: WaterMap, known: Sequence[Box]
    ) -> list[tuple[Box, float]]:
        found: list[tuple[Box, float]] = []
        for item in self._people.detect(image):
            if item.label != self._config.person_label or water.is_on_water(item.bbox):
                continue
            if item.confidence < self._config.new_person_conf and not any(
                overlap(item.bbox, box) >= SAME_PERSON_OVERLAP for box in known
            ):
                continue
            found.append((item.bbox, item.confidence))

        ratio = self._config.size_filter
        if ratio > 0 and len(found) >= MIN_PEOPLE_FOR_SIZE_FILTER:
            median = statistics.median(diagonal(box) for box, _ in found)
            found = [
                (box, score) for box, score in found
                if median / ratio <= diagonal(box) <= median * ratio
            ]
        return found

    def _find_rods(self, image: np.ndarray, targets: Sequence[Box]) -> list[tuple[Box, Line]]:
        size = self._config.tile_size
        boxes: list[Box] = []
        scores: list[float] = []
        for left, top in select_tiles(image.shape[1], image.shape[0], size, targets):
            for item in self._rods.detect(image[top:top + size, left:left + size]):
                boxes.append(shift(item.bbox, left, top))
                scores.append(item.confidence)
        if not boxes:
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kept = nms(np.array(boxes, np.float32), np.array(scores, np.float32), 0.45)
        rods = [(boxes[i], _rod_line(gray, boxes[i])) for i in kept]
        return [(box, line) for box, line in rods if line is not None]


def select_tiles(
    width: int, height: int, size: int, targets: Sequence[Box]
) -> list[tuple[int, int]]:
    """為每個目標挑選中心最接近的區塊，回傳不重複的左上角座標。"""
    step = size * 5 // 6  # 相鄰區塊重疊 1/6，避免釣竿剛好被切斷
    grid = sorted({
        (max(0, min(x, width - size)), max(0, min(y, height - size)))
        for y in range(0, height, step)
        for x in range(0, width, step)
    })
    chosen: set[tuple[int, int]] = set()
    for x1, y1, x2, y2 in targets:
        cx, cy = (x1 + x2 - size) / 2, (y1 + y2 - size) / 2
        chosen.add(min(grid, key=lambda origin: math.hypot(origin[0] - cx, origin[1] - cy)))
    return sorted(chosen)


def _rod_line(gray: np.ndarray, box: Box) -> Line | None:
    """以框內最長的線段估計竿身；找不到明顯線段時視為誤報。"""
    height, width = gray.shape
    left, top = max(0, int(box[0])), max(0, int(box[1]))
    right, bottom = min(width, math.ceil(box[2])), min(height, math.ceil(box[3]))
    region = gray[top:bottom, left:right]
    if min(region.shape) < 3:
        return None
    segments = cv2.createLineSegmentDetector().detect(region)[0]
    if segments is None or len(segments) == 0:  # 不同 OpenCV 版本的回傳方式不同
        return None
    x1, y1, x2, y2 = max(
        segments.reshape(-1, 4).tolist(), key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1])
    )
    if math.hypot(x2 - x1, y2 - y1) < MIN_ROD_LENGTH:
        return None
    return shift((x1, y1, x2, y2), left, top)
