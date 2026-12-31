"""單張畫面的人物與釣竿偵測，並套用大小與水面規則。

人物以整張畫面放大後辨識一次；釣竿很細，改為只裁切水邊人物附近的區塊辨識，
在保留細節的同時大幅減少推論次數。
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from src.angler.geometry import WaterMap, diagonal, overlap, shift
from src.angler.types import Box, Findings, Line, Person, Rod
from src.config import AnglerConfig
from src.inference.detector import Detector, nms

MIN_PEOPLE_FOR_SIZE_FILTER = 5  # 人數太少時中位數不可靠
SAME_PERSON_OVERLAP = 0.5
MATCH_OVERLAP = 0.3  # 追蹤框可能稍微偏移，配對時放寬
MIN_ROD_LENGTH = 5
TILE_MARGIN = 24  # 人物周圍需一併檢查釣竿的範圍（像素）


class AnglerDetector:
    """組合人物與釣竿模型。"""

    def __init__(self, people: Detector, rods: Detector, config: AnglerConfig) -> None:
        self._people = people
        self._rods = rods
        self._config = config

    def detect(
        self,
        image: np.ndarray,
        known: Mapping[int, Box] | None = None,
        anglers: Sequence[Box] = (),
        with_rods: bool = True,
    ) -> Findings:
        """偵測一張 BGR 畫面。

        Args:
            image: 原始畫面。
            known: 這張畫面上追蹤中的人物框，以追蹤編號為鍵；與其重疊的低信心偵測仍會
                保留，用來更新位置。
            anglers: 已標為釣客的框，附近一定會檢查釣竿。
            with_rods: 是否檢查釣竿；只更新人物時較快。
        """
        water = WaterMap(image)
        limit = self._config.water_near_px
        known = known or {}
        found = self._find_people(image, water, list(known.values()))
        matches = match_tracks([box for box, _ in found], known)
        people = [
            Person(box, score, water.is_near(box, limit), track_id)
            for (box, score), track_id in zip(found, matches)
        ]
        if not with_rods:
            return Findings(people)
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
        kept: list[tuple[Box, float]] = []
        for box, score in found:  # 已依信心由高到低排列，同一人只保留一框
            if all(overlap(box, other) < SAME_PERSON_OVERLAP for other, _ in kept):
                kept.append((box, score))
        return kept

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


def match_tracks(boxes: Sequence[Box], known: Mapping[int, Box]) -> list[int | None]:
    """將偵測框與同一張畫面上的追蹤框一對一配對，重疊最多者優先。"""
    pairs = sorted(
        (
            (overlap(box, other), index, track_id)
            for index, box in enumerate(boxes)
            for track_id, other in known.items()
        ),
        reverse=True,
    )
    result: list[int | None] = [None] * len(boxes)
    used: set[int] = set()
    for score, index, track_id in pairs:
        if score < MATCH_OVERLAP:
            break
        if result[index] is None and track_id not in used:
            result[index] = track_id
            used.add(track_id)
    return result


def select_tiles(
    width: int, height: int, size: int, targets: Sequence[Box]
) -> list[tuple[int, int]]:
    """以盡量少的區塊涵蓋所有目標與其周圍，回傳區塊左上角座標。

    每次選擇能涵蓋最多剩餘目標的區塊；候選區塊的角落對齊某個目標的外圍。
    """
    remaining = [_expand(box, TILE_MARGIN, width, height) for box in targets]
    tiles: list[tuple[int, int]] = []
    while remaining:
        candidates = {
            (_clamp(x, width - size), _clamp(y, height - size))
            for x1, y1, x2, y2 in remaining
            for x in (x1, x2 - size)
            for y in (y1, y2 - size)
        }
        best = max(
            sorted(candidates),
            key=lambda origin: sum(_covers(origin, size, box) for box in remaining),
        )
        tiles.append(best)
        left = [box for box in remaining if not _covers(best, size, box)]
        # 比區塊還大的目標無法完整涵蓋，仍視為已處理以免無窮迴圈
        remaining = left if len(left) < len(remaining) else remaining[1:]
    return sorted(set(tiles))


def _expand(box: Box, margin: int, width: int, height: int) -> Box:
    return (
        max(0, box[0] - margin), max(0, box[1] - margin),
        min(width, box[2] + margin), min(height, box[3] + margin),
    )


def _clamp(value: float, limit: int) -> int:
    return max(0, min(int(value), limit))


def _covers(origin: tuple[int, int], size: int, box: Box) -> bool:
    """區塊是否完整包含框；允許 1 像素的取整誤差。"""
    left, top = origin
    return (
        left <= box[0] + 1 and top <= box[1] + 1
        and left + size >= box[2] - 1 and top + size >= box[3] - 1
    )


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
