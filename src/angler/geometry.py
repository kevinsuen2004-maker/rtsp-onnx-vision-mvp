"""框的重疊、距離與水面判斷。"""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.angler.types import Box

MIN_WATER_RATIO = 0.01  # 水面少於此比例時視為畫面中沒有水


def overlap(a: Box, b: Box) -> float:
    """交集佔較小框的比例；同一人的大小框也能視為重疊。"""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height / max(1.0, smaller)


def gap(a: Box, b: Box) -> float:
    """兩框邊緣的最短距離，重疊時為 0。"""
    return math.hypot(max(a[0] - b[2], b[0] - a[2], 0), max(a[1] - b[3], b[1] - a[3], 0))


def diagonal(box: Box) -> float:
    """對角線長度。"""
    return math.hypot(box[2] - box[0], box[3] - box[1])


def shift(box: Box, dx: float, dy: float) -> Box:
    """平移框或線段。"""
    return box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy


class WaterMap:
    """依顏色找出大片水面，供水邊判斷與排除水面誤報。"""

    def __init__(self, image: np.ndarray) -> None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        candidate = cv2.inRange(hsv, (75, 55, 25), (130, 255, 255))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
        large = np.zeros(count, dtype=bool)
        large[1:] = stats[1:, cv2.CC_STAT_AREA] >= 0.03 * candidate.size
        self.mask: np.ndarray = large[np.asarray(labels, dtype=np.intp)]
        self._distance: np.ndarray | None = None
        if self.mask.mean() >= MIN_WATER_RATIO:
            land = np.where(self.mask, 0, 255).astype(np.uint8)
            self._distance = cv2.distanceTransform(land, cv2.DIST_L2, 3)

    def is_near(self, box: Box, limit: float) -> bool:
        """框是否在水邊 ``limit`` 像素內；limit 為 0 或畫面中沒有水時不限制。"""
        if limit <= 0 or self._distance is None:
            return True
        x1, y1, x2, y2 = self._clip(box)
        return float(self._distance[y1:y2, x1:x2].min()) <= limit

    def is_on_water(self, box: Box) -> bool:
        """框的下半部與整體都是水面時為 True；探出水面的人仍會保留。"""
        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1
        feet = self._clip((x1 + width * 0.25, y1 + height * 0.7, x1 + width * 0.75, y2))
        whole = self._clip(box)
        return self._ratio(feet) >= 0.7 and self._ratio(whole) >= 0.8

    def _ratio(self, box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = box
        return float(self.mask[y1:y2, x1:x2].mean())

    def _clip(self, box: Box) -> tuple[int, int, int, int]:
        """限制在畫面內，且至少保留一個像素。"""
        height, width = self.mask.shape
        x1 = max(0, min(width - 1, int(box[0])))
        y1 = max(0, min(height - 1, int(box[1])))
        x2 = max(x1 + 1, min(width, int(math.ceil(box[2])) + 1))
        y2 = max(y1 + 1, min(height, int(math.ceil(box[3])) + 1))
        return x1, y1, x2, y2
