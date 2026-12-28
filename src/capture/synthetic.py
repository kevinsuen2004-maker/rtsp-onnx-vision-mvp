"""模擬場景：產生動態畫面，並提供同一時間點的物件真實位置。

畫面與模擬偵測框都由 :func:`scene_objects` 推導，因此兩者會互相對齊。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 1280, 720, 25.0


@dataclass(frozen=True, slots=True)
class SceneObject:
    """模擬物件；box 為 (x1, y1, x2, y2)，單位是相對畫面寬高的比例。"""

    label: str
    confidence: float
    box: tuple[float, float, float, float]
    color: tuple[int, int, int]


# 類別、中心 y、寬、高、橫越畫面秒數（負值代表由右往左）、起始相位、BGR 顏色
_ACTORS: tuple[tuple[str, float, float, float, float, float, tuple[int, int, int]], ...] = (
    ("car", 0.56, 0.17, 0.14, 9.0, 0.0, (60, 60, 200)),
    ("truck", 0.75, 0.24, 0.22, -14.0, 0.35, (170, 120, 50)),
    ("person", 0.88, 0.045, 0.21, 22.0, 0.55, (70, 170, 90)),
)


def scene_objects(timestamp: float) -> list[SceneObject]:
    """計算指定時間（Unix 秒）畫面內的物件；完全離開畫面者不回傳。"""
    objects: list[SceneObject] = []
    for label, center_y, width, height, period, phase, color in _ACTORS:
        progress = (timestamp / period + phase) % 1.0
        center_x = -width / 2 + progress * (1 + width)
        box = (
            max(0.0, center_x - width / 2),
            center_y - height / 2,
            min(1.0, center_x + width / 2),
            min(1.0, center_y + height / 2),
        )
        if box[2] - box[0] < 0.01:
            continue
        confidence = 0.8 + 0.12 * math.sin(timestamp * 1.7 + phase * 10)
        objects.append(SceneObject(label, confidence, box, color))
    return objects


def _build_background() -> np.ndarray:
    """繪製不會變動的背景（天空、道路、人行道）。"""
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    image[:] = (150, 125, 95)
    for x, top in zip(range(0, WIDTH, 160), (150, 90, 190, 120, 60, 170, 110, 140)):
        cv2.rectangle(image, (x + 8, top), (x + 150, 330), (95, 88, 80), -1)
        for wy in range(top + 20, 310, 36):
            for wx in range(x + 24, x + 136, 32):
                cv2.rectangle(image, (wx, wy), (wx + 14, wy + 18), (140, 190, 205), -1)
    cv2.rectangle(image, (0, 330), (WIDTH, 620), (72, 70, 68), -1)
    cv2.rectangle(image, (0, 620), (WIDTH, HEIGHT), (135, 138, 140), -1)
    for x in range(0, WIDTH, 120):
        cv2.rectangle(image, (x, 460), (x + 64, 467), (215, 215, 215), -1)
    return image


def _draw_object(image: np.ndarray, item: SceneObject) -> None:
    """以簡單圖形繪製單一物件。"""
    x1, x2 = int(item.box[0] * WIDTH), int(item.box[2] * WIDTH)
    y1, y2 = int(item.box[1] * HEIGHT), int(item.box[3] * HEIGHT)
    w, h = x2 - x1, y2 - y1
    if item.label == "person":
        radius = max(2, w // 4)
        cv2.circle(image, (x1 + w // 2, y1 + radius), radius, (140, 180, 225), -1)
        cv2.rectangle(image, (x1 + w // 5, y1 + radius * 2), (x2 - w // 5, y1 + h * 6 // 10), item.color, -1)
        cv2.rectangle(image, (x1 + w // 4, y1 + h * 6 // 10), (x1 + w * 9 // 20, y2), (90, 60, 40), -1)
        cv2.rectangle(image, (x1 + w * 11 // 20, y1 + h * 6 // 10), (x2 - w // 4, y2), (90, 60, 40), -1)
        return
    wheel = max(2, h // 6)
    cv2.rectangle(image, (x1, y1 + h * 2 // 5), (x2, y2 - wheel), item.color, -1)
    cv2.rectangle(image, (x1 + w // 5, y1), (x2 - w // 5, y1 + h // 2), item.color, -1)
    cv2.rectangle(image, (x1 + w // 4, y1 + h // 10), (x2 - w // 4, y1 + h * 2 // 5), (215, 200, 170), -1)
    for cx in (x1 + w // 5, x2 - w // 5):
        cv2.circle(image, (cx, y2 - wheel), wheel, (25, 25, 25), -1)


class SyntheticCapture:
    """介面與 ``cv2.VideoCapture`` 相容的模擬影像來源。"""

    def __init__(self) -> None:
        self._background: np.ndarray | None = _build_background()

    def isOpened(self) -> bool:  # noqa: N802 - 與 OpenCV 命名一致
        """是否仍可讀取。"""
        return self._background is not None

    def read(self) -> tuple[bool, np.ndarray | None]:
        """產生目前時間點的畫面。"""
        if self._background is None:
            return False, None
        now = time.time()
        image = self._background.copy()
        for item in scene_objects(now):
            _draw_object(image, item)
        clock = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
        cv2.putText(image, f"SIMULATED  {clock}", (WIDTH - 480, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return True, image

    def get(self, prop: int) -> float:
        """僅支援查詢 FPS，其餘屬性回傳 0。"""
        return FPS if prop == cv2.CAP_PROP_FPS else 0.0

    def set(self, prop: int, value: float) -> bool:
        """模擬來源不支援設定屬性。"""
        return False

    def release(self) -> None:
        """釋放背景影像。"""
        self._background = None
