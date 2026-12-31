"""在畫面上繪製偵測框、類別標籤、FPS 與 ROI 多邊形。"""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import cv2
import numpy as np

from src.config import RoiPolygon
from src.inference.detector import Detection

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_ROI_COLOR = (0, 215, 255)
_PERSON_COLOR = (0, 225, 255)
_ROD_COLOR = (255, 80, 0)
_ANGLER_COLOR = (0, 0, 255)
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (80, 175, 76), (54, 67, 244), (243, 150, 33), (176, 39, 156),
    (0, 152, 255), (136, 150, 0), (99, 30, 233), (72, 85, 121),
)


def roi_to_pixels(zone: RoiPolygon, width: int, height: int) -> np.ndarray:
    """將比例座標轉為像素座標，形狀 ``(N, 2)``、型別 int32。"""
    return np.rint(np.array(zone.points) * (width, height)).astype(np.int32)


def _color_for(label: str) -> tuple[int, int, int]:
    """同一類別固定使用同一顏色。"""
    return _PALETTE[zlib.crc32(label.encode()) % len(_PALETTE)]


def _draw_tag(
    image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: float
) -> None:
    """以 (x, y) 為左下角繪製帶底色的文字，並限制在畫面內。"""
    thickness = max(1, round(scale * 2))
    (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    x = max(0, min(x, image.shape[1] - text_w - 6))
    y = max(text_h + baseline + 4, y)
    cv2.rectangle(image, (x, y - text_h - baseline - 4), (x + text_w + 6, y), color, -1)
    # 依底色亮度選擇黑字或白字
    luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    text_color = (0, 0, 0) if luminance > 140 else (255, 255, 255)
    cv2.putText(image, text, (x + 3, y - baseline - 1), _FONT, scale, text_color,
                thickness, cv2.LINE_AA)


def annotate(
    image: np.ndarray,
    detections: Sequence[Detection],
    zones: Sequence[RoiPolygon] = (),
    fps: float | None = None,
) -> np.ndarray:
    """回傳繪製完成的新影像，不修改輸入。"""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    scale = max(0.4, height / 1200)
    line = max(1, round(height / 360))

    if zones:
        polygons = [roi_to_pixels(zone, width, height) for zone in zones]
        overlay = canvas.copy()
        for polygon in polygons:
            cv2.fillPoly(overlay, [polygon], _ROI_COLOR)
        canvas = cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0)
        for index, (zone, polygon) in enumerate(zip(zones, polygons), start=1):
            cv2.polylines(canvas, [polygon], True, _ROI_COLOR, line, cv2.LINE_AA)
            # OpenCV 內建字型不支援中文，非 ASCII 名稱改以編號顯示
            name = zone.name if zone.name.isascii() else f"zone-{index}"
            x, y = polygon[polygon[:, 1].argmin()]
            _draw_tag(canvas, name, int(x), int(y), _ROI_COLOR, scale)

    for item in detections:
        x1, y1, x2, y2 = item.bbox
        color = _color_for(item.label)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, line)
        _draw_tag(canvas, f"{item.label} {item.confidence:.2f}", x1, y1, color, scale)

    if fps is not None:
        _draw_status(canvas, f"FPS {fps:.1f}", scale)
    return canvas


def annotate_anglers(
    image: np.ndarray,
    people: Sequence[Detection],
    anglers: Sequence[Detection],
    rods: Sequence[tuple[float, float, float, float]],
    status: str,
) -> np.ndarray:
    """繪製釣客分析結果：人物黃框、釣竿藍線、疑似釣客紅框。"""
    canvas = image.copy()
    height = canvas.shape[0]
    scale = max(0.4, height / 1200)
    line = max(1, round(height / 360))
    for item in people:  # 人物較多，只畫框以免標籤互相遮蓋
        x1, y1, x2, y2 = item.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _PERSON_COLOR, line)
    for rod in rods:
        x1, y1, x2, y2 = (round(v) for v in rod)
        cv2.line(canvas, (x1, y1), (x2, y2), _ROD_COLOR, line, cv2.LINE_AA)
    for item in anglers:
        x1, y1, x2, y2 = item.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _ANGLER_COLOR, line)
        _draw_tag(canvas, "angler?", x1, y1, _ANGLER_COLOR, scale)
    _draw_status(canvas, status, scale)
    return canvas


def _draw_status(image: np.ndarray, text: str, scale: float) -> None:
    """在左上角顯示狀態文字。"""
    _draw_tag(image, text, 8, round(44 * scale) + 8, (40, 40, 40), scale * 1.2)
