"""以光流估計人物與鏡頭在兩張灰階畫面之間的移動。"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from src.angler.types import Box

MIN_POINTS = 4
MIN_CAMERA_POINTS = 8
CAMERA_SCALE = 0.5  # 鏡頭移動以縮小的畫面估計，速度約為原本的三倍


def track_boxes(
    previous: np.ndarray, current: np.ndarray, boxes: Sequence[Box]
) -> list[tuple[float, float] | None]:
    """回傳每個框的位移；特徵不足或前後向光流不一致時為 None。

    所有框的角點合併成一次光流計算，影像金字塔只需建立一次。
    """
    corners = [_corners(previous, box) for box in boxes]
    points = [item for item in corners if item is not None]
    if not points:
        return [None] * len(boxes)
    start = np.concatenate(points)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, start, None)
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
    valid = (status.ravel() == 1) & (back_status.ravel() == 1)
    valid &= np.linalg.norm((back - start).reshape(-1, 2), axis=1) < 1
    delta = (moved - start).reshape(-1, 2)

    shifts: list[tuple[float, float] | None] = []
    offset = 0
    for item in corners:
        if item is None:
            shifts.append(None)
            continue
        part = slice(offset, offset + len(item))
        offset += len(item)
        good = delta[part][valid[part]]
        if len(good) < MIN_POINTS:
            shifts.append(None)
        else:
            dx, dy = np.median(good, axis=0).tolist()
            shifts.append((dx, dy))
    return shifts


def camera_motion(previous: np.ndarray, current: np.ndarray) -> np.ndarray | None:
    """估計鏡頭移動的 2x3 仿射矩陣；畫面特徵不足時為 None。"""
    previous, current = (
        cv2.resize(image, None, fx=CAMERA_SCALE, fy=CAMERA_SCALE, interpolation=cv2.INTER_AREA)
        for image in (previous, current)
    )
    points = cv2.goodFeaturesToTrack(previous, 250, 0.01, 8)
    if points is None:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    valid = status.ravel() == 1
    if valid.sum() < MIN_CAMERA_POINTS:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(
        points[valid], moved[valid], ransacReprojThreshold=1
    )
    if matrix is None:
        return None
    return np.asarray(matrix, dtype=np.float64) * [1, 1, 1 / CAMERA_SCALE]


def warp_box(box: Box, matrix: np.ndarray) -> Box:
    """套用仿射矩陣後取外接框。"""
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]]) @ matrix.T
    left, top = corners.min(axis=0).tolist()
    right, bottom = corners.max(axis=0).tolist()
    return left, top, right, bottom


def warp_line(line: Box, matrix: np.ndarray) -> Box:
    """套用仿射矩陣至線段兩端。"""
    x1, y1, x2, y2 = line
    (ax, ay), (bx, by) = (np.array([[x1, y1, 1], [x2, y2, 1]]) @ matrix.T).tolist()
    return ax, ay, bx, by


def _corners(image: np.ndarray, box: Box) -> np.ndarray | None:
    """在框內找角點；只處理框附近以節省時間。"""
    height, width = image.shape
    x1, y1, x2, y2 = (round(v) for v in box)
    left, top = max(0, x1 - 4), max(0, y1 - 4)  # 外擴讓框邊緣的梯度正確
    right, bottom = min(width, x2 + 4), min(height, y2 + 4)
    if right - left < 3 or bottom - top < 3:
        return None
    mask = np.zeros((bottom - top, right - left), np.uint8)
    mask[max(0, y1) - top:max(0, y2) - top, max(0, x1) - left:max(0, x2) - left] = 255
    points = cv2.goodFeaturesToTrack(image[top:bottom, left:right], 40, 0.01, 2, mask=mask)
    if points is None or len(points) < MIN_POINTS:
        return None
    return points + np.array([left, top], np.float32)
