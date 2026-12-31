"""從影片挑出要標註的畫面，並以現有模型產生初步的框。"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from src.capture.rtsp_reader import limit_size
from src.config import AppConfig, ModelConfig
from src.inference import Detector
from src.inference.detector import nms

DISPLAY_NAMES = {"person": "人物", "fishing_rod": "釣竿"}
TRAIN_UNTIL = 0.70  # 影片前 70% 供訓練
VAL_FROM = 0.78     # 最後 22% 供驗證；中間留空，避免相鄰的相似畫面分屬兩邊
MAYBE_CONF = 0.12   # 介於此值與正式門檻之間的框顯示為虛線，由人決定

# 一個框：(類別索引, 信心, x1, y1, x2, y2)
Found = tuple[int, float, float, float, float, float]
Finder = Callable[[np.ndarray], list[tuple[Found, bool]]]


def pick_times(duration: float, every: float) -> list[tuple[float, str]]:
    """依固定間隔挑選時間點，並標明屬於訓練或驗證；跳過中間的緩衝段。"""
    result: list[tuple[float, str]] = []
    time = 0.0
    while time < duration * TRAIN_UNTIL:
        result.append((round(time, 2), "train"))
        time += every
    time = duration * VAL_FROM
    while time < duration - 0.05:
        result.append((round(time, 2), "val"))
        time += every
    return result


def tile_origins(width: int, height: int, size: int) -> list[tuple[int, int]]:
    """以約三成重疊的方形區塊涵蓋整張畫面。"""
    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        count = -(-(length - size) // max(1, int(size * 0.7))) + 1
        return [round(i * (length - size) / (count - 1)) for i in range(count)]

    return [(x, y) for y in starts(height) for x in starts(width)]


def build_finder(config: AppConfig, classes: list[str]) -> Finder:
    """以設定檔中的模型產生初步的框；釣竿等小物件以區塊方式檢查整張畫面。"""
    jobs: list[tuple[Detector, ModelConfig, float, int | None]] = []
    sure = config.angler.new_person_conf if config.angler else config.model.conf_threshold
    jobs.append((_low_conf_detector(config.model), config.model, sure, None))
    if config.angler:
        rod = config.angler.rod_model
        jobs.append((_low_conf_detector(rod), rod, rod.conf_threshold, config.angler.tile_size))

    def find(image: np.ndarray) -> list[tuple[Found, bool]]:
        height, width = image.shape[:2]
        result: list[tuple[Found, bool]] = []
        for detector, model, threshold, tile in jobs:
            found: list[Found] = []
            origins = tile_origins(width, height, tile) if tile else [(0, 0)]
            for left, top in origins:
                part = image[top:top + tile, left:left + tile] if tile else image
                for item in detector.detect(part):
                    if item.label in classes:
                        x1, y1, x2, y2 = item.bbox
                        found.append((classes.index(item.label), item.confidence,
                                      x1 + left, y1 + top, x2 + left, y2 + top))
            result += [(box, box[1] >= threshold) for box in _merge(found, model.iou_threshold)]
        return result

    return find


def _low_conf_detector(model: ModelConfig) -> Detector:
    return Detector(model.model_copy(update={"conf_threshold": MAYBE_CONF}))


def _merge(found: list[Found], iou: float) -> list[Found]:
    """去除重複的框；被大框包住大部分的小框（區塊邊緣切出的殘框）也一併移除。"""
    if not found:
        return []
    boxes = np.array([item[2:] for item in found], np.float32)
    kept: list[Found] = []
    for index in nms(boxes, np.array([item[1] for item in found], np.float32), iou):
        box = found[index]
        if all(_contained(box, other) < 0.6 for other in kept):
            kept.append(box)
    return kept


def _contained(a: Found, b: Found) -> float:
    width = min(a[4], b[4]) - max(a[2], b[2])
    height = min(a[5], b[5]) - max(a[3], b[3])
    smaller = min((a[4] - a[2]) * (a[5] - a[3]), (b[4] - b[2]) * (b[5] - b[3]))
    return max(0.0, width) * max(0.0, height) / max(1.0, smaller)


def read_frames(
    video: Path, every: float | None, max_side: int | None
) -> list[tuple[float, str, np.ndarray]]:
    """讀取挑選的畫面，並縮到與 MVP 相同的大小。"""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if not capture.isOpened() or fps <= 0 or total <= 0:
        raise ValueError(f"無法讀取影片：{video.name}")
    duration = total / fps
    times = pick_times(duration, every or max(0.5, duration / 27))
    wanted = {int(time * fps): (time, split) for time, split in times}
    frames: list[tuple[float, str, np.ndarray]] = []
    for index in range(int(total)):  # 依序讀取，避免部分編碼格式跳轉不準
        if not capture.grab():
            break
        if index in wanted:
            ok, image = capture.retrieve()
            if ok:
                frames.append((*wanted[index], limit_size(image, max_side)))
    capture.release()
    return frames


def dataset_name(video: Path) -> str:
    """以檔名產生只含英數字的名稱；中文檔名補上短碼以免重複。"""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", video.stem).strip("-")
    if slug != video.stem:
        code = hashlib.sha256(video.stem.encode()).hexdigest()[:4]
        slug = f"{slug or 'video'}-{code}"
    return slug
