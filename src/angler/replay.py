"""預先分析結果的產生、存檔與讀取。"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from src.angler.detector import AnglerDetector
from src.angler.tracker import AnglerTracker
from src.angler.types import ANGLER_LABEL, AnglerView, Line
from src.capture.rtsp_reader import limit_size
from src.config import AnglerConfig
from src.inference.detector import Detection

FORMAT_VERSION = 1


class AnalysisCancelled(Exception):
    """分析在完成前被取消。"""


@dataclass(frozen=True, slots=True)
class VideoInfo:
    """用來確認分析結果與影片相符。"""

    size_bytes: int
    width: int
    height: int
    fps: float

    @classmethod
    def read(cls, path: Path) -> VideoInfo:
        """讀取影片資訊。"""
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"無法開啟影片：{path}")
            return cls(
                path.stat().st_size,
                int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                round(capture.get(cv2.CAP_PROP_FPS), 3),
            )
        finally:
            capture.release()


@dataclass(frozen=True, slots=True)
class Analysis:
    """整支影片每一格的分析結果。"""

    video: VideoInfo
    frames: list[AnglerView]
    model_id: str | None = None  # 產生結果的模型版本；None 代表設定檔中的模型

    def at(self, position: int | None) -> AnglerView:
        """取得指定影格的結果；超出範圍時沿用最後一格。"""
        if position is None or not self.frames:
            return AnglerView([], [], [])
        return self.frames[min(position, len(self.frames) - 1)]


def analyze_video(
    path: Path,
    detector: AnglerDetector,
    config: AnglerConfig,
    on_progress: Callable[[int, int], None] = lambda done, total: None,
    *,
    max_side: int | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    model_id: str | None = None,
) -> Analysis:
    """逐格分析影片；每隔 ``detect_interval_seconds`` 偵測一次，其餘以光流追蹤。

    ``max_side`` 必須與播放時的縮小上限相同，結果座標才會對齊畫面。
    ``should_stop`` 回傳 True 時拋出 AnalysisCancelled。
    """
    info = VideoInfo.read(path)
    fps = info.fps if 1.0 <= info.fps <= 240.0 else 25.0
    step = max(1, round(fps * config.detect_interval_seconds))
    tracker = AnglerTracker(config.pair_distance_px)
    frames: list[AnglerView] = []
    capture = cv2.VideoCapture(str(path))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            if should_stop():
                raise AnalysisCancelled
            ok, image = capture.read()
            if not ok:
                break
            image = limit_size(image, max_side)
            index = len(frames)
            tracker.advance(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), index / fps)
            if index % step == 0:
                findings = detector.detect(image, tracker.boxes, tracker.angler_boxes)
                tracker.merge(findings, index / fps)
                on_progress(index, total)
            frames.append(tracker.view())
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"影片沒有可讀取的畫面：{path}")
    return Analysis(info, frames, model_id)


def save_analysis(analysis: Analysis, path: Path) -> None:
    """以 gzip JSON 存檔；先寫入暫存檔，避免中斷時留下不完整的檔案。"""
    video = analysis.video
    payload = {
        "version": FORMAT_VERSION,
        "model": analysis.model_id,
        "video": {
            "size_bytes": video.size_bytes, "width": video.width,
            "height": video.height, "fps": video.fps,
        },
        "frames": [
            {
                "people": [_pack(item) for item in view.people],
                "anglers": [_pack(item) for item in view.anglers],
                "rods": [[round(v, 1) for v in line] for line in view.rods],
            }
            for view in analysis.frames
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    temporary.replace(path)


def load_analysis(path: Path, video_path: Path, model_id: str | None = None) -> Analysis:
    """讀取分析結果，並確認它屬於這支影片，且由目前使用的模型產生。"""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload: dict[str, Any] = json.load(handle)
        if payload["version"] != FORMAT_VERSION:
            raise ValueError("格式版本不符")
        info = VideoInfo(**payload["video"])
        frames = [
            AnglerView(
                [_unpack("person", item) for item in frame["people"]],
                [_unpack(ANGLER_LABEL, item) for item in frame["anglers"]],
                [_line(line) for line in frame["rods"]],
            )
            for frame in payload["frames"]
        ]
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"無法讀取預先分析檔 {path}：{error}") from error
    if info != VideoInfo.read(video_path):
        raise ValueError(f"預先分析檔 {path.name} 與影片 {video_path.name} 不符，請重新分析")
    if payload.get("model") != model_id:
        raise ValueError(f"預先分析檔 {path.name} 是由其他版本的模型產生，請重新分析")
    return Analysis(info, frames, model_id)


def _pack(item: Detection) -> list[float]:
    return [*item.bbox, round(item.confidence, 4)]


def _unpack(label: str, values: list[float]) -> Detection:
    x1, y1, x2, y2, confidence = values
    return Detection(label, float(confidence), (int(x1), int(y1), int(x2), int(y2)))


def _line(values: list[float]) -> Line:
    x1, y1, x2, y2 = values
    return x1, y1, x2, y2
