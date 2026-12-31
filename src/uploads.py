"""上傳影片的存放：每路串流只保留一支，上傳新的就取代舊的。"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)

VIDEO_SUFFIX = ".mp4"
ANALYSIS_SUFFIX = ".json.gz"
META_NAME = "current.json"
MAX_NAME_LENGTH = 120
DELETE_ATTEMPTS = 5
DELETE_RETRY_SECONDS = 0.2

_VIDEO_ID = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True, slots=True)
class UploadedVideo:
    """一支上傳的影片；檔案以 id 命名，name 只供顯示。"""

    id: str
    name: str
    path: Path

    @property
    def analysis_path(self) -> Path:
        """這支影片的預先分析檔；與影片同名，因此不會套用到別支影片。"""
        return self.path.with_name(self.id + ANALYSIS_SUFFIX)

    def remove(self) -> None:
        """刪除影片與預先分析檔（阻塞呼叫）；兩者都必須已停止使用。"""
        remove_file(self.path)
        remove_file(self.analysis_path)


class UploadStore:
    """單一串流的上傳資料夾。

    每次上傳都使用新的檔名而不覆寫舊檔，因為 Windows 會鎖住播放中的檔案；
    舊檔在停止播放後才刪除，仍刪不掉時留到下次啟動清理。
    """

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self.current = self._load()
        self._remove_leftovers()

    def create(self, name: str) -> UploadedVideo:
        """產生新影片的存放位置；檔案由呼叫端寫入。"""
        self._directory.mkdir(parents=True, exist_ok=True)
        video_id = uuid.uuid4().hex
        return UploadedVideo(video_id, clean_name(name), self._path(video_id))

    def commit(self, video: UploadedVideo) -> UploadedVideo | None:
        """設為目前的影片，並回傳被取代、待刪除的影片。"""
        temporary = self._directory / f"{META_NAME}.tmp"
        temporary.write_text(
            json.dumps({"id": video.id, "name": video.name}, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(self._directory / META_NAME)
        previous, self.current = self.current, video
        return previous

    def _path(self, video_id: str) -> Path:
        return self._directory / f"{video_id}{VIDEO_SUFFIX}"

    def _load(self) -> UploadedVideo | None:
        """讀取上次執行時留下的影片；紀錄或檔案不完整時視為沒有。"""
        try:
            meta = json.loads((self._directory / META_NAME).read_text(encoding="utf-8"))
            video_id, name = str(meta["id"]), clean_name(str(meta["name"]))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning("無法讀取上傳紀錄 %s：%s", self._directory / META_NAME, error)
            return None
        if not _VIDEO_ID.fullmatch(video_id) or not self._path(video_id).is_file():
            return None
        return UploadedVideo(video_id, name, self._path(video_id))

    def _remove_leftovers(self) -> None:
        """刪除中斷的上傳、分析與先前刪不掉的舊檔；只處理本類別命名的檔案。"""
        kept = {self.current.path, self.current.analysis_path} if self.current else set()
        for path in self._directory.glob("*"):
            video_id, _, suffix = path.name.partition(".")
            ours = f".{suffix}" in (VIDEO_SUFFIX, ANALYSIS_SUFFIX, f"{ANALYSIS_SUFFIX}.tmp")
            if ours and _VIDEO_ID.fullmatch(video_id) and path not in kept:
                remove_file(path, attempts=1)


def clean_name(name: str) -> str:
    """去除路徑與控制字元，只留下可顯示的檔名。"""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    return "".join(char for char in base if char.isprintable()).strip()[:MAX_NAME_LENGTH]


def check_video(path: Path) -> None:
    """確認影片可以播放且長度已知；無法使用時拋出 ValueError。"""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or not capture.read()[0]:
            raise ValueError("無法讀取這支影片，檔案可能已損壞或不是 MP4")
        if capture.get(cv2.CAP_PROP_FRAME_COUNT) < 1:
            raise ValueError("無法取得影片長度，請重新轉檔後再上傳")
    finally:
        capture.release()


def remove_file(path: Path, attempts: int = DELETE_ATTEMPTS) -> None:
    """刪除檔案（阻塞呼叫）；檔案仍被占用時稍候重試，最後仍失敗則只記錄。"""
    for attempt in range(1, attempts + 1):
        try:
            path.unlink(missing_ok=True)
            return
        except OSError as error:
            if attempt == attempts:
                logger.warning("無法刪除 %s，下次啟動時再清理：%s", path.name, error)
            else:
                time.sleep(DELETE_RETRY_SECONDS)
