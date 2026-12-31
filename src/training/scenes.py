"""標註資料：每支影片是一個場景，新場景會累積，重訓時一併使用，避免忘記舊場景。"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import zipfile
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from src.training.models import read_json
from src.training.proposals import Found, dataset_name

logger = logging.getLogger(__name__)

SCENE_NAME = "scene.json"
SAME_FRAME_SECONDS = 0.3   # 時間差小於此值視為同一張畫面，不重複加入
FLAG_GUARD_SECONDS = 2.0   # 手動標記的畫面用於訓練，前後此範圍內的畫面不可再當驗證
MAX_IMAGE_BYTES = 32 * 1024**2

_NAME = re.compile(r"[A-Za-z0-9_-]{1,100}")
Pixel = Annotated[float, Field(allow_inf_nan=False)]


class LabelBox(BaseModel):
    """一個標註框（像素）；pending 代表模型不確定、尚未經人確認。"""

    c: int = Field(ge=0)
    x1: Pixel
    y1: Pixel
    x2: Pixel
    y2: Pixel
    pending: bool = False


class FrameLabels(BaseModel):
    """一張畫面的標註內容。"""

    done: bool
    boxes: list[LabelBox] = Field(max_length=2000)


class SceneFrame(FrameLabels):
    """場景中的一張畫面；time 為影片中的秒數。"""

    file: str
    time: float
    width: int
    height: int
    split: str                    # train、val，或不使用的 gap
    flagged: bool = False         # 由使用者在播放時標記
    ready: bool = False           # 已產生初步的框，可以開始標註
    initial: list[LabelBox] = []  # 初步的框，供「還原」使用


class Scene(BaseModel):
    """一個場景的所有標註畫面。"""

    id: str
    source: str
    classes: list[str]
    video_bytes: int | None = None  # 區分同名但內容不同的影片
    frames: list[SceneFrame] = []

    def split_of(self, frame: SceneFrame) -> str:
        """實際用途：驗證畫面太接近手動標記的訓練畫面時不使用，成績才不會虛高。"""
        if frame.split == "val" and any(
            other.flagged and abs(other.time - frame.time) < FLAG_GUARD_SECONDS
            for other in self.frames
        ):
            return "gap"
        return frame.split

    def done_frames(self, split: str | None = None) -> list[SceneFrame]:
        """已完成標註且會使用的畫面。"""
        return [
            frame for frame in self.frames
            if frame.done and self.split_of(frame) in ((split,) if split else ("train", "val"))
        ]


class SceneStore:
    """以資料夾存放場景；所有寫入都經過同一把鎖。"""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.RLock()

    def scenes(self) -> list[Scene]:
        """所有場景，依名稱排列。"""
        paths = sorted(self._directory.glob(f"*/{SCENE_NAME}"))
        return [scene for path in paths if (scene := self.get(path.parent.name))]

    def changed_at(self) -> float:
        """最近一次修改標註的時間；沒有場景時為 0。"""
        paths = self._directory.glob(f"*/{SCENE_NAME}")
        return max((path.stat().st_mtime for path in paths), default=0.0)

    def get(self, scene_id: str) -> Scene | None:
        """讀取場景；不存在或內容損壞時為 None。"""
        if not _NAME.fullmatch(scene_id):
            return None
        path = self._directory / scene_id / SCENE_NAME
        try:
            with self._lock:
                return Scene.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValidationError) as error:
            logger.warning("無法讀取場景 %s：%s", scene_id, error)
            return None

    def open(self, source: str, classes: list[str], video_bytes: int | None) -> Scene:
        """取得這支影片的場景，沒有就建立；同名但內容不同的影片會分開。"""
        base = dataset_name(Path(source))[:80]
        with self._lock:
            for number in range(1, 1000):
                scene_id = base if number == 1 else f"{base}-{number}"
                scene = self.get(scene_id)
                if scene is None:
                    if (self._directory / scene_id / SCENE_NAME).exists():
                        continue  # 內容損壞的場景保留原檔，不覆寫
                    scene = Scene(
                        id=scene_id, source=source, classes=classes, video_bytes=video_bytes
                    )
                    self._save(scene)
                    return scene
                same = None in (scene.video_bytes, video_bytes) or scene.video_bytes == video_bytes
                if same and scene.classes == classes:
                    if scene.video_bytes is None and video_bytes is not None:
                        scene.video_bytes = video_bytes
                        self._save(scene)
                    return scene
        raise ValueError("同名的場景太多")

    def add_frame(
        self, scene_id: str, time: float, split: str, image: np.ndarray, flagged: bool = False
    ) -> bool:
        """加入一張等待產生初步框的畫面；已有同一張時不重複加入，回傳是否新增。"""
        with self._lock:
            scene = self._require(scene_id)
            same = min(
                (f for f in scene.frames if abs(f.time - time) < SAME_FRAME_SECONDS),
                key=lambda f: abs(f.time - time), default=None,
            )
            if same is not None:
                if flagged and not same.flagged:
                    same.flagged, same.split = True, "train"
                    self._save(scene)
                return False
            file = f"{scene.id}_{time:07.2f}".replace(".", "-")
            self._write_image(scene.id, file, _encode(image))
            scene.frames.append(SceneFrame(
                file=file, time=time, width=image.shape[1], height=image.shape[0],
                split="train" if flagged else split, flagged=flagged, done=False, boxes=[],
            ))
            scene.frames.sort(key=lambda f: f.time)
            self._save(scene)
            return True

    def set_proposals(self, scene_id: str, file: str, found: list[tuple[Found, bool]]) -> None:
        """寫入模型產生的初步框。"""
        boxes = [
            LabelBox(c=c, x1=x1, y1=y1, x2=x2, y2=y2, pending=not sure)
            for (c, _, x1, y1, x2, y2), sure in found
        ]
        with self._lock:
            scene = self._require(scene_id)
            for frame in scene.frames:
                if frame.file == file and not frame.ready:
                    frame.boxes = frame.initial = boxes
                    frame.ready = True
            self._save(scene)

    def save_labels(self, scene_id: str, labels: dict[str, FrameLabels]) -> None:
        """儲存人工修正的結果；只更新已可標註的畫面。"""
        with self._lock:
            scene = self._require(scene_id)
            for frame in scene.frames:
                update = labels.get(frame.file)
                if update is None or not frame.ready:
                    continue
                if any(box.c >= len(scene.classes) for box in update.boxes):
                    raise ValueError("標註含有未知的類別")
                frame.done, frame.boxes = update.done, update.boxes
            self._save(scene)

    def remove(self, scene_id: str) -> None:
        """刪除場景與其中的畫面。"""
        with self._lock:
            scene = self._require(scene_id)
            shutil.rmtree(self._directory / scene.id)

    def image_path(self, scene_id: str, file: str) -> Path | None:
        """畫面的檔案位置；名稱不合法或不存在時為 None。"""
        if not _NAME.fullmatch(scene_id) or not _NAME.fullmatch(file):
            return None
        path = self._directory / scene_id / f"{file}.jpg"
        return path if path.is_file() else None

    def read_image(self, scene_id: str, file: str) -> np.ndarray:
        """讀取一張畫面。"""
        path = self.image_path(scene_id, file)
        image = None if path is None else _decode(path.read_bytes())
        if image is None:
            raise ValueError(f"無法讀取標註畫面：{file}")
        return image

    def export(self, package: zipfile.ZipFile) -> list[str]:
        """將所有場景寫入訓練包，回傳寫入的場景。"""
        written = []
        for scene in self.scenes():
            frames = scene.done_frames()
            if not frames:
                continue
            root = f"datasets/{scene.id}"
            info = {
                "format": 1, "id": scene.id, "name": scene.id, "source": scene.source,
                "classes": scene.classes,
                "frames": [
                    {"file": f.file, "time": f.time, "split": scene.split_of(f),
                     "width": f.width, "height": f.height}
                    for f in frames
                ],
            }
            package.writestr(f"{root}/dataset.json", json.dumps(info, ensure_ascii=False))
            for frame in frames:
                path = self.image_path(scene.id, frame.file)
                if path is None:
                    raise ValueError(f"場景 {scene.id} 缺少畫面 {frame.file}")
                package.write(path, f"{root}/images/{frame.file}.jpg", zipfile.ZIP_STORED)
                package.writestr(f"{root}/labels/{frame.file}.txt", _to_yolo(frame))
            written.append(scene.id)
        return written

    def import_dataset(self, package: zipfile.ZipFile, classes: list[str]) -> Scene:
        """匯入單檔標註工具匯出的訓練包；已完成的標註會保留。

        同一張畫面還沒完成時，以匯入的標註取代，因此先準備畫面再匯入也不會遺失修正。
        """
        try:
            info = read_json(package, "dataset.json")
            name, source = str(info["name"]), str(info["source"])
            unknown = set(info["classes"]) - set(classes)
            if unknown:
                raise ValueError(f"訓練包含有這個用途沒有的類別：{'、'.join(sorted(unknown))}")
            order = [classes.index(item) for item in info["classes"]]
            frames = [self._read_frame(package, item, order) for item in info["frames"]]
        except (KeyError, TypeError, AttributeError, IndexError) as error:
            raise ValueError("訓練包的內容不完整") from error
        with self._lock:
            scene = self.open(name if Path(name).suffix else f"{name}.mp4", classes, None)
            known = list(scene.frames)
            for frame, data in frames:
                same = min(
                    (f for f in known if abs(f.time - frame.time) < SAME_FRAME_SECONDS),
                    key=lambda f: abs(f.time - frame.time), default=None,
                )
                if same is not None:
                    if not same.done:
                        self._write_image(scene.id, same.file, data)  # 框要對應匯入的畫面
                        same.width, same.height = frame.width, frame.height
                        same.boxes = same.initial = frame.boxes
                        same.done = same.ready = True
                        if not same.flagged:
                            same.split = frame.split
                    continue
                frame.file = f"{scene.id}_{frame.time:07.2f}".replace(".", "-")
                self._write_image(scene.id, frame.file, data)
                scene.frames.append(frame)
            scene.source = source
            scene.frames.sort(key=lambda f: f.time)
            self._save(scene)
        return scene

    @staticmethod
    def _read_frame(
        package: zipfile.ZipFile, item: dict[str, Any], order: list[int]
    ) -> tuple[SceneFrame, bytes]:
        file = str(item["file"])
        if package.getinfo(f"images/{file}.jpg").file_size > MAX_IMAGE_BYTES:
            raise ValueError(f"畫面 {file} 太大")
        data = package.read(f"images/{file}.jpg")
        image = _decode(data)
        if image is None or item["split"] not in ("train", "val"):
            raise ValueError(f"畫面 {file} 的內容不正確")
        height, width = image.shape[:2]
        boxes = []
        for line in package.read(f"labels/{file}.txt").decode("utf-8").splitlines():
            c, x, y, w, h = (float(value) for value in line.split())
            boxes.append(LabelBox(
                c=order[int(c)], x1=(x - w / 2) * width, y1=(y - h / 2) * height,
                x2=(x + w / 2) * width, y2=(y + h / 2) * height,
            ))
        return SceneFrame(
            file=file, time=float(item["time"]), width=width, height=height,
            split=item["split"], done=True, ready=True, boxes=boxes, initial=boxes,
        ), data

    def _require(self, scene_id: str) -> Scene:
        scene = self.get(scene_id)
        if scene is None:
            raise ValueError("找不到這個場景")
        return scene

    def _write_image(self, scene_id: str, file: str, data: bytes) -> None:
        (self._directory / scene_id / f"{file}.jpg").write_bytes(data)

    def _save(self, scene: Scene) -> None:
        """先寫入暫存檔再取代，中斷時不會損壞已有的標註。"""
        folder = self._directory / scene.id
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / f"{SCENE_NAME}.tmp"
        temporary.write_text(scene.model_dump_json(), encoding="utf-8")
        temporary.replace(folder / SCENE_NAME)


def _to_yolo(frame: SceneFrame) -> str:
    """YOLO 標註格式；不含未經確認的虛線框。"""
    lines = []
    for box in frame.boxes:
        x1, x2 = (min(max(v, 0.0), frame.width) for v in (box.x1, box.x2))
        y1, y2 = (min(max(v, 0.0), frame.height) for v in (box.y1, box.y2))
        if box.pending or x2 <= x1 or y2 <= y1:
            continue
        lines.append(
            f"{box.c} {(x1 + x2) / 2 / frame.width:.6f} {(y1 + y2) / 2 / frame.height:.6f} "
            f"{(x2 - x1) / frame.width:.6f} {(y2 - y1) / frame.height:.6f}"
        )
    return "\n".join(lines)


def _encode(image: np.ndarray) -> bytes:
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("無法儲存畫面")
    return jpeg.tobytes()


def _decode(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
