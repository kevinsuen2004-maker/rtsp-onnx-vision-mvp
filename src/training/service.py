"""重訓流程：標記畫面、產生初步的框、訓練包、匯入結果與驗證。

較久的工作一次只執行一個；期間即時辨識會暫停，把 CPU 留給它。
"""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import threading
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from src.capture import Frame
from src.config import AppConfig
from src.training.check import CheckCancelled, check_models
from src.training.models import ModelRegistry, ModelVersion, file_digest
from src.training.proposals import DISPLAY_NAMES, build_finder, read_frames
from src.training.scenes import Scene, SceneStore

logger = logging.getLogger(__name__)

ORIGINAL = "original"  # API 中代表設定檔中的模型
JobKind = Literal["prepare", "check"]


@dataclass(frozen=True, slots=True)
class VideoSource:
    """目前播放的來源；path 為 None 代表即時串流，只能使用手動標記的畫面。"""

    name: str
    path: Path | None
    max_side: int | None  # 與播放時相同的縮小上限，標註才會和辨識時的大小一致


class _Cancelled(Exception):
    """工作被取消。"""


class _Job:
    """執行中或剛結束的背景工作。"""

    def __init__(self, kind: JobKind) -> None:
        self.kind = kind
        self.progress = 0.0
        self.error: str | None = None
        self.stop = threading.Event()
        self.task: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()


class TrainingService:
    """重訓流程的所有操作；除了標明阻塞的方法，都在 event loop 執行緒呼叫。"""

    def __init__(self, config: AppConfig, registry: ModelRegistry) -> None:
        if config.angler is None:
            raise ValueError("重訓流程目前只支援釣客分析")
        self._config = config
        self.registry = registry
        self.scenes = SceneStore(config.training.scenes_dir)
        self.classes = [*config.model.target_classes, *config.angler.rod_model.target_classes]
        self.check: dict[str, Any] | None = None  # 最近一次驗證的結果
        self._job: _Job | None = None

    @property
    def busy(self) -> bool:
        """是否有背景工作正在執行。"""
        return self._job is not None and self._job.running

    def flag(self, source: VideoSource, frame: Frame) -> bool:
        """將使用者看到的畫面加入標註；已加入過時回傳 False（阻塞呼叫）。"""
        scene = self._open(source)
        time = frame.timestamp if frame.media_time is None else frame.media_time
        return self.scenes.add_frame(scene.id, round(time, 2), "train", frame.image, flagged=True)

    def start_prepare(self, source: VideoSource) -> None:
        """從目前的影片挑選畫面，並為所有等待中的畫面產生初步的框。"""
        self._start("prepare", lambda job: self._prepare(source, job))

    def start_check(self, version_id: str | None) -> None:
        """以驗證畫面比較指定版本和使用中的版本；None 為設定檔中的模型。"""
        if not any(scene.done_frames("val") for scene in self.scenes.scenes()):
            raise ValueError("還沒有完成標註的驗證畫面，請先完成標註")
        chosen = {version_id or ORIGINAL, self.registry.active or ORIGINAL}
        configs = {
            key: self.registry.apply(None if key == ORIGINAL else key, original=key == ORIGINAL)
            for key in sorted(chosen)
        }

        def run(job: _Job) -> None:
            def report(value: float) -> None:
                job.progress = value

            self.check = {
                "version": version_id or ORIGINAL,
                **check_models(configs, self.scenes, report, job.stop.is_set),
            }

        self._start("check", run)

    async def cancel(self) -> None:
        """取消背景工作並等待結束。"""
        job = self._job
        if job is not None and job.task is not None and job.running:
            job.stop.set()
            await asyncio.wait([job.task])

    def build_package(self) -> tuple[Path, str]:
        """產生訓練包（阻塞呼叫）；回傳暫存檔與下載檔名，檔案由呼叫端刪除。

        一個檔案就包含所有場景的標註和舊模型，因此不必記得之前傳過什麼。
        """
        frames = [f for scene in self.scenes.scenes() for f in scene.done_frames()]
        if not frames:
            raise ValueError("還沒有完成標註的畫面")
        weights = self.registry.weights()
        if not weights:
            raise ValueError("找不到目前模型的訓練檔（.pt），請先匯入上一次的訓練結果 zip")
        directory = self._config.training.scenes_dir
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=directory, prefix="package-", suffix=".tmp", delete=False
        ) as handle:
            path = Path(handle.name)
        try:
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
                scenes = self.scenes.export(package)
                for weight in weights:
                    package.write(weight, f"weights/{weight.name}")
                package.writestr("package.json", json.dumps({
                    "format": 1, "base_version": self.registry.active, "scenes": scenes,
                }))
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path, f"pier-training-{datetime.now():%Y%m%d-%H%M}.zip"

    def import_zip(self, path: Path, name: str) -> Scene | ModelVersion:
        """匯入 Colab 結果或先前匯出的標註（阻塞呼叫），依內容自動判斷。"""
        try:
            with zipfile.ZipFile(path) as package:
                names = set(package.namelist())
                if "dataset.json" in names:
                    return self.scenes.import_dataset(package, self.classes)
                if "package.json" in names and "report.json" not in names:
                    raise ValueError("這是要上傳到 Colab 的訓練包。這裡要匯入的是訓練完成後下載的結果")
                if any(item.startswith(("models/", "candidates/")) for item in names):
                    return self.registry.import_result(package, name, file_digest(path))
        except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as error:
            raise ValueError("無法讀取這個 zip，檔案可能沒有下載完整") from error
        raise ValueError("這不是 Colab 的訓練結果，也不是標註工具匯出的訓練包")

    def status(self) -> dict[str, Any]:
        """重訓頁面需要的所有狀態（會讀取檔案，阻塞呼叫）。"""
        job = self._job
        return {
            "job": None if job is None else {
                "kind": job.kind, "running": job.running,
                "progress": round(job.progress, 3), "error": job.error,
            },
            "scenes": [self._scene_info(scene) for scene in self.scenes.scenes()],
            "active": self.registry.active or ORIGINAL,
            "versions": [
                {"id": v.id, "source": v.source, "improved": v.improved, "report": v.report}
                for v in self.registry.versions()
            ],
            # 啟用新模型後標註沒有再改過，代表這一輪已完成
            "up_to_date": self.registry.imported_at() > self.scenes.changed_at() > 0,
            "has_weights": bool(self.registry.weights()),
            "check": self.check,
            "notebook_url": self._config.training.notebook_url,
        }

    def label_page(self, scene: Scene) -> dict[str, Any]:
        """標註頁面的資料，格式與單檔標註工具相同。"""
        frames = [frame for frame in scene.frames if frame.ready]
        return {
            "id": scene.id, "name": scene.source, "source": scene.source,
            "classes": scene.classes,
            "labels": [DISPLAY_NAMES.get(name, name) for name in scene.classes],
            "waiting": len(scene.frames) - len(frames),
            "save_url": f"/api/training/scenes/{scene.id}/labels",
            "frames": [
                {
                    "file": f.file, "time": f.time, "split": scene.split_of(f),
                    "flagged": f.flagged, "width": f.width, "height": f.height,
                    "url": f"/api/training/scenes/{scene.id}/images/{f.file}.jpg",
                    "boxes": [box.model_dump() for box in f.initial],
                }
                for f in frames
            ],
            "state": [
                {"done": f.done, "boxes": [box.model_dump() for box in f.boxes]} for f in frames
            ],
        }

    @staticmethod
    def _scene_info(scene: Scene) -> dict[str, Any]:
        usable = [f for f in scene.frames if scene.split_of(f) != "gap"]
        return {
            "id": scene.id, "source": scene.source,
            "total": len(scene.frames), "done": sum(f.done for f in scene.frames),
            "flagged": sum(f.flagged for f in scene.frames),
            "waiting": sum(not f.ready for f in scene.frames),
            "train": sum(scene.split_of(f) == "train" for f in usable),
            "val": sum(scene.split_of(f) == "val" for f in usable),
            "val_done": len(scene.done_frames("val")),
            "train_done": len(scene.done_frames("train")),
        }

    def _open(self, source: VideoSource) -> Scene:
        size = source.path.stat().st_size if source.path else None
        return self.scenes.open(source.name, self.classes, size)

    def _prepare(self, source: VideoSource, job: _Job) -> None:
        if source.path is not None:
            scene = self._open(source)
            for time, split, image in read_frames(source.path, None, source.max_side):
                self.scenes.add_frame(scene.id, time, split, image)
        waiting = [
            (scene.id, frame.file)
            for scene in self.scenes.scenes() for frame in scene.frames if not frame.ready
        ]
        if not waiting:
            if source.path is None and not self.scenes.scenes():
                raise ValueError("即時串流無法自動挑選畫面，請先在播放頁標記漏框的畫面")
            return
        find = build_finder(self.registry.apply(), self.classes)
        for index, (scene_id, file) in enumerate(waiting):
            if job.stop.is_set():
                raise _Cancelled
            found = find(self.scenes.read_image(scene_id, file))
            self.scenes.set_proposals(scene_id, file, found)
            job.progress = (index + 1) / len(waiting)

    def _start(self, kind: JobKind, run: Callable[[_Job], None]) -> None:
        if self.busy:
            raise ValueError("上一個工作還在執行，請稍候")
        job = self._job = _Job(kind)
        job.task = asyncio.create_task(self._run(job, run), name=f"training-{kind}")

    @staticmethod
    async def _run(job: _Job, run: Callable[[_Job], None]) -> None:
        try:
            await asyncio.to_thread(run, job)
        except (_Cancelled, CheckCancelled):
            pass
        except ValueError as error:
            job.error = str(error)
        except Exception:  # 失敗時不影響播放與辨識
            logger.exception("重訓流程的背景工作失敗")
            job.error = "執行失敗，請查看服務的錯誤訊息"
