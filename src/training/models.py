"""模型版本：匯入 Colab 的訓練結果、切換使用中的版本，並可隨時退回。

設定檔中的模型永遠不會被覆寫；匯入的版本各自放在一個資料夾，內含 ONNX、下次重訓
用的 .pt 與成績。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import AppConfig, ModelConfig
from src.inference import Detector

logger = logging.getLogger(__name__)

META_NAME = "meta.json"
ACTIVE_NAME = "active.json"
WEIGHTS_NAME = "weights"
MAX_ENTRY_BYTES = 1024**3

_VERSION_ID = re.compile(r"[0-9]{8}-[0-9]{6}(-[0-9]+)?")


@dataclass(frozen=True, slots=True)
class ModelVersion:
    """一個匯入的模型版本。"""

    id: str
    source: str                     # 匯入的檔名，只供顯示
    digest: str
    improved: list[str]             # 這次有更新的模型檔名，其餘沿用訓練時的版本
    report: list[dict[str, Any]] = field(default_factory=list)


class ModelRegistry:
    """管理模型版本；``active`` 為 None 代表使用設定檔中的模型。"""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._directory = config.training.versions_dir
        self.active: str | None = self._load_active()

    @property
    def directory(self) -> Path:
        """存放所有版本的資料夾。"""
        return self._directory

    @property
    def _models(self) -> dict[str, ModelConfig]:
        """會被版本取代的模型，以檔名為鍵。"""
        return self._models_of(self._config)

    def versions(self) -> list[ModelVersion]:
        """所有可用版本，由新到舊。"""
        found = []
        for path in self._directory.glob(f"*/{META_NAME}"):
            if version := self._read(path.parent.name):
                found.append(version)
        return sorted(found, key=lambda item: item.id, reverse=True)

    def apply(self, version_id: str | None = None, *, original: bool = False) -> AppConfig:
        """回傳改用指定版本（預設為使用中版本）的設定；``original`` 為設定檔中的模型。"""
        chosen = None if original else version_id or self.active
        if chosen is None:
            return self._config
        if self._read(chosen) is None:
            raise ValueError(f"找不到模型版本：{chosen}")
        folder = self._directory / chosen

        def move(model: ModelConfig) -> ModelConfig:
            return model.model_copy(update={"path": folder / model.path.name})

        update: dict[str, Any] = {"model": move(self._config.model)}
        if self._config.angler:
            update["angler"] = self._config.angler.model_copy(
                update={"rod_model": move(self._config.angler.rod_model)}
            )
        return self._config.model_copy(update=update)

    def set_active(self, version_id: str | None) -> None:
        """記住使用中的版本，重新啟動後沿用。"""
        self._directory.mkdir(parents=True, exist_ok=True)
        temporary = self._directory / f"{ACTIVE_NAME}.tmp"
        temporary.write_text(json.dumps({"id": version_id}), encoding="utf-8")
        temporary.replace(self._directory / ACTIVE_NAME)
        self.active = version_id

    def imported_at(self) -> float:
        """使用中版本的匯入時間；設定檔中的模型為 0。"""
        if self.active is None:
            return 0.0
        return (self._directory / self.active / META_NAME).stat().st_mtime

    def weights(self) -> list[Path]:
        """使用中版本的 .pt，作為下次重訓的起點與比較對象。"""
        folder = (
            self._directory / self.active / WEIGHTS_NAME
            if self.active else self._config.training.weights_dir
        )
        return sorted(folder.glob("*.pt"))

    def import_result(self, package: zipfile.ZipFile, source: str, digest: str) -> ModelVersion:
        """匯入 Colab 結果；內容不符時拋出 ValueError，且不留下檔案。

        結果中只有比舊模型好的 ONNX 會放在 ``models/``，其餘模型沿用訓練時的版本，
        因此每個版本都是完整的一組模型。
        """
        for version in self.versions():
            if version.digest == digest:
                return version
        names = set(package.namelist())
        improved = [name for name in self._models if f"models/{name}" in names]
        if not improved:
            raise ValueError("這次的新模型沒有比舊模型好，不需要更換。建議補標註後再訓練一次")
        base = self._base_config(package, names)
        folder = self._new_folder()
        try:
            for name, model in self._models_of(base).items():
                target = folder / name
                if name in improved:
                    extract(package, f"models/{name}", target)
                    _check_model(model.model_copy(update={"path": target}))
                else:
                    shutil.copyfile(model.path, target)
            for name in sorted(names):
                if re.fullmatch(r"weights/[A-Za-z0-9_-]+\.pt", name):
                    extract(package, name, folder / name)
            version = ModelVersion(folder.name, source, digest, improved, _read_report(package))
            meta = {
                "source": source, "digest": digest, "improved": improved, "report": version.report,
            }
            # 最後才寫入；沒有這個檔案的資料夾一律視為不完整
            (folder / META_NAME).write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf-8"
            )
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return version

    def _base_config(self, package: zipfile.ZipFile, names: set[str]) -> AppConfig:
        """訓練時使用的版本；已不存在時改用目前的版本。"""
        if "package.json" in names:
            info = read_json(package, "package.json")
            base = info.get("base_version") if isinstance(info, dict) else None
            if base is None:
                return self.apply(original=True)
            if isinstance(base, str) and self._read(base):
                return self.apply(base)
        return self.apply()

    @staticmethod
    def _models_of(config: AppConfig) -> dict[str, ModelConfig]:
        models = [config.model] + ([config.angler.rod_model] if config.angler else [])
        return {model.path.name: model for model in models}

    def _new_folder(self) -> Path:
        stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
        for suffix in ("", *(f"-{i}" for i in range(2, 100))):
            folder = self._directory / f"{stamp}{suffix}"
            if not folder.exists():
                (folder / WEIGHTS_NAME).mkdir(parents=True)
                return folder
        raise ValueError("無法建立模型資料夾")

    def _read(self, version_id: str) -> ModelVersion | None:
        folder = self._directory / version_id
        if not _VERSION_ID.fullmatch(version_id):
            return None
        try:
            meta = json.loads((folder / META_NAME).read_text(encoding="utf-8"))
            version = ModelVersion(
                version_id, str(meta["source"]), str(meta["digest"]),
                list(meta["improved"]), list(meta["report"]),
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return version if all((folder / name).is_file() for name in self._models) else None

    def _load_active(self) -> str | None:
        try:
            saved = json.loads((self._directory / ACTIVE_NAME).read_text(encoding="utf-8"))["id"]
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning("無法讀取使用中的模型版本，改用設定檔中的模型：%s", error)
            return None
        if saved is not None and (not isinstance(saved, str) or self._read(saved) is None):
            logger.warning("找不到模型版本 %s，改用設定檔中的模型", saved)
            return None
        return saved


def extract(package: zipfile.ZipFile, name: str, target: Path) -> None:
    """解出單一檔案到指定位置；不使用 zip 內的路徑，避免寫到其他資料夾。"""
    if package.getinfo(name).file_size > MAX_ENTRY_BYTES:
        raise ValueError(f"{name} 太大")
    with package.open(name) as source, target.open("wb") as handle:
        shutil.copyfileobj(source, handle)


def read_json(package: zipfile.ZipFile, name: str) -> Any:
    """讀取 zip 內的 JSON。"""
    if package.getinfo(name).file_size > 64 * 1024**2:
        raise ValueError(f"{name} 太大")
    return json.loads(package.read(name).decode("utf-8"))


def file_digest(path: Path) -> str:
    """檔案的 SHA-256。"""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_report(package: zipfile.ZipFile) -> list[dict[str, Any]]:
    try:
        report = read_json(package, "report.json")
    except (KeyError, ValueError):
        return []
    return [row for row in report if isinstance(row, dict)] if isinstance(report, list) else []


def _check_model(model: ModelConfig) -> None:
    """實際載入一次，確認尺寸與類別符合設定。"""
    try:
        detector = Detector(model)
    except Exception as error:  # ONNX Runtime 的例外沒有共同的公開類別
        raise ValueError(f"模型 {model.path.name} 無法使用：{error}") from error
    missing = set(model.target_classes) - detector.class_names
    if missing:
        raise ValueError(f"模型 {model.path.name} 沒有需要的類別：{'、'.join(sorted(missing))}")
