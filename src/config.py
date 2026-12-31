"""讀取 YAML 設定檔，展開環境變數，並以 Pydantic v2 驗證。"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = "configs/config.yaml"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

UnitFloat = Annotated[float, Field(ge=0.0, le=1.0)]
Point = tuple[UnitFloat, UnitFloat]


class _Section(BaseModel):
    """設定區塊基底：不可變，且拒絕未知欄位以便及早發現拼字錯誤。"""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ServerConfig(_Section):
    """HTTP 伺服器設定。"""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["critical", "error", "warning", "info", "debug"] = "info"
    jpeg_quality: int = Field(default=80, ge=1, le=100)


class ModelConfig(_Section):
    """ONNX 模型與推論設定。"""

    path: Path = Path("models/yolov8n.onnx")
    input_size: tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]] = (640, 640)
    conf_threshold: UnitFloat = 0.4
    iou_threshold: UnitFloat = 0.45
    providers: list[str] = Field(default=["CPUExecutionProvider"], min_length=1)
    target_classes: list[str] = []
    # 推論執行緒閒置時是否忙碌等待：單獨推論時略快，但會與其他工作搶 CPU
    allow_spinning: bool = True
    mock_mode: bool = True

    @field_validator("providers", mode="before")
    @classmethod
    def _split_providers(cls, value: Any) -> Any:
        """允許以逗號分隔字串設定，方便從環境變數傳入。"""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("path")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        """相對路徑一律以專案根目錄為準。"""
        return PROJECT_ROOT / value


class AnglerConfig(_Section):
    """釣客分析設定；人物使用 ``model``，釣竿使用 ``rod_model``。"""

    rod_model: ModelConfig
    person_label: str = "person"
    new_person_conf: UnitFloat = 0.35       # 新出現的人物需達到的信心值
    detect_interval_seconds: float = Field(default=1.0, gt=0)
    live_rod_every: int = Field(default=2, ge=1)          # 即時模式每幾次偵測檢查一次釣竿
    tile_size: int = Field(default=192, ge=64)
    size_filter: float = Field(default=2.5, ge=0)         # 0 代表關閉
    water_near_px: float = Field(default=120, ge=0)       # 0 代表關閉
    pair_distance_px: float = Field(default=12, ge=0)


AnglerMode = Literal["live", "replay"]


class StreamAnglerConfig(_Section):
    """單一串流的釣客分析模式。"""

    mode: AnglerMode = "live"
    analysis_path: Path | None = None

    @field_validator("analysis_path", mode="before")
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        return None if value == "" else value

    @field_validator("analysis_path")
    @classmethod
    def _resolve_path(cls, value: Path | None) -> Path | None:
        """相對路徑一律以專案根目錄為準。"""
        return None if value is None else PROJECT_ROOT / value


class Location(_Section):
    """WGS84 座標，供 WebGIS 整合使用。"""

    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    is_demo: bool = False  # True 代表示範座標，並非實際拍攝位置


class RoiPolygon(_Section):
    """ROI 多邊形，頂點為相對畫面寬高的比例（0.0-1.0）。"""

    name: str = Field(min_length=1)
    points: list[Point] = Field(min_length=3)


class StreamConfig(_Section):
    """單一影像來源設定。"""

    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    name: str = ""
    url: str = Field(min_length=1)
    enabled: bool = True
    location: Location
    roi_polygons: list[RoiPolygon] = []
    # 上傳影片的長邊超過此像素時先縮小，讓以像素計的規則維持相同比例，也節省 CPU
    upload_max_side: int = Field(default=1280, ge=64)
    angler: StreamAnglerConfig | None = None  # 有設定時改用釣客分析

    @model_validator(mode="after")
    def _unique_zone_names(self) -> StreamConfig:
        names = [zone.name for zone in self.roi_polygons]
        if len(names) != len(set(names)):
            raise ValueError(f"串流 {self.id} 的 roi_polygons name 不可重複")
        return self

    @property
    def source_type(self) -> Literal["mock", "file", "network"]:
        """依 URL 判斷來源：模擬畫面、本地檔案或網路串流。"""
        if self.url.startswith("mock://"):
            return "mock"
        return "network" if "://" in self.url else "file"

    @property
    def source(self) -> str:
        """可直接交給 OpenCV 開啟的來源；本地相對路徑以專案根目錄為準。"""
        if self.source_type == "file":
            return str(PROJECT_ROOT / Path(self.url).expanduser())
        return self.url

    @property
    def safe_url(self) -> str:
        """隱藏帳號密碼後的 URL，供日誌與 API 顯示。"""
        if self.source_type != "network":
            return self.url
        # 貪婪比對到最後一個 @：密碼含未編碼的 # 或 / 時也不會外洩
        without_credentials = re.sub(r"://.*@", "://***@", self.url)
        # query 也可能帶有 token 或密碼，一併隱藏
        return re.sub(r"\?.*", "?***", without_credentials)


class EventsConfig(_Section):
    """事件規則與通知設定。"""

    cooldown_seconds: float = Field(default=10.0, ge=0)
    webhook_url: HttpUrl | None = None
    max_history: int = Field(default=200, ge=1)

    @field_validator("webhook_url", mode="before")
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        return None if value == "" else value


class UploadConfig(_Section):
    """上傳影片設定。"""

    dir: Path = Path("uploads")
    max_size_mb: int = Field(default=2048, ge=1)

    @field_validator("dir")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        """相對路徑一律以專案根目錄為準。"""
        return PROJECT_ROOT / value


class TrainingConfig(_Section):
    """重訓流程設定；標註、權重與模型都只存在本機。"""

    scenes_dir: Path = Path("labeling/scenes")     # 每個場景的標註畫面，重訓時一併使用
    versions_dir: Path = Path("models/versions")   # 匯入的模型版本
    weights_dir: Path = Path("weights")            # 設定檔中的模型所對應的 .pt
    notebook_url: str = (
        "https://colab.research.google.com/github/kevinsuen2004-maker/rtsp-onnx-vision-mvp"
        "/blob/main/training/train_colab.ipynb"
    )

    @field_validator("scenes_dir", "versions_dir", "weights_dir")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        """相對路徑一律以專案根目錄為準。"""
        return PROJECT_ROOT / value


class AppConfig(_Section):
    """完整應用程式設定。"""

    server: ServerConfig = ServerConfig()
    model: ModelConfig = ModelConfig()
    streams: list[StreamConfig] = Field(min_length=1)
    events: EventsConfig = EventsConfig()
    uploads: UploadConfig = UploadConfig()
    training: TrainingConfig = TrainingConfig()
    angler: AnglerConfig | None = None

    @model_validator(mode="after")
    def _angler_requirements(self) -> AppConfig:
        if any(stream.angler and stream.enabled for stream in self.streams):
            if self.angler is None:
                raise ValueError("串流啟用釣客分析時，需要設定 angler 區塊")
            if self.model.mock_mode or self.angler.rod_model.mock_mode:
                raise ValueError("釣客分析需要真實模型，請將 model 與 rod_model 的 mock_mode 設為 false")
        return self

    @model_validator(mode="after")
    def _unique_stream_ids(self) -> AppConfig:
        ids = [stream.id for stream in self.streams]
        if len(ids) != len(set(ids)):
            raise ValueError("streams 的 id 不可重複")
        return self


def expand_env(value: Any, env: Mapping[str, str | None]) -> Any:
    """遞迴展開 ``${VAR}`` 與 ``${VAR:-預設值}``；空字串視同未設定。

    在 YAML 解析之後才展開，因此密碼中的 ``#``、``:`` 等字元不會破壞語法。
    """
    if isinstance(value, dict):
        return {key: expand_env(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item, env) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        resolved = env.get(name) or default
        if resolved is None:
            raise ValueError(f"設定檔引用了未設定的環境變數：{name}")
        return resolved

    return _ENV_PATTERN.sub(replace, value)


def load_config(
    path: str | Path | None = None, env: Mapping[str, str | None] | None = None
) -> AppConfig:
    """載入並驗證設定。

    Args:
        path: YAML 路徑；省略時採用環境變數 ``VISION_CONFIG`` 或預設路徑。
        env: 用於展開的環境變數；省略時為 ``.env`` 加上系統環境變數（後者優先）。
    """
    if env is None:
        env = {**dotenv_values(PROJECT_ROOT / ".env"), **os.environ}
    config_path = PROJECT_ROOT / (path or env.get("VISION_CONFIG") or DEFAULT_CONFIG_PATH)
    if not config_path.is_file():
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(expand_env(raw, env))
