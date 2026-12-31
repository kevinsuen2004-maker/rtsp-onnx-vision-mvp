"""YOLOv8 ONNX 偵測器：前處理、推論、後處理，以及免模型的模擬模式。"""

from __future__ import annotations

import ast
import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

from src.capture.synthetic import scene_objects
from src.config import ModelConfig
from src.inference.labels import COCO_CLASSES

logger = logging.getLogger(__name__)

PAD_VALUE = 114  # 與 Ultralytics 訓練時的 letterbox 填色一致


@dataclass(frozen=True, slots=True)
class Detection:
    """單一偵測結果；bbox 為原始畫面像素座標 (x1, y1, x2, y2)。"""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]

    @property
    def center(self) -> tuple[float, float]:
        """偵測框中心點。"""
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass(frozen=True, slots=True)
class LetterboxInfo:
    """還原座標所需的縮放比例與左、上填邊像素。"""

    scale: float
    pad_x: int
    pad_y: int


def letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, LetterboxInfo]:
    """等比例縮放並置中填邊至 ``size``（寬, 高）。"""
    height, width = image.shape[:2]
    target_w, target_h = size
    scale = min(target_w / width, target_h / height)
    new_w = max(1, round(width * scale))
    new_h = max(1, round(height * scale))
    pad_x, pad_y = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas = np.full((target_h, target_w, 3), PAD_VALUE, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(
        image, (new_w, new_h), interpolation=cv2.INTER_LINEAR
    )
    return canvas, LetterboxInfo(scale, pad_x, pad_y)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Non-Maximum Suppression，回傳保留的索引（依分數由高到低）。"""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        inter_w = np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest])
        inter_h = np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest])
        inter = np.clip(inter_w, 0, None) * np.clip(inter_h, 0, None)
        union = areas[best] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def postprocess(
    output: np.ndarray,
    info: LetterboxInfo,
    frame_size: tuple[int, int],
    class_names: dict[int, str],
    config: ModelConfig,
) -> list[Detection]:
    """將 YOLOv8 原始輸出轉為偵測結果。

    Args:
        output: 形狀 ``(4 + 類別數, 候選框數)``，前四列為 cx, cy, w, h。
        info: letterbox 還原資訊。
        frame_size: 原始畫面 (寬, 高)。
        class_names: 類別索引與名稱對照。
        config: 門檻與目標類別設定。
    """
    predictions = output.T.astype(np.float32)
    class_scores = predictions[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores.max(axis=1)

    mask = scores >= config.conf_threshold
    if config.target_classes:
        wanted = [i for i, name in class_names.items() if name in config.target_classes]
        mask &= np.isin(class_ids, wanted)
    if not mask.any():
        return []
    raw, scores, class_ids = predictions[mask, :4], scores[mask], class_ids[mask]

    half = raw[:, 2:] / 2
    boxes = np.concatenate([raw[:, :2] - half, raw[:, :2] + half], axis=1)
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - info.pad_x) / info.scale).clip(0, frame_size[0])
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - info.pad_y) / info.scale).clip(0, frame_size[1])

    # 各類別分開做 NMS，避免不同類別的重疊物件互相抑制
    kept: list[int] = []
    for class_id in np.unique(class_ids):
        indices = np.flatnonzero(class_ids == class_id)
        kept += [int(indices[i]) for i in nms(boxes[indices], scores[indices], config.iou_threshold)]
    kept.sort(key=lambda i: -scores[i])

    detections: list[Detection] = []
    for i in kept:
        x1, y1, x2, y2 = (int(round(float(v))) for v in boxes[i])
        class_id = int(class_ids[i])
        name = class_names.get(class_id, f"class_{class_id}")
        detections.append(Detection(name, float(scores[i]), (x1, y1, x2, y2)))
    return detections


class Detector:
    """物件偵測器；可由多個串流執行緒共用。"""

    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self._session: ort.InferenceSession | None = None
        self._input_name = ""
        self._half = False
        self._class_names: dict[int, str] = dict(enumerate(COCO_CLASSES))
        if config.mock_mode:
            logger.info("偵測器以模擬模式啟動，不載入模型")
        else:
            self._load_model()

    @property
    def providers(self) -> list[str]:
        """實際生效的 Execution Provider；模擬模式為空清單。"""
        return self._session.get_providers() if self._session else []

    @property
    def class_names(self) -> set[str]:
        """模型可以辨識的類別。"""
        return set(self._class_names.values())

    def detect(self, image: np.ndarray, timestamp: float | None = None) -> list[Detection]:
        """偵測一張 BGR 影像。

        Args:
            image: OpenCV BGR 影像。
            timestamp: 影像擷取時間，只供模擬模式讓偵測框對齊模擬畫面。
        """
        if self._session is None:
            return self._mock_detect(image, time.time() if timestamp is None else timestamp)
        padded, info = letterbox(image, self._config.input_size)
        chw = padded[:, :, ::-1].transpose(2, 0, 1)[np.newaxis]
        tensor = np.ascontiguousarray(chw, dtype=np.float32) / 255
        if self._half:
            tensor = tensor.astype(np.float16)
        output = self._session.run(None, {self._input_name: tensor})[0]
        height, width = image.shape[:2]
        return postprocess(output[0], info, (width, height), self._class_names, self._config)

    def _load_model(self) -> None:
        """建立推論 session，並檢查模型是否符合設定。"""
        path = self._config.path
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到 ONNX 模型：{path}。請先匯出模型，或設定 MOCK_MODE=true 使用模擬模式"
            )
        available = ort.get_available_providers()
        providers = [name for name in self._config.providers if name in available]
        missing = [name for name in self._config.providers if name not in available]
        if missing:
            logger.warning("Execution Provider 無法使用：%s（可用：%s）", missing, available)
        options = ort.SessionOptions()
        options.add_session_config_entry(
            "session.intra_op.allow_spinning", "1" if self._config.allow_spinning else "0"
        )
        self._session = ort.InferenceSession(
            str(path), options, providers=providers or ["CPUExecutionProvider"]
        )

        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        self._half = model_input.type == "tensor(float16)"
        width, height = self._config.input_size
        for actual, expected in zip(model_input.shape[2:], (height, width)):
            if isinstance(actual, int) and actual != expected:  # 動態維度為字串，不需檢查
                raise ValueError(
                    f"模型輸入尺寸（高, 寬）為 {model_input.shape[2:]}，"
                    f"與 input_size [寬, 高] = [{width}, {height}] 不符"
                )

        # Ultralytics 匯出的模型會附上類別名稱，自訓模型因此不需額外設定
        names = self._session.get_modelmeta().custom_metadata_map.get("names")
        if names:
            self._class_names = {int(k): str(v) for k, v in ast.literal_eval(names).items()}
        unknown = set(self._config.target_classes) - set(self._class_names.values())
        if unknown:
            logger.warning("target_classes 含有模型沒有的類別：%s", sorted(unknown))
        logger.info("模型已載入：%s，providers=%s", path.name, self.providers)

    def _mock_detect(self, image: np.ndarray, timestamp: float) -> list[Detection]:
        """回傳模擬場景的物件，並套用相同的門檻與類別篩選。"""
        height, width = image.shape[:2]
        targets = self._config.target_classes
        return [
            Detection(
                item.label,
                item.confidence,
                (
                    int(item.box[0] * width), int(item.box[1] * height),
                    int(item.box[2] * width), int(item.box[3] * height),
                ),
            )
            for item in scene_objects(timestamp)
            if item.confidence >= self._config.conf_threshold
            and (not targets or item.label in targets)
        ]
