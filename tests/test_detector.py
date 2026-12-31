"""偵測器單元測試，不需要模型檔或攝影機。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.capture.synthetic import scene_objects
from src.config import ModelConfig
from src.inference import detector as detector_module
from src.inference.detector import Detector, LetterboxInfo, letterbox, nms, postprocess

CLASS_NAMES = {0: "person", 1: "car"}
NO_LETTERBOX = LetterboxInfo(scale=1.0, pad_x=0, pad_y=0)


def make_output(*rows: tuple[float, ...]) -> np.ndarray:
    """以 (cx, cy, w, h, person 分數, car 分數) 組成 YOLOv8 格式的輸出。"""
    return np.array(rows, dtype=np.float32).T


def make_config(**overrides: Any) -> ModelConfig:
    """建立測試用模型設定。"""
    return ModelConfig(**{"conf_threshold": 0.5, "iou_threshold": 0.5, **overrides})


@pytest.mark.parametrize(
    ("frame_size", "expected"),
    [
        ((1280, 720), LetterboxInfo(0.5, 0, 140)),
        ((720, 1280), LetterboxInfo(0.5, 140, 0)),
        ((640, 640), LetterboxInfo(1.0, 0, 0)),
    ],
)
def test_letterbox_keeps_aspect_ratio(
    frame_size: tuple[int, int], expected: LetterboxInfo
) -> None:
    width, height = frame_size
    padded, info = letterbox(np.zeros((height, width, 3), np.uint8), (640, 640))

    assert padded.shape == (640, 640, 3)
    assert info == expected
    if info.pad_x or info.pad_y:
        assert (padded[0, 0] == detector_module.PAD_VALUE).all()
    assert (padded[320, 320] == 0).all()


def test_letterbox_size_is_width_then_height() -> None:
    padded, _ = letterbox(np.zeros((100, 100, 3), np.uint8), (640, 320))
    assert padded.shape == (320, 640, 3)


def test_nms_suppresses_only_overlapping_boxes() -> None:
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [200, 200, 300, 300]], np.float32)
    scores = np.array([0.7, 0.9, 0.8], np.float32)
    assert nms(boxes, scores, 0.5) == [1, 2]


def test_postprocess_restores_original_coordinates() -> None:
    # 1280x720 縮放 0.5 倍並在上方補 140 像素
    output = make_output((320, 320, 100, 50, 0.1, 0.9))
    result = postprocess(
        output, LetterboxInfo(0.5, 0, 140), (1280, 720), CLASS_NAMES, make_config()
    )

    assert len(result) == 1
    assert result[0].label == "car"
    assert result[0].confidence == pytest.approx(0.9)
    assert result[0].bbox == (540, 310, 740, 410)
    assert result[0].center == (640, 360)


def test_postprocess_filters_by_confidence_and_class() -> None:
    output = make_output(
        (50, 50, 20, 20, 0.9, 0.0), (150, 50, 20, 20, 0.0, 0.8), (250, 50, 20, 20, 0.4, 0.0)
    )

    def labels(config: ModelConfig) -> list[str]:
        found = postprocess(output, NO_LETTERBOX, (640, 640), CLASS_NAMES, config)
        return [item.label for item in found]

    assert labels(make_config()) == ["person", "car"]
    assert labels(make_config(target_classes=["car"])) == ["car"]
    assert labels(make_config(target_classes=["dog"])) == []


def test_postprocess_runs_nms_per_class() -> None:
    output = make_output(
        (50, 50, 40, 40, 0.9, 0.0), (52, 50, 40, 40, 0.8, 0.0), (50, 50, 40, 40, 0.0, 0.7)
    )
    result = postprocess(output, NO_LETTERBOX, (640, 640), CLASS_NAMES, make_config())
    assert [item.label for item in result] == ["person", "car"]


def test_postprocess_clips_boxes_to_frame() -> None:
    output = make_output((5, 635, 40, 40, 0.9, 0.0))
    result = postprocess(output, NO_LETTERBOX, (640, 640), CLASS_NAMES, make_config())
    assert result[0].bbox == (0, 615, 25, 640)


def test_mock_mode_matches_synthetic_scene_without_model_file() -> None:
    config = make_config(path=Path("does-not-exist.onnx"), mock_mode=True, target_classes=[])
    timestamp = 1000.0
    result = Detector(config).detect(np.zeros((720, 1280, 3), np.uint8), timestamp)

    assert result
    assert [item.label for item in result] == [item.label for item in scene_objects(timestamp)]
    for item in result:
        x1, y1, x2, y2 = item.bbox
        assert 0 <= x1 < x2 <= 1280
        assert 0 <= y1 < y2 <= 720


def test_mock_mode_applies_target_classes() -> None:
    detector = Detector(make_config(mock_mode=True, target_classes=["person"]))
    image = np.zeros((720, 1280, 3), np.uint8)
    labels = {item.label for t in range(30) for item in detector.detect(image, float(t))}
    assert labels == {"person"}


def test_missing_model_file_reports_clear_error() -> None:
    with pytest.raises(FileNotFoundError, match="MOCK_MODE"):
        Detector(make_config(path=Path("does-not-exist.onnx"), mock_mode=False))


class FakeSession:
    """取代 onnxruntime.InferenceSession，記錄輸入並回傳固定結果。"""

    received: np.ndarray

    def __init__(self, path: str, options: object, providers: list[str]) -> None:
        self._providers = providers

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="images", type="tensor(float)", shape=[1, 3, 640, 640])]

    def get_modelmeta(self) -> SimpleNamespace:
        return SimpleNamespace(custom_metadata_map={"names": "{0: 'helmet', 1: 'vest'}"})

    def get_providers(self) -> list[str]:
        return self._providers

    def run(self, _outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        FakeSession.received = inputs["images"]
        return [make_output((320, 320, 100, 100, 0.0, 0.9))[np.newaxis]]


@pytest.fixture
def model_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """提供空白模型檔，並以 FakeSession 取代真實推論。"""
    monkeypatch.setattr(detector_module.ort, "InferenceSession", FakeSession)
    path = tmp_path / "model.onnx"
    path.touch()
    return path


def test_detect_preprocesses_input_and_uses_model_class_names(model_file: Path) -> None:
    detector = Detector(make_config(path=model_file, mock_mode=False))
    image = np.zeros((640, 640, 3), np.uint8)
    image[:] = (255, 0, 0)  # BGR 藍色
    result = detector.detect(image)

    tensor = FakeSession.received
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert tensor[0, :, 0, 0].tolist() == [0.0, 0.0, 1.0]  # 已轉為 RGB 並正規化
    assert [(item.label, item.bbox) for item in result] == [("vest", (270, 270, 370, 370))]


def test_unavailable_provider_falls_back_to_cpu(model_file: Path) -> None:
    config = make_config(path=model_file, mock_mode=False, providers=["MissingProvider"])
    assert Detector(config).providers == ["CPUExecutionProvider"]


def test_input_size_mismatch_is_rejected(model_file: Path) -> None:
    with pytest.raises(ValueError, match="input_size"):
        Detector(make_config(path=model_file, mock_mode=False, input_size=(640, 480)))
