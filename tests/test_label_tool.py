"""標註工具產生程式的測試，不需要模型。"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import make_label_tool as tool  # noqa: E402


def test_train_and_validation_frames_are_separated() -> None:
    times = tool.pick_times(27.0, 1.0)
    train = [t for t, split in times if split == "train"]
    val = [t for t, split in times if split == "val"]
    assert len(train) == 19 and len(val) == 6
    assert min(val) - max(train) > 2.0
    assert max(val) < 27.0


@pytest.mark.parametrize(("width", "height"), [(1188, 604), (192, 100), (193, 400)])
def test_tiles_cover_whole_image(width: int, height: int) -> None:
    covered = np.zeros((height, width), bool)
    for x, y in tool.tile_origins(width, height, 192):
        assert x >= 0 and y >= 0
        covered[y:y + 192, x:x + 192] = True
    assert covered.all()


def test_dataset_name_is_ascii_and_distinct() -> None:
    first = tool.dataset_name(Path("空中俯瞰釣魚碼頭002.mp4"))
    second = tool.dataset_name(Path("空中俯瞰城市街道002.mp4"))
    assert first.isascii() and first.startswith("002-") and first != second
    assert tool.dataset_name(Path("pier.mp4")) == "pier"


def test_page_embeds_boxes_and_escapes_markup() -> None:
    image = np.zeros((40, 60, 3), np.uint8)

    def find(_: np.ndarray) -> list[tuple[tool.Found, bool]]:
        return [((0, 0.9, 1.0, 2.0, 11.0, 12.0), True), ((0, 0.2, 20.0, 2.0, 31.0, 12.0), False)]

    page = tool.build_page("demo", "</script><b>.mp4", ["person"], [(0.0, "train", image)], find)
    payload = re.search(r'type="application/json">(.*?)</script>', page, re.S)
    assert payload is not None
    data = json.loads(payload[1])
    assert data["source"] == "</script><b>.mp4"
    assert [box["pending"] for box in data["frames"][0]["boxes"]] == [False, True]
    assert (data["frames"][0]["width"], data["frames"][0]["height"]) == (60, 40)


def test_frames_are_resized_to_limit(tmp_path: Path) -> None:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (320, 160))
    if not writer.isOpened():
        pytest.skip("此環境無法寫入測試影片")
    for _ in range(40):
        writer.write(np.zeros((160, 320, 3), np.uint8))
    writer.release()
    frames = tool.read_frames(path, 1.0, 200)
    assert [split for _, split, _ in frames] == ["train", "train", "train", "val"]
    assert all(image.shape[:2] == (100, 200) for *_, image in frames)
