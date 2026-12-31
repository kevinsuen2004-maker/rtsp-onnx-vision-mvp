"""影片播放控制測試：暫停、跳轉與進度回報，不需要模型檔。"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.angler import AnglerDetector, LiveAngler
from src.capture import Frame, RtspReader
from src.config import AnglerConfig, AppConfig, StreamConfig
from src.main import create_app

FRAMES, FPS = 40, 20
LOCATION = {"lat": 25, "lng": 121}


@pytest.fixture
def video(tmp_path: Path) -> Path:
    """每格亮度不同的影片，可由畫面內容得知影格編號。"""
    path = tmp_path / "scene.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (64, 48))
    if not writer.isOpened():
        pytest.skip("此環境無法寫入測試影片")
    for index in range(FRAMES):
        writer.write(np.full((48, 64, 3), index * 6, np.uint8))
    writer.release()
    return path


@pytest.fixture
def reader(video: Path) -> Iterator[RtspReader]:
    item = RtspReader(StreamConfig(id="file", url=str(video), location=LOCATION))
    item.start()
    assert item.wait_next(timeout=5) is not None
    yield item
    item.stop()


def wait_frame(reader: RtspReader, accept: Callable[[Frame], bool]) -> Frame:
    """等待符合條件的畫面。"""
    deadline = time.monotonic() + 5
    seq = 0
    while time.monotonic() < deadline:
        frame = reader.wait_next(seq, timeout=1)
        if frame is not None:
            seq = frame.seq
            if accept(frame):
                return frame
    raise AssertionError("等不到符合條件的畫面")


def test_pause_repeats_same_frame_and_resume_continues(reader: RtspReader) -> None:
    reader.control(paused=True)
    held = wait_frame(reader, lambda f: f.paused)
    again = wait_frame(reader, lambda f: f.seq > held.seq + 1)
    assert (again.position, again.timeline) == (held.position, held.timeline)
    reader.control(paused=False)
    resumed = wait_frame(reader, lambda f: not f.paused)
    assert resumed.position == held.position + 1
    assert resumed.timeline == held.timeline


def test_seek_while_paused_shows_requested_frame(reader: RtspReader) -> None:
    reader.control(paused=True)
    before = wait_frame(reader, lambda f: f.paused)
    state = reader.control(position_seconds=1.5)
    assert state is not None and state.position_seconds == pytest.approx(1.5)
    frame = wait_frame(reader, lambda f: f.position == 30)
    assert frame.paused and frame.timeline > before.timeline
    assert frame.media_time == pytest.approx(1.5)
    assert frame.image.mean() == pytest.approx(180, abs=4)
    assert reader.playback is not None and reader.playback.paused


def test_seek_past_end_is_clamped_and_loop_starts_new_timeline(reader: RtspReader) -> None:
    reader.control(position_seconds=999)
    last = wait_frame(reader, lambda f: f.position == FRAMES - 1)
    first = wait_frame(reader, lambda f: f.seq > last.seq)
    assert first.position is not None and first.position < 5
    assert first.timeline > last.timeline


def test_live_detection_runs_once_on_paused_frame() -> None:
    """重複偵測同一格會被當成多次確認而誤標釣客。"""
    calls: list[int] = []

    class Fake:
        def detect(self, *_args: object) -> list[object]:
            calls.append(1)
            return []

    config = AnglerConfig.model_validate(
        {"rod_model": {"mock_mode": False}, "detect_interval_seconds": 0.01}
    )
    fake = Fake()
    live = LiveAngler(AnglerDetector(fake, fake, config), config, "test")  # type: ignore[arg-type]
    live.start()
    image = np.zeros((48, 64, 3), np.uint8)
    try:
        for _ in range(8):
            live.process(image, 0.5, 5)
            time.sleep(0.03)
        paused_calls = len(calls)
        live.process(image, 0.6, 6)
        time.sleep(0.1)
        assert (paused_calls, len(calls)) == (1, 2)
    finally:
        live.stop()


def test_playback_api(video: Path) -> None:
    config = AppConfig.model_validate({
        "streams": [
            {"id": "file", "url": str(video), "location": LOCATION},
            {"id": "mock", "url": "mock://demo", "location": LOCATION},
        ],
    })
    with TestClient(create_app(config)) as client:
        deadline = time.monotonic() + 5
        while (info := client.get("/api/streams").json())[0]["playback"] is None:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert info[0]["playback"]["duration_seconds"] == FRAMES / FPS
        assert info[1]["playback"] is None

        url = "/api/streams/file/playback"
        body = {"paused": True, "position_seconds": 1.0}
        expected = {"paused": True, "position_seconds": 1.0, "duration_seconds": 2.0}
        assert client.put(url, json=body).json() == expected
        time.sleep(0.3)
        assert client.get("/api/streams").json()[0]["playback"] == expected

        assert client.put(url, json={"position_seconds": -1}).status_code == 422
        assert client.put("/api/streams/mock/playback", json=body).status_code == 409
        assert client.put("/api/streams/none/playback", json=body).status_code == 404
