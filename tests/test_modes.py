"""釣客分析模式切換 API 測試，不需要模型檔。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import pipeline as pipeline_module
from src.angler import AnglerView
from src.angler.replay import Analysis, VideoInfo, save_analysis
from src.config import AppConfig
from src.main import create_app


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppConfig:
    """一路釣客分析串流與一路一般串流，偵測器一律回傳空結果。"""
    fake = SimpleNamespace(providers=[], detect=lambda *_args: [])
    monkeypatch.setattr(pipeline_module, "Detector", lambda _config: fake)
    video = tmp_path / "scene.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("此環境無法寫入測試影片")
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    location = {"lat": 25, "lng": 121}
    return AppConfig.model_validate({
        "model": {"mock_mode": False},
        "angler": {"rod_model": {"mock_mode": False}},
        "streams": [
            {
                "id": "pier", "url": str(video), "location": location,
                "angler": {"mode": "replay", "analysis_path": str(tmp_path / "scene.json.gz")},
            },
            {"id": "plain", "url": "mock://demo", "location": location},
        ],
    })


@pytest.fixture
def analyzed(config: AppConfig) -> AppConfig:
    """已有對應的預先分析檔。"""
    stream = config.streams[0]
    assert stream.angler and stream.angler.analysis_path
    info = VideoInfo.read(Path(stream.source))
    save_analysis(Analysis(info, [AnglerView([], [], [])]), stream.angler.analysis_path)
    return config


@pytest.fixture
def client(analyzed: AppConfig) -> Iterator[TestClient]:
    with TestClient(create_app(analyzed)) as test_client:
        yield test_client


def test_mode_can_be_switched(client: TestClient) -> None:
    pier, plain = client.get("/api/streams").json()
    assert (pier["mode"], pier["modes"]) == ("replay", ["live", "replay"])
    assert (plain["mode"], plain["modes"]) == (None, [])

    assert client.put("/api/streams/pier/mode", json={"mode": "live"}).status_code == 200
    assert client.get("/api/streams").json()[0]["mode"] == "live"
    assert client.put("/api/streams/pier/mode", json={"mode": "other"}).status_code == 422
    assert client.put("/api/streams/plain/mode", json={"mode": "live"}).status_code == 409
    assert client.put("/api/streams/none/mode", json={"mode": "live"}).status_code == 404


def test_missing_analysis_falls_back_to_live(config: AppConfig) -> None:
    with TestClient(create_app(config)) as client:
        pier = client.get("/api/streams").json()[0]
        assert (pier["mode"], pier["modes"]) == ("live", ["live"])
        response = client.put("/api/streams/pier/mode", json={"mode": "replay"})
        assert response.status_code == 409
        assert "analyze_video" in response.json()["detail"]
