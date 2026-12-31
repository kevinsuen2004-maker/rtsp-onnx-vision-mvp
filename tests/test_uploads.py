"""上傳影片測試：上傳、切換來源與取代舊檔，不需要模型檔。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import analysis_job, uploads
from src import pipeline as pipeline_module
from src.angler import AnglerDetector, load_analysis
from src.capture import Frame
from src.capture.rtsp_reader import limit_size
from src.config import AnglerConfig, AppConfig, StreamConfig
from src.inference import Detection
from src.main import create_app
from src.pipeline import AnglerStage, Pipeline
from src.uploads import META_NAME, UploadStore, clean_name, remove_file

URL = "/api/streams/pier"


def make_video(path: Path, frames: int, size: tuple[int, int] = (64, 48)) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10, size)
    if not writer.isOpened():
        pytest.skip("此環境無法寫入測試影片")
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppConfig:
    """兩路使用真實模型設定的串流，偵測器一律回傳一個人物。"""
    found = [Detection("person", 0.9, (10, 10, 20, 20))]
    fake = SimpleNamespace(providers=[], detect=lambda *_args: found)
    monkeypatch.setattr(pipeline_module, "Detector", lambda _config: fake)
    make_video(tmp_path / "sample.mp4", 20)
    location = {"lat": 25, "lng": 121}
    return AppConfig.model_validate({
        "model": {"mock_mode": False},
        "angler": {"rod_model": {"mock_mode": False}},
        "uploads": {"dir": str(tmp_path / "uploads"), "max_size_mb": 1},
        "streams": [
            {
                "id": "pier", "url": str(tmp_path / "sample.mp4"), "location": location,
                "angler": {"mode": "live", "analysis_path": str(tmp_path / "sample.json.gz")},
            },
            {"id": "plain", "url": "mock://demo", "location": location},
        ],
    })


@pytest.fixture
def client(config: AppConfig) -> Iterator[TestClient]:
    with TestClient(create_app(config)) as test_client:
        yield test_client


def upload(client: TestClient, content: bytes, name: str = "海邊.mp4", stream: str = "pier") -> Any:
    return client.put(f"/api/streams/{stream}/upload", params={"name": name}, content=content)


def wait_for(client: TestClient, accept: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        info = client.get("/api/streams").json()[0]
        if accept(info):
            return info
        time.sleep(0.05)
    raise AssertionError("等不到預期的串流狀態")


def stored(config: AppConfig) -> list[Path]:
    return sorted((config.uploads.dir / "pier").glob("*.mp4"))


def test_upload_plays_immediately_and_can_switch_back(
    client: TestClient, config: AppConfig, tmp_path: Path
) -> None:
    before = client.get("/api/streams").json()[0]
    assert before["source"] == {
        "active": "default", "default_type": "file", "upload": None, "analysis": None,
        "max_upload_mb": 1,
    }
    response = upload(client, make_video(tmp_path / "new.mp4", 50))
    assert response.status_code == 200
    assert response.json()["active"] == "upload"
    assert response.json()["upload"]["name"] == "海邊.mp4"

    info = wait_for(client, lambda i: i["playback"] is not None)
    assert info["playback"]["duration_seconds"] == 5
    assert info["location"]["is_demo"]
    assert info["modes"] == ["live"]
    assert info["url"] == before["url"]

    assert client.put(f"{URL}/source", json={"source": "default"}).json()["active"] == "default"
    info = wait_for(client, lambda i: i["playback"] is not None)
    assert info["playback"]["duration_seconds"] == 2
    assert not info["location"]["is_demo"]
    assert info["source"]["upload"]["name"] == "海邊.mp4"
    assert client.put(f"{URL}/source", json={"source": "upload"}).json()["active"] == "upload"
    assert len(stored(config)) == 1


def test_new_upload_replaces_old_file(
    client: TestClient, config: AppConfig, tmp_path: Path
) -> None:
    upload(client, make_video(tmp_path / "a.mp4", 10))
    first = stored(config)
    upload(client, make_video(tmp_path / "b.mp4", 30), "b.mp4")
    second = stored(config)
    assert len(first) == len(second) == 1 and first != second
    info = wait_for(client, lambda i: i["playback"] is not None)
    assert info["playback"]["duration_seconds"] == 3


def test_rejected_upload_keeps_current_source(client: TestClient, config: AppConfig) -> None:
    assert upload(client, b"x", "clip.avi").status_code == 415
    assert upload(client, b"not a video").status_code == 422
    assert upload(client, b"").status_code == 422
    assert upload(client, bytes(1024**2 + 1)).status_code == 413
    assert upload(client, b"x", stream="none").status_code == 404
    assert client.put(f"{URL}/source", json={"source": "upload"}).status_code == 409
    assert stored(config) == []
    assert client.get("/api/streams").json()[0]["source"]["active"] == "default"


def test_events_carry_upload_name(client: TestClient, tmp_path: Path) -> None:
    def wait_for_event(source_name: str | None) -> None:
        deadline = time.monotonic() + 5
        while source_name not in {e["source_name"] for e in client.get("/api/events").json()}:
            assert time.monotonic() < deadline
            time.sleep(0.05)

    wait_for_event(None)
    upload(client, make_video(tmp_path / "new.mp4", 20), "clip.mp4", stream="plain")
    wait_for_event("clip.mp4")


def test_upload_survives_restart_and_leftovers_are_removed(
    config: AppConfig, tmp_path: Path
) -> None:
    with TestClient(create_app(config)) as client:
        upload(client, make_video(tmp_path / "new.mp4", 10))
    folder = config.uploads.dir / "pier"
    (folder / f"{'0' * 32}.mp4").write_bytes(b"partial")
    (folder / "mine.mp4").write_bytes(b"user file")
    with TestClient(create_app(config)) as client:
        source = client.get("/api/streams").json()[0]["source"]
        assert (source["active"], source["upload"]["name"]) == ("default", "海邊.mp4")
        assert client.put(f"{URL}/source", json={"source": "upload"}).status_code == 200
    assert len(stored(config)) == 2 and (folder / "mine.mp4") in stored(config)


def test_mock_mode_does_not_accept_uploads(tmp_path: Path) -> None:
    config = AppConfig.model_validate({
        "uploads": {"dir": str(tmp_path)},
        "streams": [{"id": "pier", "url": "mock://demo", "location": {"lat": 25, "lng": 121}}],
    })
    with TestClient(create_app(config)) as client:
        assert client.get("/api/streams").json()[0]["source"]["max_upload_mb"] is None
        assert upload(client, b"x").status_code == 409


def test_corrupt_record_is_ignored(tmp_path: Path) -> None:
    for text in ("{", "[]", '{"id": "../../x", "name": "x"}'):
        (tmp_path / META_NAME).write_text(text, encoding="utf-8")
        assert UploadStore(tmp_path).current is None


def test_clean_name_drops_path_and_control_characters() -> None:
    assert clean_name("C:\\videos\\a\nb.mp4") == "ab.mp4"
    assert clean_name("../../碼頭.mp4") == "碼頭.mp4"


def test_large_frames_are_scaled_to_limit() -> None:
    assert limit_size(np.zeros((2160, 3840, 3), np.uint8), 1188).shape == (668, 1188, 3)
    assert limit_size(np.zeros((48, 64, 3), np.uint8), 1188).shape == (48, 64, 3)


def test_locked_file_is_retried_then_left_for_next_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows 會鎖住播放中的檔案，刪除失敗不應拋出例外。"""
    path = tmp_path / "old.mp4"
    path.write_bytes(b"x")
    unlink, failures = Path.unlink, [PermissionError()] * 2

    def locked(self: Path, missing_ok: bool = False) -> None:
        if failures:
            raise failures.pop()
        unlink(self, missing_ok)

    monkeypatch.setattr(uploads, "DELETE_RETRY_SECONDS", 0)
    monkeypatch.setattr(Path, "unlink", locked)
    remove_file(path, attempts=1)
    assert path.exists()
    remove_file(path)
    assert not path.exists()


def analysis_files(config: AppConfig) -> list[str]:
    return [path.name for path in (config.uploads.dir / "pier").glob("*.json.gz*")]


def analysis_is(state: str) -> Callable[[dict[str, Any]], bool]:
    return lambda info: info["source"]["analysis"]["state"] == state


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> Iterator[threading.Event]:
    """讓分析停在第一次偵測，直到測試放行。"""
    event = threading.Event()
    detect = AnglerDetector.detect

    def slow(self: AnglerDetector, *args: Any, **kwargs: Any) -> Any:
        if not threading.current_thread().name.startswith("angler-"):  # 不影響即時辨識
            event.wait(5)
        return detect(self, *args, **kwargs)

    monkeypatch.setattr(AnglerDetector, "detect", slow)
    yield event
    event.set()


def test_analysis_enables_replay_for_that_video_only(
    client: TestClient, config: AppConfig, tmp_path: Path
) -> None:
    assert client.post(f"{URL}/analysis").status_code == 409  # 還沒有上傳影片
    upload(client, make_video(tmp_path / "a.mp4", 30, (1600, 900)))
    assert client.get("/api/streams").json()[0]["modes"] == ["live"]
    assert client.post(f"{URL}/analysis").status_code == 202

    info = wait_for(client, lambda i: i["mode"] == "replay")
    assert info["modes"] == ["live", "replay"]
    assert info["source"]["analysis"]["state"] == "done"
    assert client.post(f"{URL}/analysis").status_code == 409  # 已分析過
    video = stored(config)[0]
    assert len(load_analysis(video.with_name(video.stem + ".json.gz"), video).frames) == 30

    client.put(f"{URL}/source", json={"source": "default"})
    assert client.get("/api/streams").json()[0]["modes"] == ["live"]
    client.put(f"{URL}/source", json={"source": "upload"})
    assert client.get("/api/streams").json()[0]["mode"] == "replay"

    upload(client, make_video(tmp_path / "b.mp4", 10))
    info = client.get("/api/streams").json()[0]
    assert (info["modes"], info["source"]["analysis"]["state"]) == (["live"], "idle")
    assert analysis_files(config) == []


def test_analysis_suspends_live_detection_and_can_be_cancelled(
    client: TestClient, config: AppConfig, tmp_path: Path, gate: threading.Event
) -> None:
    upload(client, make_video(tmp_path / "a.mp4", 30))
    client.post(f"{URL}/analysis")
    assert client.post(f"{URL}/analysis").status_code == 409
    pipeline: Pipeline = client.app.state.pipeline  # type: ignore[attr-defined]
    assert pipeline.analyzing
    threading.Timer(0.2, gate.set).start()
    response = client.delete(f"{URL}/analysis").json()
    assert response["analysis"]["state"] == "idle"
    assert not pipeline.analyzing
    assert analysis_files(config) == []
    assert client.post(f"{URL}/analysis").status_code == 202
    wait_for(client, analysis_is("done"))


def test_replacing_video_cancels_its_analysis(
    client: TestClient, config: AppConfig, tmp_path: Path, gate: threading.Event
) -> None:
    upload(client, make_video(tmp_path / "a.mp4", 30))
    client.post(f"{URL}/analysis")
    threading.Timer(0.2, gate.set).start()
    source = upload(client, make_video(tmp_path / "b.mp4", 10), "b.mp4").json()
    assert (source["upload"]["name"], source["analysis"]["state"]) == ("b.mp4", "idle")
    assert len(stored(config)) == 1 and analysis_files(config) == []


def test_analysis_survives_restart_and_corrupt_file_is_dropped(
    config: AppConfig, tmp_path: Path
) -> None:
    with TestClient(create_app(config)) as client:
        upload(client, make_video(tmp_path / "a.mp4", 10))
        client.post(f"{URL}/analysis")
        wait_for(client, analysis_is("done"))
    folder = config.uploads.dir / "pier"
    (folder / f"{'0' * 32}.json.gz.tmp").write_bytes(b"partial")
    with TestClient(create_app(config)) as client:
        assert len(analysis_files(config)) == 1
        client.put(f"{URL}/source", json={"source": "upload"})
        assert client.get("/api/streams").json()[0]["mode"] == "replay"
        client.put(f"{URL}/source", json={"source": "default"})
        (folder / analysis_files(config)[0]).write_bytes(b"broken")
        client.put(f"{URL}/source", json={"source": "upload"})
        info = client.get("/api/streams").json()[0]
        assert (info["mode"], info["source"]["analysis"]["state"]) == ("live", "idle")


def test_failed_analysis_is_reported(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(analysis_job, "analyze_video", fail)
    upload(client, make_video(tmp_path / "a.mp4", 10))
    client.post(f"{URL}/analysis")
    info = wait_for(client, lambda i: i["source"]["analysis"]["error"] is not None)
    assert (info["mode"], info["source"]["analysis"]["state"]) == ("live", "idle")


def test_suspended_stage_returns_no_boxes() -> None:
    config = AnglerConfig.model_validate({"rod_model": {"mock_mode": False}})
    stream = StreamConfig.model_validate(
        {"id": "x", "url": "mock://demo", "location": {"lat": 0, "lng": 0}, "angler": {}}
    )
    suspended = [False]
    stage = AnglerStage(stream, None, config, lambda: suspended[0])  # type: ignore[arg-type]
    calls: list[int] = []
    stage.live.process = lambda *_a: calls.append(1)  # type: ignore[method-assign,assignment]
    frame = Frame(np.zeros((48, 64, 3), np.uint8), 0.0, 1)
    stage.process(frame)
    suspended[0] = True
    view, mode = stage.process(frame)
    assert (view.people, mode, len(calls)) == ([], "live", 1)
    suspended[0] = False
    stage.process(frame)
    assert len(calls) == 2
