"""重訓流程測試：標註累積、訓練包、匯入與切換模型，不需要模型檔。"""

from __future__ import annotations

import io
import json
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import pipeline as pipeline_module
from src.config import AppConfig
from src.inference import Detection
from src.main import create_app
from src.training import check as check_module
from src.training import models as models_module
from src.training import proposals
from src.training.check import CheckResult, ModelChecker
from src.training.scenes import FrameLabels, LabelBox, Scene, SceneFrame, SceneStore

CLASSES = ["person", "fishing_rod"]
PERSON = Detection("person", 0.9, (10, 10, 20, 20))


def make_video(path: Path, frames: int) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("此環境無法寫入測試影片")
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    return path.read_bytes()


class FakeDetector:
    """讀取檔案內容當作模型；內容為 bad 時視為無法載入。"""

    def __init__(self, config: Any) -> None:
        self.content = config.path.read_text()
        if self.content == "bad":
            raise RuntimeError("壞檔")
        self.class_names = set(CLASSES)
        self.providers: list[str] = []

    def detect(self, *_args: Any) -> list[Detection]:
        return [PERSON]


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppConfig:
    for module in (pipeline_module, check_module, models_module, proposals):
        monkeypatch.setattr(module, "Detector", FakeDetector)
    make_video(tmp_path / "pier.mp4", 300)
    (tmp_path / "models").mkdir()
    (tmp_path / "weights").mkdir()
    for name in ("person", "rod"):
        (tmp_path / "models" / f"{name}.onnx").write_text(f"old-{name}")
        (tmp_path / "weights" / f"{name}.pt").write_text(f"old-{name}")
    return AppConfig.model_validate({
        "model": {
            "path": str(tmp_path / "models/person.onnx"), "mock_mode": False,
            "target_classes": ["person"],
        },
        "angler": {"rod_model": {
            "path": str(tmp_path / "models/rod.onnx"), "mock_mode": False,
            "target_classes": ["fishing_rod"],
        }},
        "uploads": {"dir": str(tmp_path / "uploads")},
        "training": {
            "scenes_dir": str(tmp_path / "scenes"), "versions_dir": str(tmp_path / "versions"),
            "weights_dir": str(tmp_path / "weights"),
        },
        "streams": [{
            "id": "pier", "url": str(tmp_path / "pier.mp4"), "location": {"lat": 25, "lng": 121},
            "angler": {"mode": "live"},
        }],
    })


@pytest.fixture
def client(config: AppConfig) -> Iterator[TestClient]:
    with TestClient(create_app(config)) as test_client:
        yield test_client


def wait_for(read: Callable[[], Any]) -> Any:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if value := read():
            return value
        time.sleep(0.05)
    raise AssertionError("等不到預期的狀態")


def finish_job(client: TestClient) -> dict[str, Any]:
    status = wait_for(
        lambda: (s := client.get("/api/training").json()) and not s["job"]["running"] and s
    )
    assert status["job"]["error"] is None
    return status


def label_all(client: TestClient, scene: str) -> None:
    page = client.get(f"/label/{scene}").text
    data = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
    frames = {
        f["file"]: {"done": True, "boxes": s["boxes"]}
        for f, s in zip(data["frames"], data["state"])
    }
    assert client.put(data["save_url"], json={"frames": frames}).status_code == 204
    assert client.get(data["frames"][0]["url"]).headers["content-type"] == "image/jpeg"


def result_zip(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as package:
        for name, text in files.items():
            package.writestr(name, text)
    return buffer.getvalue()


def import_zip(client: TestClient, content: bytes, name: str = "結果.zip") -> Any:
    return client.put("/api/training/import", params={"name": name}, content=content)


def test_label_and_package_flow(client: TestClient) -> None:
    assert client.get("/retrain").status_code == 200
    assert client.get("/api/training/package").status_code == 409
    wait_for(lambda: client.get("/api/streams").json()[0]["fps"] > 0)
    assert client.post("/api/training/flags", json={"stream_id": "pier"}).json() == {"added": True}
    assert client.post("/api/training/prepare", json={"stream_id": "pier"}).status_code == 202
    [scene] = finish_job(client)["scenes"]
    assert scene["flagged"] == 1 and scene["waiting"] == 0
    assert scene["train"] > 10 and scene["val"] > 3
    label_all(client, scene["id"])

    response = client.get("/api/training/package")
    assert "pier-training-" in response.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(response.content)) as package:
        names = package.namelist()
        assert json.loads(package.read("package.json")) == {
            "format": 1, "base_version": None, "scenes": ["pier"],
        }
        info = json.loads(package.read("datasets/pier/dataset.json"))
        assert info["classes"] == CLASSES and len(info["frames"]) == scene["total"]
        label = package.read(f"datasets/pier/labels/{info['frames'][0]['file']}.txt").decode()
        assert label.splitlines()[0].startswith("0 0.234")
    assert {"weights/person.pt", "weights/rod.pt"} <= set(names)
    # 再準備一次不會重複加入，也不會清掉完成的標註
    client.post("/api/training/prepare", json={"stream_id": "pier"})
    again = finish_job(client)["scenes"][0]
    assert (again["total"], again["done"]) == (scene["total"], scene["total"])


def test_import_activate_and_roll_back(client: TestClient, config: AppConfig) -> None:
    content = result_zip({
        "models/person.onnx": "new-person", "candidates/rod.onnx": "worse-rod",
        "weights/person.pt": "new-person", "weights/rod.pt": "old-rod",
        "report.json": json.dumps([{"model": "person"}]), "../../evil.txt": "x",
    })
    response = import_zip(client, content)
    assert response.status_code == 200, response.text
    version = response.json()["id"]
    folder = config.training.versions_dir / version
    assert (folder / "person.onnx").read_text() == "new-person"
    assert (folder / "rod.onnx").read_text() == "old-rod"  # 沒有進步的模型沿用舊的
    assert not list(config.training.versions_dir.parent.parent.glob("evil.txt"))
    assert import_zip(client, content).json()["id"] == version  # 重複匯入不會多出版本
    assert client.get("/api/training").json()["active"] == "original"

    pipeline = client.app.state.pipeline  # type: ignore[attr-defined]
    status = client.put("/api/training/active", json={"version": version}).json()
    assert status["active"] == version
    assert pipeline.detector.content == "new-person"
    assert pipeline.training.registry.weights()[0].read_text() == "new-person"
    with TestClient(create_app(config)) as restarted:  # 重新啟動後沿用
        assert restarted.get("/api/training").json()["active"] == version

    status = client.put("/api/training/active", json={"version": "original"}).json()
    assert status["active"] == "original" and pipeline.detector.content == "old-person"
    assert client.put("/api/training/active", json={"version": "../x"}).status_code == 409


@pytest.mark.parametrize("files", [
    {"candidates/person.onnx": "worse", "report.json": "[]"},
    {"models/person.onnx": "bad", "report.json": "[]"},
    {"package.json": "{}", "weights/person.pt": "x"},
    {"readme.txt": "x"},
])
def test_unusable_results_leave_nothing_behind(
    client: TestClient, config: AppConfig, files: dict[str, str]
) -> None:
    assert import_zip(client, result_zip(files)).status_code == 409
    assert not list(config.training.versions_dir.iterdir())


def test_broken_zip_is_rejected(client: TestClient) -> None:
    assert import_zip(client, b"not a zip").status_code == 409


def test_analysis_from_other_model_is_discarded(
    client: TestClient, tmp_path: Path
) -> None:
    client.put(
        "/api/streams/pier/upload", params={"name": "新.mp4"},
        content=make_video(tmp_path / "new.mp4", 20),
    )
    client.post("/api/streams/pier/analysis")
    wait_for(lambda: client.get("/api/streams").json()[0]["mode"] == "replay")
    version = import_zip(client, result_zip({"models/person.onnx": "new", "report.json": "[]"}))
    client.put("/api/training/active", json={"version": version.json()["id"]})
    info = client.get("/api/streams").json()[0]
    assert info["modes"] == ["live"] and info["source"]["active"] == "upload"
    assert info["source"]["analysis"]["state"] == "idle"


def dataset_zip(times: list[float]) -> bytes:
    ok, jpeg = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))
    assert ok
    files: dict[str, Any] = {"dataset.json": json.dumps({
        "name": "pier", "source": "pier.mp4", "classes": CLASSES[::-1],
        "frames": [{"file": f"f{t}", "time": t, "split": "train"} for t in times],
    })}
    for t in times:
        files[f"images/f{t}.jpg"] = jpeg.tobytes()
        files[f"labels/f{t}.txt"] = "1 0.5 0.5 0.25 0.25"
    return result_zip(files)


def test_previous_labels_can_be_imported_and_merged(client: TestClient, config: AppConfig) -> None:
    assert import_zip(client, dataset_zip([0.0, 1.0])).json() == {"kind": "scene", "id": "pier"}
    import_zip(client, dataset_zip([1.0, 2.0]))
    scene = SceneStore(config.training.scenes_dir).get("pier")
    assert scene is not None and [f.time for f in scene.frames] == [0.0, 1.0, 2.0]
    assert scene.frames[0].boxes[0].c == 0  # 依類別名稱對應，不依賴原本的順序
    assert scene.frames[0].boxes[0].x1 == 24


def test_import_replaces_unfinished_frames_only(client: TestClient, config: AppConfig) -> None:
    client.post("/api/training/prepare", json={"stream_id": "pier"})
    total = finish_job(client)["scenes"][0]["total"]
    store = SceneStore(config.training.scenes_dir)
    before = store.get("pier")
    assert before is not None
    finished, unfinished = before.frames[:2]
    store.save_labels("pier", {finished.file: FrameLabels(done=True, boxes=[])})
    assert import_zip(client, dataset_zip([finished.time, unfinished.time])).status_code == 200
    after = store.get("pier")
    assert after is not None and len(after.frames) == total
    assert after.frames[0].done and after.frames[0].boxes == []   # 已完成的保留
    assert after.frames[1].done and after.frames[1].boxes[0].x1 == 24
    assert not after.frames[2].done


def test_validation_frames_near_flagged_ones_are_not_used(tmp_path: Path) -> None:
    store = SceneStore(tmp_path)
    scene = store.open("a.mp4", CLASSES, 1)
    image = np.zeros((48, 64, 3), np.uint8)
    for at in (20.0, 24.0):
        store.add_frame(scene.id, at, "val", image)
    assert store.add_frame(scene.id, 21.0, "train", image, flagged=True)
    assert not store.add_frame(scene.id, 21.1, "train", image, flagged=True)
    current = store.get(scene.id)
    assert current is not None
    assert [current.split_of(f) for f in current.frames] == ["gap", "train", "val"]
    # 同名但內容不同的影片是另一個場景
    assert store.open("a.mp4", CLASSES, 2).id == "a-2"
    assert store.open("a.mp4", CLASSES, 1).id == "a"


def test_check_explains_why_an_angler_was_missed(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert config.angler is not None
    people = [Detection("person", 0.2, (10, 10, 20, 20)), Detection("person", 0.9, (40, 10, 50, 20))]
    fakes = {"person.onnx": people, "rod.onnx": []}
    monkeypatch.setattr(check_module, "Detector", lambda model: SimpleNamespace(
        detect=lambda _image: fakes[model.path.name]
    ))
    boxes = [
        LabelBox(c=0, x1=10, y1=10, x2=20, y2=20), LabelBox(c=1, x1=20, y1=5, x2=28, y2=12),
        LabelBox(c=0, x1=40, y1=10, x2=50, y2=20), LabelBox(c=0, x1=0, y1=30, x2=9, y2=39, pending=True),
    ]
    frame = SceneFrame(
        file="f", time=0, width=64, height=48, split="val", done=True, ready=True, boxes=boxes
    )
    result = CheckResult()
    ModelChecker(config).add(
        result, Scene(id="s", source="s", classes=CLASSES), frame, np.zeros((48, 64, 3), np.uint8)
    )
    assert (result.people.found, result.people.total, result.people.wrong) == (1, 2, 0)
    assert (result.anglers.found, result.anglers.total) == (0, 1)
    assert result.reasons == {
        "人物：模型有找到，但信心低於門檻 0.35": 1, "釣客：人物沒有框到": 1,
    }
