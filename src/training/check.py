"""用標註好的驗證畫面，在平台上實測模型，並說明漏掉的原因。

和 Colab 的成績不同，這裡包含平台的水面、大小與人竿配對規則，因此能分辨漏框是模型
沒學會，還是被規則濾掉。只看單張畫面，不含播放時的追蹤與多次確認。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from src.angler import AnglerDetector
from src.angler.geometry import WaterMap, gap
from src.angler.types import Box
from src.config import AppConfig
from src.inference import Detection, Detector
from src.training.scenes import Scene, SceneFrame, SceneStore

MATCH_IOU = 0.3  # 細小的框差一兩個像素影響就很大，因此放寬


class CheckCancelled(Exception):
    """驗證在完成前被取消。"""


@dataclass(slots=True)
class Count:
    """一種目標的統計。"""

    total: int = 0   # 標註中的數量
    found: int = 0
    wrong: int = 0   # 標註中沒有、卻被框出來

    def as_dict(self) -> dict[str, int]:
        return {"total": self.total, "found": self.found, "wrong": self.wrong}


@dataclass(slots=True)
class CheckResult:
    """一組畫面的實測結果。"""

    frames: int = 0
    people: Count = field(default_factory=Count)
    rods: Count = field(default_factory=Count)
    anglers: Count = field(default_factory=Count)
    reasons: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, Any]:
        """API 格式。"""
        return {
            "frames": self.frames, "people": self.people.as_dict(), "rods": self.rods.as_dict(),
            "anglers": self.anglers.as_dict(),
            "reasons": [{"text": t, "count": n} for t, n in self.reasons.most_common()],
        }


class ModelChecker:
    """以一組模型評估標註畫面。"""

    def __init__(self, config: AppConfig) -> None:
        assert config.angler is not None
        self._angler = config.angler
        self._people = Detector(config.model)
        self._rods = Detector(config.angler.rod_model)
        self._rod_label = (config.angler.rod_model.target_classes or ["fishing_rod"])[0]

    def add(self, result: CheckResult, scene: Scene, frame: SceneFrame, image: np.ndarray) -> None:
        """評估一張畫面並累加到 ``result``。"""
        raw = self._people.detect(image)
        # 直接沿用同一次人物偵測，不重複推論
        detector = AnglerDetector(
            SimpleNamespace(detect=lambda _image: raw),  # type: ignore[arg-type]
            self._rods, self._angler,
        )
        findings = detector.detect(image)
        found_people = [person.box for person in findings.people]
        found_rods = findings.rods or []
        people, rods = self._truth(scene, frame, self._angler.person_label), self._truth(
            scene, frame, self._rod_label
        )
        result.frames += 1

        matched = match(people, found_people)
        _count(result.people, people, found_people, matched)
        water = WaterMap(image)
        for index, box in enumerate(people):
            if index not in matched:
                result.reasons[f"人物：{self._why_missed(box, raw, water)}"] += 1

        rod_boxes = [rod.box for rod in found_rods]
        matched_rods = match(rods, rod_boxes)
        _count(result.rods, rods, rod_boxes, matched_rods)

        limit = self._angler.pair_distance_px
        expected = pair(people, rods, limit)
        near = [
            rod.box for rod in found_rods if rod.near_water
        ]
        actual = {
            person: rod for person, rod in pair(found_people, near, limit).items()
            if findings.people[person].near_water
        }
        result.anglers.total += len(expected)
        hits = 0
        for person, rod in expected.items():
            if matched.get(person) in actual:
                hits += 1
            elif person not in matched:
                result.reasons["釣客：人物沒有框到"] += 1
            elif not water.is_near(people[person], self._angler.water_near_px):
                result.reasons["釣客：被判定為離水面太遠"] += 1
            elif rod not in matched_rods:
                result.reasons["釣客：釣竿沒有框到"] += 1
            else:
                result.reasons["釣客：人和釣竿沒有配對成功"] += 1
        result.anglers.found += hits
        result.anglers.wrong += len(actual) - hits

    @staticmethod
    def _truth(scene: Scene, frame: SceneFrame, label: str) -> list[Box]:
        return [
            (box.x1, box.y1, box.x2, box.y2) for box in frame.boxes
            if not box.pending and scene.classes[box.c] == label
        ]

    def _why_missed(self, box: Box, raw: Sequence[Detection], water: WaterMap) -> str:
        """漏掉的人是模型沒找到，還是被平台的規則濾掉。"""
        near = [
            item for item in raw
            if item.label == self._angler.person_label and iou(item.bbox, box) >= MATCH_IOU
        ]
        if not near:
            return "模型沒有找到"
        best = max(near, key=lambda item: item.confidence)
        if water.is_on_water(best.bbox):
            return "模型有找到，但被判定為在水面上"
        if best.confidence < self._angler.new_person_conf:
            return f"模型有找到，但信心低於門檻 {self._angler.new_person_conf:g}"
        return "模型有找到，但大小和其他人差太多，或和別的框重疊"


def check_models(
    configs: dict[str, AppConfig],
    store: SceneStore,
    on_progress: Callable[[float], None],
    should_stop: Callable[[], bool],
) -> dict[str, Any]:
    """以相同的驗證畫面評估各組模型，依場景分開統計。"""
    jobs = [(scene, frame) for scene in store.scenes() for frame in scene.done_frames("val")]
    if not jobs:
        raise ValueError("還沒有完成標註的驗證畫面")
    checkers = {name: ModelChecker(config) for name, config in configs.items()}
    results: dict[str, dict[str, CheckResult]] = {}
    for index, (scene, frame) in enumerate(jobs):
        image = store.read_image(scene.id, frame.file)
        for name, checker in checkers.items():
            if should_stop():
                raise CheckCancelled
            scenes = results.setdefault(scene.id, {})
            checker.add(scenes.setdefault(name, CheckResult()), scene, frame, image)
        on_progress((index + 1) / len(jobs))
    return {
        "scenes": [
            {"id": scene_id, "models": {name: item.as_dict() for name, item in models.items()}}
            for scene_id, models in results.items()
        ]
    }


def iou(a: Box, b: Box) -> float:
    """交集除以聯集。"""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    both = width * height
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def match(truth: Sequence[Box], found: Sequence[Box]) -> dict[int, int]:
    """一對一配對，重疊最多者優先；鍵為標註、值為偵測的索引。"""
    pairs = sorted(
        ((iou(a, b), i, j) for i, a in enumerate(truth) for j, b in enumerate(found)), reverse=True
    )
    result: dict[int, int] = {}
    for score, i, j in pairs:
        if score < MATCH_IOU:
            break
        if i not in result and j not in result.values():
            result[i] = j
    return result


def pair(people: Sequence[Box], rods: Sequence[Box], limit: float) -> dict[int, int]:
    """每支釣竿配給最近的人，規則與播放時相同；鍵為人物、值為釣竿的索引。"""
    result: dict[int, int] = {}
    for index, rod in enumerate(rods):
        nearest = min(range(len(people)), key=lambda i: gap(people[i], rod), default=None)
        if nearest is not None and gap(people[nearest], rod) <= limit:
            result.setdefault(nearest, index)
    return result


def _count(count: Count, truth: Sequence[Box], found: Sequence[Box], matched: dict[int, int]) -> None:
    count.total += len(truth)
    count.found += len(matched)
    count.wrong += len(found) - len(matched)
