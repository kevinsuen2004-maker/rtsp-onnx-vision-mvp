"""ROI 與冷卻規則單元測試。"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.config import StreamConfig
from src.events import DetectionEvent, EventStore, RuleEngine
from src.inference import Detection

FRAME_SIZE = (1000, 1000)
LEFT = {"name": "left", "points": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]}
RIGHT = {"name": "right", "points": [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]}


class FakeClock:
    """可手動調整的時鐘。"""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    """每個測試使用獨立時鐘。"""
    return FakeClock()


def make_engine(clock: FakeClock, *zones: dict[str, Any]) -> RuleEngine:
    """建立冷卻時間為 10 秒的規則引擎。"""
    stream = StreamConfig.model_validate(
        {
            "id": "cam",
            "url": "mock://demo",
            "location": {"lat": 25.0, "lng": 121.5},
            "roi_polygons": zones,
        }
    )
    return RuleEngine(stream, cooldown_seconds=10, clock=clock)


def make_detection(x: int, y: int, label: str = "car", confidence: float = 0.9) -> Detection:
    """建立中心點位於 (x, y) 的偵測框。"""
    return Detection(label, confidence, (x - 20, y - 20, x + 20, y + 20))


def evaluate(engine: RuleEngine, *detections: Detection) -> list[DetectionEvent]:
    """以固定畫面尺寸與時間評估。"""
    return engine.evaluate(detections, FRAME_SIZE, timestamp=0.0)


def test_center_inside_roi_creates_event(clock: FakeClock) -> None:
    events = evaluate(make_engine(clock, LEFT), make_detection(250, 500))
    assert [(event.zone, event.in_roi) for event in events] == [("left", True)]


def test_overlapping_box_with_center_outside_is_ignored(clock: FakeClock) -> None:
    # 偵測框跨過 x=500 的邊界，但中心點在區域外
    assert evaluate(make_engine(clock, LEFT), make_detection(510, 500)) == []


def test_center_on_boundary_counts_as_inside(clock: FakeClock) -> None:
    events = evaluate(make_engine(clock, LEFT, RIGHT), make_detection(500, 500))
    assert {event.zone for event in events} == {"left", "right"}


def test_cooldown_blocks_until_elapsed(clock: FakeClock) -> None:
    engine = make_engine(clock, LEFT)
    item = make_detection(250, 500)
    assert len(evaluate(engine, item)) == 1
    clock.now = 9.9
    assert evaluate(engine, item) == []
    clock.now = 10.0
    assert len(evaluate(engine, item)) == 1


def test_cooldown_is_independent_per_class_and_zone(clock: FakeClock) -> None:
    engine = make_engine(clock, LEFT, RIGHT)
    assert len(evaluate(engine, make_detection(250, 500))) == 1
    assert len(evaluate(engine, make_detection(250, 500, label="person"))) == 1
    assert len(evaluate(engine, make_detection(750, 500))) == 1
    assert evaluate(engine, make_detection(250, 500), make_detection(750, 500)) == []


def test_highest_confidence_represents_same_class(clock: FakeClock) -> None:
    events = evaluate(
        make_engine(clock, LEFT),
        make_detection(100, 500, confidence=0.6),
        make_detection(300, 500, confidence=0.8),
    )
    assert [event.confidence for event in events] == [0.8]


def test_stream_without_roi_monitors_whole_frame(clock: FakeClock) -> None:
    events = evaluate(make_engine(clock), make_detection(900, 900))
    assert [(event.zone, event.in_roi) for event in events] == [(None, False)]


def test_roi_scales_with_frame_size(clock: FakeClock) -> None:
    engine = make_engine(clock, LEFT)
    item = make_detection(600, 300)
    assert engine.evaluate([item], (1000, 1000), 0.0) == []
    assert len(engine.evaluate([item], (2000, 1000), 0.0)) == 1


def test_event_json_contains_required_fields(clock: FakeClock) -> None:
    event = evaluate(make_engine(clock, LEFT), make_detection(250, 500))[0]
    payload = json.loads(event.model_dump_json())

    assert payload.pop("event_id")
    assert payload == {
        "stream_id": "cam",
        "timestamp": "1970-01-01T00:00:00Z",
        "label": "car",
        "confidence": 0.9,
        "bbox": [230, 480, 270, 520],
        "in_roi": True,
        "zone": "left",
        "location": {"lat": 25.0, "lng": 121.5, "is_demo": False},
        "source_name": None,
    }


def test_event_store_keeps_latest_events_newest_first(clock: FakeClock) -> None:
    store = EventStore(max_history=2)
    engine = make_engine(clock)
    for label in ("car", "bus", "person"):
        for event in evaluate(engine, make_detection(100, 100, label=label)):
            store.append(event)

    assert [event.label for event in store.recent(10)] == ["person", "bus"]
    assert [event.label for event in store.recent(1)] == ["person"]
