"""釣客分析單元測試，不需要模型檔。"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.angler import AnglerDetector, AnglerTracker, AnglerView, LiveAngler
from src.angler import detector as detector_module
from src.angler.detector import match_tracks, select_tiles
from src.angler.geometry import WaterMap, gap, overlap
from src.angler.live import move_findings, sample_frames
from src.angler.replay import Analysis, VideoInfo, analyze_video, load_analysis, save_analysis
from src.angler.types import Findings, Person, Rod
from src.config import AnglerConfig, AppConfig, ModelConfig
from src.inference import Detection

WIDTH, HEIGHT = 640, 480
DECK_COLOR, WATER_COLOR = (120, 150, 180), (120, 110, 60)
WATER_TOP = 300
PERSON = (300, 250, 324, 274)
ROD = (326, 255, 350, 290)


def make_config(**overrides: object) -> AnglerConfig:
    return AnglerConfig.model_validate({"rod_model": ModelConfig(mock_mode=False), **overrides})


def make_scene(offset: int = 0) -> np.ndarray:
    """上半部為有紋理的碼頭、下半部為水面，整個場景可水平平移。"""
    noise = np.random.default_rng(0).integers(-40, 40, (HEIGHT // 8, WIDTH // 8, 1))
    texture = cv2.resize(noise.astype(np.float32), (WIDTH, HEIGHT))[..., None]
    image = np.clip(np.array(DECK_COLOR) + texture, 0, 255).astype(np.uint8)
    image[WATER_TOP:] = WATER_COLOR
    return np.roll(image, offset, axis=1)


def gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def rod(box: tuple[int, int, int, int] = ROD, near_water: bool = True) -> Rod:
    return Rod(box, box, near_water)


def confirm_angler(tracker: AnglerTracker, *people: Person) -> None:
    """連續兩次偵測都有釣竿，使第一個人成為釣客。"""
    tracker.merge(Findings([*people], [rod()]), 0)
    tracker.merge(Findings([replace(p, track_id=i + 1) for i, p in enumerate(people)], [rod()]), 0)


class FakeDetector:
    """回傳固定結果，並記錄收到的影像。"""

    def __init__(self, *items: Detection, delay: float = 0) -> None:
        self.items = list(items)
        self.delay = delay
        self.shapes: list[tuple[int, ...]] = []

    def detect(self, image: np.ndarray) -> list[Detection]:
        time.sleep(self.delay)
        self.shapes.append(image.shape)
        return self.items


def person(box: tuple[int, int, int, int], confidence: float = 0.9) -> Detection:
    return Detection("person", confidence, box)


# ---------- 幾何與水面 ----------


def test_overlap_uses_smaller_box_and_gap_uses_edges() -> None:
    assert overlap((0, 0, 100, 100), (10, 10, 20, 20)) == 1.0
    assert overlap((0, 0, 10, 10), (20, 0, 30, 10)) == 0.0
    assert gap((0, 0, 10, 10), (13, 14, 20, 20)) == 5.0
    assert gap((0, 0, 10, 10), (5, 5, 20, 20)) == 0.0


def test_water_map_separates_edge_deck_and_water() -> None:
    water = WaterMap(make_scene())
    assert water.is_near((300, 270, 320, 290), 30)
    assert not water.is_near((300, 50, 320, 70), 30)
    assert water.is_on_water((300, 400, 320, 420))
    assert not water.is_on_water((300, 285, 320, 306))  # 探出水面的人需保留


def test_scene_without_water_disables_water_rule() -> None:
    dry = np.full((HEIGHT, WIDTH, 3), DECK_COLOR, np.uint8)
    assert WaterMap(dry).is_near((10, 10, 20, 20), 1)


# ---------- 單張偵測 ----------


def test_tiles_stay_inside_frame_and_are_unique() -> None:
    tiles = select_tiles(WIDTH, HEIGHT, 192, [(0, 0, 10, 10), (5, 5, 12, 12), (630, 470, 640, 480)])
    assert tiles == [(0, 0), (WIDTH - 192, HEIGHT - 192)]
    # 相距 100 像素的兩人可放進同一個區塊，且區塊需涵蓋人物周圍
    (left, top), = select_tiles(WIDTH, HEIGHT, 192, [(200, 200, 220, 220), (300, 200, 320, 220)])
    assert left <= 176 and left + 192 >= 344 and top <= 176 and top + 192 >= 244
    assert len(select_tiles(WIDTH, HEIGHT, 192, [(100, 100, 500, 400)])) == 1  # 比區塊大也會結束
    assert select_tiles(100, 80, 192, [(0, 0, 5, 5)]) == [(0, 0)]


def test_detector_searches_rods_only_near_waterside_people(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detector_module, "_rod_line", lambda _gray, box: box)
    people = FakeDetector(person(PERSON), person((100, 20, 124, 44)))
    rods = FakeDetector(Detection("fishing_rod", 0.8, (10, 10, 30, 40)))
    findings = AnglerDetector(people, rods, make_config(water_near_px=60)).detect(make_scene())

    assert [item.near_water for item in findings.people] == [True, False]
    assert rods.shapes == [(192, 192, 3)]
    (left, top), = select_tiles(WIDTH, HEIGHT, 192, [PERSON])
    assert findings.rods[0].box == (left + 10, top + 10, left + 30, top + 40)


def test_low_confidence_person_only_refreshes_known_track() -> None:
    detector = AnglerDetector(FakeDetector(person(PERSON, 0.2)), FakeDetector(), make_config())
    assert detector.detect(make_scene()).people == []
    assert len(detector.detect(make_scene(), known={7: PERSON}).people) == 1


def test_overlapping_detections_of_same_person_are_merged() -> None:
    people = FakeDetector(person(PERSON, 0.9), person((302, 252, 330, 280), 0.5))
    found = AnglerDetector(people, FakeDetector(), make_config()).detect(make_scene()).people
    assert [item.box for item in found] == [PERSON]


def test_tracks_are_matched_one_to_one_by_best_overlap() -> None:
    known = {1: (0, 0, 20, 20), 2: (12, 0, 32, 20), 3: (200, 200, 220, 220)}
    boxes = [(10, 0, 30, 20), (1, 0, 21, 20), (100, 100, 120, 120)]
    assert match_tracks(boxes, known) == [2, 1, None]


def test_rods_are_skipped_when_only_people_are_requested() -> None:
    rods = FakeDetector()
    detector = AnglerDetector(FakeDetector(person(PERSON)), rods, make_config())
    assert detector.detect(make_scene(), with_rods=False).rods is None
    assert rods.shapes == []


def test_size_filter_and_water_remove_false_people() -> None:
    normal = [person((x, 100, x + 20, 120)) for x in range(0, 250, 50)]
    detector = AnglerDetector(
        FakeDetector(*normal, person((400, 50, 550, 200)), person((400, 400, 420, 420))),
        FakeDetector(), make_config(),
    )
    assert [item.box for item in detector.detect(make_scene()).people] == [n.bbox for n in normal]


def test_blank_region_has_no_rod_line() -> None:
    assert detector_module._rod_line(np.zeros((100, 100), np.uint8), (10, 10, 40, 40)) is None


# ---------- 追蹤與配對 ----------


def test_person_with_nearby_rod_becomes_angler() -> None:
    tracker = AnglerTracker(pair_distance=12)
    confirm_angler(tracker, Person(PERSON, 0.9), Person((100, 100, 120, 120), 0.8))
    view = tracker.view()
    assert [item.bbox for item in view.anglers] == [PERSON]
    assert [item.bbox for item in view.people] == [(100, 100, 120, 120)]
    assert view.anglers[0].label == "angler"


@pytest.mark.parametrize(
    ("target", "near_person", "near_rod"),
    [((400, 255, 420, 290), True, True), (ROD, False, True), (ROD, True, False)],
)
def test_distant_or_inland_rod_is_not_paired(
    target: tuple[int, int, int, int], near_person: bool, near_rod: bool
) -> None:
    tracker = AnglerTracker(pair_distance=12)
    for track_id in (None, 1, 1):
        item = Person(PERSON, 0.9, near_person, track_id)
        tracker.merge(Findings([item], [rod(target, near_rod)]), 0)
    assert tracker.view().anglers == []


def test_tracks_follow_motion_and_keep_angler_state() -> None:
    tracker = AnglerTracker(pair_distance=12)
    tracker.advance(gray(make_scene()), 0)
    confirm_angler(tracker, Person(PERSON, 0.9))
    for index in range(1, 6):
        tracker.advance(gray(make_scene(index * 3)), index / 30)
    assert tracker.boxes[1] == pytest.approx((315, 250, 339, 274), abs=1)
    assert tracker.rods[0] == pytest.approx((341, 255, 365, 290), abs=1.5)

    tracker.merge(Findings([Person((316, 251, 338, 273), 0.7, track_id=1)]), 0.2)
    assert len(tracker.tracks) == 1
    assert tracker.view().anglers[0].confidence == 0.7


def test_angler_state_ends_after_leaving_rod() -> None:
    tracker = AnglerTracker(pair_distance=12)
    frame = gray(make_scene())
    tracker.advance(frame, 0)
    confirm_angler(tracker, Person(PERSON, 0.9))
    tracker.tracks[0].rod_box = (500, 50, 520, 80)
    tracker.advance(frame, 0.1)
    tracker.advance(frame, 1.5)
    assert tracker.angler_boxes
    tracker.advance(frame, 1.7)
    assert not tracker.angler_boxes and tracker.boxes


def test_single_rod_hit_is_not_enough_but_requests_another_check() -> None:
    tracker = AnglerTracker(pair_distance=12)
    tracker.merge(Findings([Person(PERSON, 0.9)], [rod()]), 0)
    assert not tracker.angler_boxes and tracker.needs_rod_check
    tracker.merge(Findings([Person(PERSON, 0.9, track_id=1)], []), 1)
    assert not tracker.angler_boxes and not tracker.needs_rod_check


def test_angler_state_ends_after_three_checks_without_rod() -> None:
    tracker = AnglerTracker(pair_distance=12)
    confirm_angler(tracker, Person(PERSON, 0.9))
    seen = [Person(PERSON, 0.9, track_id=1)]
    states = []
    for rods in ([], None, [], []):  # None 代表沒有檢查，不列入計算
        tracker.merge(Findings(seen, rods), 1)
        states.append(bool(tracker.angler_boxes))
    assert states == [True, True, True, False]


def test_drifted_box_does_not_remain_after_slow_detection() -> None:
    """追蹤框滑開後，新偵測應取代它，而不是在原地留下殘留框。"""
    tracker = AnglerTracker(pair_distance=12)
    confirm_angler(tracker, Person(PERSON, 0.9))
    moved = (380, 250, 404, 274)  # 與目前的追蹤框完全不重疊
    tracker.merge(Findings([Person(moved, 0.8, track_id=1)]), 1.5)
    view = tracker.view()
    assert view.people == []
    assert [item.bbox for item in view.anglers] == [moved]


def test_missed_person_is_hidden_and_recovers_angler_state() -> None:
    tracker = AnglerTracker(pair_distance=12)
    confirm_angler(tracker, Person(PERSON, 0.9))
    tracker.merge(Findings([]), 1)
    assert tracker.view().people == tracker.view().anglers == []
    assert tracker.rods  # 這次沒有檢查釣竿，保留先前結果

    tracker.merge(Findings([Person(PERSON, 0.6, track_id=1)]), 2)
    assert [item.bbox for item in tracker.view().anglers] == [PERSON]


def test_missed_person_stays_visible_only_while_looking_the_same() -> None:
    frame = gray(make_scene())
    tracker = AnglerTracker(pair_distance=12)
    tracker.advance(frame, 0)
    tracker.merge(Findings([Person(PERSON, 0.9), Person((100, 100, 130, 130), 0.9)]), 0)
    tracker.tracks[1].box = (200, 100, 230, 130)  # 第二框滑到別處
    tracker.merge(Findings([]), 1)
    assert [item.bbox for item in tracker.view().people] == [PERSON]


def test_person_not_seen_again_is_removed() -> None:
    tracker = AnglerTracker(pair_distance=12)
    frame = gray(make_scene())
    tracker.advance(frame, 0)
    tracker.merge(Findings([Person(PERSON, 0.9)]), 0)
    tracker.advance(frame, 2.9)
    assert tracker.boxes
    tracker.advance(frame, 3.1)
    assert not tracker.boxes


# ---------- 即時模式 ----------


def test_sample_frames_keeps_both_ends() -> None:
    frames = [np.full((1, 1), i) for i in range(20)]
    assert [int(f[0, 0]) for f in sample_frames(frames, 4)] == [0, 5, 10, 14, 19]
    assert len(sample_frames(frames[:1], 4)) == 1


def test_late_findings_are_moved_to_latest_frame() -> None:
    frames = [gray(make_scene(offset)) for offset in (0, 6, 12)]
    moved = move_findings(Findings([Person(PERSON, 0.9)], [rod()]), frames)
    assert moved.people[0].box == pytest.approx((312, 250, 336, 274), abs=1)
    assert moved.rods[0].box == pytest.approx((338, 255, 362, 290), abs=1.5)


def make_live(delay: float) -> LiveAngler:
    config = make_config(detect_interval_seconds=0.01)
    people = FakeDetector(person(PERSON), delay=delay)
    return LiveAngler(AnglerDetector(people, FakeDetector(), config), config, "test")


def test_live_mode_does_not_block_and_compensates_delay() -> None:
    live = make_live(delay=0.3)
    live.start()
    try:
        started = time.monotonic()
        assert live.process(make_scene(), 0.0, 0).people == []
        assert time.monotonic() - started < 0.2  # 不等待 0.3 秒的偵測
        for index in range(1, 6):
            live.process(make_scene(index * 3), index / 30, index)
        time.sleep(0.6)
        view = live.process(make_scene(18), 0.2, 6)
        assert view.people[0].bbox == pytest.approx((318, 250, 342, 274), abs=2)
        assert live.detect_seconds is not None
    finally:
        live.stop()


def test_live_mode_discards_results_from_before_video_loop() -> None:
    live = make_live(delay=0.2)
    live.start()
    try:
        live.process(make_scene(), 10.0, 100)
        assert live.process(make_scene(), 10.1, 0).people == []  # 影片重頭播放
        time.sleep(0.4)
        assert live.process(make_scene(), 10.2, 1).people == []
    finally:
        live.stop()


# ---------- 預先分析 ----------


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "scene.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (WIDTH, HEIGHT))
    if not writer.isOpened():
        pytest.skip("此環境無法寫入測試影片")
    for index in range(12):
        writer.write(make_scene(index))
    writer.release()
    return path


def test_analysis_round_trip(video: Path, tmp_path: Path) -> None:
    config = make_config()
    people = FakeDetector(person(PERSON))
    analysis = analyze_video(video, AnglerDetector(people, FakeDetector(), config), config)
    assert len(analysis.frames) == 12
    assert len(people.shapes) == 2  # 10 FPS 下每秒偵測一次：第 0 與第 10 格
    assert all(len(view.people) == 1 for view in analysis.frames)

    path = tmp_path / "out" / "scene.json.gz"
    save_analysis(analysis, path)
    loaded = load_analysis(path, video)
    assert [v.people[0].bbox for v in loaded.frames] == [v.people[0].bbox for v in analysis.frames]


def test_analysis_must_match_video(video: Path, tmp_path: Path) -> None:
    path = tmp_path / "scene.json.gz"
    save_analysis(Analysis(VideoInfo(1, 2, 3, 4.0), [AnglerView([], [], [])]), path)
    with pytest.raises(ValueError, match="重新分析"):
        load_analysis(path, video)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="無法讀取"):
        load_analysis(path, video)


# ---------- 設定 ----------


def test_angler_stream_requires_angler_section() -> None:
    stream = {
        "id": "pier", "url": "pier.mp4", "location": {"lat": 25, "lng": 121}, "angler": {}
    }
    model = {"mock_mode": False}
    with pytest.raises(ValueError, match="angler"):
        AppConfig.model_validate({"streams": [stream], "model": model})
    with pytest.raises(ValueError, match="mock_mode"):
        AppConfig.model_validate({"streams": [stream], "angler": {"rod_model": model}})
    AppConfig.model_validate({"streams": [stream], "model": model, "angler": {"rod_model": model}})
