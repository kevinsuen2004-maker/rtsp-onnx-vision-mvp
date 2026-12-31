"""在兩次偵測之間以光流移動人物框，並維持人與釣竿的配對。"""

from __future__ import annotations

import numpy as np

from src.angler.geometry import diagonal, gap, overlap, shift
from src.angler.motion import camera_motion, track_boxes, warp_box, warp_line
from src.angler.types import AnglerView, Box, Findings, Line, Track, make_view

LOST_SECONDS = 3.0        # 超過此時間未再偵測到就移除
SEPARATE_SECONDS = 1.5    # 與釣竿持續分離超過此時間就取消釣客標記
SAME_PERSON_OVERLAP = 0.5


class AnglerTracker:
    """單一串流的追蹤狀態；非執行緒安全。"""

    def __init__(self, pair_distance: float) -> None:
        self._pair_distance = pair_distance
        self._previous: np.ndarray | None = None
        self.tracks: list[Track] = []
        self.rods: list[Line] = []

    @property
    def boxes(self) -> list[Box]:
        """所有追蹤中的人物框。"""
        return [track.box for track in self.tracks]

    @property
    def angler_boxes(self) -> list[Box]:
        """已標為釣客的人物框。"""
        return [track.box for track in self.tracks if track.angler]

    def view(self) -> AnglerView:
        """目前要呈現的狀態。"""
        return make_view(self.tracks, self.rods)

    def advance(self, gray: np.ndarray, now: float) -> None:
        """將追蹤狀態移動到新的畫面。"""
        previous, self._previous = self._previous, gray
        if previous is None:
            return
        matrix = None
        if self.rods or any(track.angler for track in self.tracks):
            matrix = camera_motion(previous, gray)
        self.rods = [warp_line(line, matrix) for line in self.rods] if matrix is not None else []

        kept: list[Track] = []
        for track, moved in zip(self.tracks, track_boxes(previous, gray, self.boxes)):
            if moved is None or now - track.last_seen > LOST_SECONDS:
                continue
            track.box = shift(track.box, *moved)
            _check_separation(track, matrix, now)
            kept.append(track)
        self.tracks = kept

    def merge(self, findings: Findings, now: float) -> None:
        """以新的偵測結果更新追蹤，並將釣竿配對給最近的人。"""
        for person in findings.people:
            matches = [t for t in self.tracks if overlap(t.box, person.box) >= SAME_PERSON_OVERLAP]
            best = max(matches, key=lambda t: overlap(t.box, person.box), default=None)
            current = Track(person.box, person.confidence, now, person.near_water)
            if best is not None:
                current.angler = best.angler
                current.rod_box = best.rod_box
                current.apart_since = best.apart_since
            self.tracks = [t for t in self.tracks if not any(t is m for m in matches)] + [current]

        self.rods = [rod.line for rod in findings.rods]
        for rod in findings.rods:
            nearest = min(self.tracks, key=lambda t: gap(t.box, rod.box), default=None)
            if nearest is None or gap(nearest.box, rod.box) > self._pair_distance:
                continue
            if rod.near_water and nearest.near_water:
                nearest.angler = True
                nearest.rod_box = rod.box
                nearest.apart_since = None


def _check_separation(track: Track, matrix: np.ndarray | None, now: float) -> None:
    """釣竿位置跟著鏡頭移動；人離開釣竿一段時間後取消標記。"""
    if track.rod_box is None:
        return
    if matrix is None:  # 沒有鏡頭移動資訊時無法判斷是否分離
        track.apart_since = None
        return
    track.rod_box = warp_box(track.rod_box, matrix)
    if gap(track.box, track.rod_box) <= max(24.0, 1.5 * diagonal(track.box)):
        track.apart_since = None
    elif track.apart_since is None:
        track.apart_since = now
    elif now - track.apart_since >= SEPARATE_SECONDS:
        track.angler, track.rod_box, track.apart_since = False, None, None
