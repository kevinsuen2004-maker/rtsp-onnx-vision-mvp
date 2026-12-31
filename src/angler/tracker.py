"""在兩次偵測之間以光流移動人物框，並維持人與釣竿的配對。"""

from __future__ import annotations

import cv2
import numpy as np

from src.angler.geometry import diagonal, gap, overlap, shift
from src.angler.motion import camera_motion, track_boxes, warp_box, warp_line
from src.angler.types import AnglerView, Box, Findings, Line, Track, make_view

LOST_SECONDS = 3.0        # 超過此時間未再偵測到就移除
SEPARATE_SECONDS = 1.5    # 與釣竿持續分離超過此時間就取消釣客標記
SAME_PERSON_OVERLAP = 0.5
CONFIRM_HITS, CONFIRM_WINDOW = 2, 3  # 最近 3 次釣竿檢查中有 2 次配對成功才算釣客
ROD_HISTORY = 3           # 連續 3 次檢查都沒有釣竿就取消標記
SAME_LOOK = 0.8           # 外觀相似度（0-1）達到此值，視為仍是同一人
PATCH_MARGIN = 4          # 比對外觀時允許的位移（像素）
MIN_PATCH_SIZE = 6


class AnglerTracker:
    """單一串流的追蹤狀態；非執行緒安全。"""

    def __init__(self, pair_distance: float) -> None:
        self._pair_distance = pair_distance
        self._previous: np.ndarray | None = None
        self._next_id = 1
        self.tracks: list[Track] = []
        self.rods: list[Line] = []

    @property
    def boxes(self) -> dict[int, Box]:
        """所有追蹤中的人物框，以追蹤編號為鍵。"""
        return {track.id: track.box for track in self.tracks}

    @property
    def needs_rod_check(self) -> bool:
        """是否有人剛配對到一次釣竿，需要再確認。"""
        return any(
            track.rod_history[-1:] == (True,) and not track.angler and not track.hidden
            for track in self.tracks
        )

    @property
    def angler_boxes(self) -> list[Box]:
        """已標為釣客的人物框。"""
        return [track.box for track in self.tracks if track.angler and not track.hidden]

    def view(self) -> AnglerView:
        """目前要呈現的狀態。"""
        return make_view(self.tracks, self.rods)

    def advance(self, gray: np.ndarray, now: float) -> None:
        """將追蹤狀態移動到新的畫面。"""
        previous, self._previous = self._previous, gray
        if previous is None:
            return
        matrix = camera_motion(previous, gray) if self.tracks or self.rods else None
        self.rods = [warp_line(line, matrix) for line in self.rods] if matrix is not None else []

        kept: list[Track] = []
        for track, moved in zip(self.tracks, track_boxes(previous, gray, list(self.boxes.values()))):
            if moved is None or now - track.last_seen > LOST_SECONDS:
                continue
            track.box = shift(track.box, *moved)
            _check_separation(track, matrix, now)
            kept.append(track)
        self.tracks = kept

    def merge(self, findings: Findings, now: float) -> None:
        """以新的偵測結果更新追蹤，並將釣竿配對給最近的人。

        偵測較慢時，追蹤框可能已經從人身上滑開，因此優先採用偵測當下那張畫面的
        配對；偵測沒有找到的追蹤先隱藏，短時間內再次找到時
        會恢復，並保留釣客標記。
        """
        by_id = {track.id: track for track in self.tracks}
        updated: list[Track] = []
        for person in findings.people:
            previous = by_id.get(person.track_id) if person.track_id is not None else None
            current = Track(
                person.box, person.confidence, now, self._next_id, near_water=person.near_water,
                patch=self._crop(person.box),
            )
            if previous is None:
                self._next_id += 1
            else:
                current.id = previous.id
                current.angler = previous.angler
                current.rod_box = previous.rod_box
                current.apart_since = previous.apart_since
                current.rod_history = previous.rod_history
            updated.append(current)
        seen = {track.id for track in updated}
        for track in self.tracks:
            if track.id in seen:
                continue
            if any(overlap(track.box, other.box) >= SAME_PERSON_OVERLAP for other in updated):
                continue
            # 坐著不動的人偶爾會漏偵測；外觀沒變就繼續顯示，滑到地面的框則會隱藏
            track.hidden = not self._looks_same(track)
            updated.append(track)
        self.tracks = updated

        if findings.rods is None:  # 這次沒有檢查釣竿，沿用先前的結果
            return
        self.rods = [rod.line for rod in findings.rods]
        visible = [track for track in self.tracks if not track.hidden]
        paired: set[int] = set()
        for rod in findings.rods:
            nearest = min(visible, key=lambda t: gap(t.box, rod.box), default=None)
            if nearest is None or gap(nearest.box, rod.box) > self._pair_distance:
                continue
            if rod.near_water and nearest.near_water:
                paired.add(nearest.id)
                nearest.rod_box = rod.box
                nearest.apart_since = None
        for track in visible:
            _update_angler(track, track.id in paired)


    def _crop(self, box: Box, margin: int = 0) -> np.ndarray | None:
        """裁切目前畫面；超出畫面或太小時為 None。"""
        if self._previous is None:
            return None
        x1, y1, x2, y2 = (round(v) for v in box)
        left, top = max(0, x1 - margin), max(0, y1 - margin)
        patch = self._previous[top:max(0, y2 + margin), left:max(0, x2 + margin)]
        return patch.copy() if min(patch.shape) >= MIN_PATCH_SIZE else None

    def _looks_same(self, track: Track) -> bool:
        """目前框內是否仍是上次偵測到的人。"""
        area = self._crop(track.box, PATCH_MARGIN)
        patch = track.patch
        if area is None or patch is None:
            return False
        if area.shape[0] < patch.shape[0] or area.shape[1] < patch.shape[1]:
            return False
        scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        return float(scores.max()) >= SAME_LOOK


def _update_angler(track: Track, paired: bool) -> None:
    """多次檢查都配對到釣竿才標為釣客，避免單次誤判；連續找不到則取消。"""
    track.rod_history = (*track.rod_history, paired)[-ROD_HISTORY:]
    if sum(track.rod_history[-CONFIRM_WINDOW:]) >= CONFIRM_HITS:
        track.angler = True
    elif not any(track.rod_history):
        track.angler, track.rod_box, track.apart_since = False, None, None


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
        track.rod_history = ()
