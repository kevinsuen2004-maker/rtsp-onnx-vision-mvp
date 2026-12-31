"""釣客分析共用的資料型別；座標一律為原始畫面像素。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.inference.detector import Detection

Box = tuple[float, float, float, float]
Line = tuple[float, float, float, float]

ANGLER_LABEL = "angler"


@dataclass(frozen=True, slots=True)
class Person:
    """單次偵測到的人物。

    near_water 表示是否位於水邊；track_id 為同一張畫面上對應到的既有追蹤。
    """

    box: Box
    confidence: float
    near_water: bool = True
    track_id: int | None = None


@dataclass(frozen=True, slots=True)
class Rod:
    """單次偵測到的釣竿，line 為框內估計的竿身。"""

    box: Box
    line: Line
    near_water: bool = True


@dataclass(frozen=True, slots=True)
class Findings:
    """一張畫面的偵測結果；rods 為 None 代表這次沒有檢查釣竿。"""

    people: list[Person] = field(default_factory=list)
    rods: list[Rod] | None = None


@dataclass(slots=True)
class Track:
    """追蹤中的人物；angler 表示已配對到釣竿。"""

    box: Box
    confidence: float
    last_seen: float
    id: int = 0
    patch: np.ndarray | None = None   # 最近一次偵測到時的外觀
    hidden: bool = False              # 最近一次偵測沒有找到，暫不顯示
    near_water: bool = True
    angler: bool = False
    rod_box: Box | None = None
    apart_since: float | None = None  # 開始與釣竿分離的時間
    rod_history: tuple[bool, ...] = ()  # 最近幾次釣竿檢查是否配對成功，新的在後


@dataclass(frozen=True, slots=True)
class AnglerView:
    """某一時間點要呈現的狀態。"""

    people: list[Detection]
    anglers: list[Detection]
    rods: list[Line]


def make_view(tracks: list[Track], rods: list[Line]) -> AnglerView:
    """將追蹤狀態轉為畫面與事件規則使用的格式。"""
    people: list[Detection] = []
    anglers: list[Detection] = []
    for track in tracks:
        if track.hidden:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in track.box)
        label, target = (ANGLER_LABEL, anglers) if track.angler else ("person", people)
        target.append(Detection(label, track.confidence, (x1, y1, x2, y2)))
    return AnglerView(people, anglers, list(rods))
