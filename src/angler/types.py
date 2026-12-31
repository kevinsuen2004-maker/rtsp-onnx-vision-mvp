"""釣客分析共用的資料型別；座標一律為原始畫面像素。"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.inference.detector import Detection

Box = tuple[float, float, float, float]
Line = tuple[float, float, float, float]

ANGLER_LABEL = "angler"


@dataclass(frozen=True, slots=True)
class Person:
    """單次偵測到的人物；near_water 表示是否位於水邊。"""

    box: Box
    confidence: float
    near_water: bool = True


@dataclass(frozen=True, slots=True)
class Rod:
    """單次偵測到的釣竿，line 為框內估計的竿身。"""

    box: Box
    line: Line
    near_water: bool = True


@dataclass(frozen=True, slots=True)
class Findings:
    """一張畫面的完整偵測結果。"""

    people: list[Person] = field(default_factory=list)
    rods: list[Rod] = field(default_factory=list)


@dataclass(slots=True)
class Track:
    """追蹤中的人物；angler 表示已配對到釣竿。"""

    box: Box
    confidence: float
    last_seen: float
    near_water: bool = True
    angler: bool = False
    rod_box: Box | None = None
    apart_since: float | None = None  # 開始與釣竿分離的時間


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
        x1, y1, x2, y2 = (int(round(v)) for v in track.box)
        label, target = (ANGLER_LABEL, anglers) if track.angler else ("person", people)
        target.append(Detection(label, track.confidence, (x1, y1, x2, y2)))
    return AnglerView(people, anglers, list(rods))
