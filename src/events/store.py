"""記憶體事件暫存（Ring Buffer）。"""

from __future__ import annotations

from collections import deque

from src.events.rules import DetectionEvent


class EventStore:
    """只保留最近 ``max_history`` 筆事件；僅在 event loop 執行緒存取。"""

    def __init__(self, max_history: int) -> None:
        self._events: deque[DetectionEvent] = deque(maxlen=max_history)

    def append(self, event: DetectionEvent) -> None:
        """加入事件，容量已滿時自動淘汰最舊的一筆。"""
        self._events.append(event)

    def recent(self, limit: int) -> list[DetectionEvent]:
        """取得最近事件，由新到舊排列。"""
        return list(self._events)[::-1][:limit]

    def __len__(self) -> int:
        return len(self._events)
