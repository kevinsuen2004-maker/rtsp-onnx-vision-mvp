"""``WS /ws/events``：即時廣播偵測事件與每秒 FPS 統計。

訊息格式為 ``{"type": "event" | "stats", "data": {...}}``。
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()

Message = dict[str, Any]


class EventHub:
    """將訊息分送給所有訂閱者；僅在 event loop 執行緒使用。

    每位訂閱者有獨立佇列，緩慢的連線只會遺失自己最舊的訊息，不會拖慢其他人。
    """

    def __init__(self, queue_size: int = 100) -> None:
        self._queue_size = queue_size
        self._subscribers: set[asyncio.Queue[Message]] = set()

    def subscribe(self) -> asyncio.Queue[Message]:
        """新增訂閱者。"""
        queue: asyncio.Queue[Message] = asyncio.Queue(maxsize=self._queue_size)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[Message]) -> None:
        """移除訂閱者。"""
        self._subscribers.discard(queue)

    def broadcast(self, kind: Literal["event", "stats"], data: dict[str, Any]) -> None:
        """將訊息放入所有訂閱者的佇列。"""
        for queue in self._subscribers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait({"type": kind, "data": data})

    def __len__(self) -> int:
        return len(self._subscribers)


async def _send_messages(websocket: WebSocket, queue: asyncio.Queue[Message]) -> None:
    """持續將佇列中的訊息送往客戶端。"""
    while True:
        await websocket.send_json(await queue.get())


async def _wait_for_disconnect(websocket: WebSocket) -> None:
    """讀取並忽略客戶端訊息，直到對方離線。"""
    while (await websocket.receive())["type"] != "websocket.disconnect":
        pass


@router.websocket("/ws/events")
async def events_socket(websocket: WebSocket) -> None:
    """推送即時訊息，任一方向中斷即結束連線。"""
    hub: EventHub = websocket.app.state.pipeline.hub
    await websocket.accept()
    queue = hub.subscribe()
    tasks = [
        asyncio.create_task(_send_messages(websocket, queue)),
        asyncio.create_task(_wait_for_disconnect(websocket)),
    ]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            error = task.exception()
            # 傳送途中對方離線屬正常情況
            if error is not None and not isinstance(error, (WebSocketDisconnect, RuntimeError)):
                raise error
    finally:
        hub.unsubscribe(queue)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
