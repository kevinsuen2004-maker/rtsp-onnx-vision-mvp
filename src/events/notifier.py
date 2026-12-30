"""以 httpx 非同步推送 Webhook。"""

from __future__ import annotations

import asyncio
import logging

import httpx

from src.events.rules import DetectionEvent

logger = logging.getLogger(__name__)


class WebhookNotifier:
    """透過佇列在背景推送事件，接收端緩慢或故障時不影響偵測。

    連線錯誤、429 與 5xx 會重試；佇列已滿時捨棄最舊的事件。
    """

    def __init__(
        self,
        url: str | None,
        *,
        timeout: float = 5.0,
        max_attempts: int = 3,
        retry_delay: float = 1.0,
        queue_size: int = 100,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = url
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._retry_delay = retry_delay
        self._transport = transport
        self._queue: asyncio.Queue[DetectionEvent] = asyncio.Queue(maxsize=queue_size)
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        """啟動背景推送；未設定 URL 時不做任何事。"""
        if self._url and self._task is None:
            self._task = asyncio.create_task(self._run(self._url), name="webhook-notifier")

    def submit(self, event: DetectionEvent) -> None:
        """將事件排入佇列，立即返回。"""
        if self._task is None:
            return
        if self._queue.full():
            dropped = self._queue.get_nowait()
            self._queue.task_done()
            logger.warning("Webhook 佇列已滿，捨棄事件 %s", dropped.event_id)
        self._queue.put_nowait(event)

    async def stop(self, drain_seconds: float = 3.0) -> None:
        """在時限內送完剩餘事件後結束。"""
        if self._task is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), drain_seconds)
        except TimeoutError:
            logger.warning("關閉時仍有 Webhook 事件未送達")
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
        self._task = None

    async def _run(self, url: str) -> None:
        """依序取出事件並推送。"""
        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            while True:
                event = await self._queue.get()
                try:
                    await self._deliver(client, url, event)
                except Exception:  # 單一事件失敗不應終止推送工作
                    logger.exception("Webhook 推送發生未預期錯誤：%s", event.event_id)
                finally:
                    self._queue.task_done()

    async def _deliver(self, client: httpx.AsyncClient, url: str, event: DetectionEvent) -> None:
        """推送單一事件，必要時重試。日誌不輸出 URL，因為其中可能含有 token。"""
        payload = event.model_dump(mode="json")
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await client.post(url, json=payload)
                if response.is_success:
                    return
                reason = f"HTTP {response.status_code}"
                retryable = response.status_code == 429 or response.status_code >= 500
            except httpx.TransportError as error:
                reason, retryable = type(error).__name__, True
            if not retryable or attempt == self._max_attempts:
                logger.warning("Webhook 推送失敗（%s），放棄事件 %s", reason, event.event_id)
                return
            await asyncio.sleep(self._retry_delay * 2 ** (attempt - 1))
