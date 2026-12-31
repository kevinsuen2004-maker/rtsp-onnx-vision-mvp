"""FastAPI 進入點：``uvicorn src.main:app --reload`` 或 ``python -m src.main``。"""

from __future__ import annotations

import asyncio
import logging
import signal
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from types import FrameType

import uvicorn
from fastapi import FastAPI

from src.api import routes, training, ws
from src.config import AppConfig, load_config
from src.pipeline import Pipeline

logger = logging.getLogger(__name__)


def _setup_logging(level: str) -> None:
    """設定應用程式日誌。"""
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("src").setLevel(level.upper())
    # httpx 的 INFO 日誌會輸出完整 URL，可能洩漏 Webhook token
    logging.getLogger("httpx").setLevel(logging.WARNING)


@contextmanager
def _notify_on_exit_signal(callback: Callable[[], None]) -> Iterator[None]:
    """收到結束訊號時先執行 callback，再交給伺服器原本的處理器。

    Uvicorn 會等所有連線結束後才執行 lifespan 的關閉流程，但 MJPEG 回應不會自行
    結束，因此必須在收到訊號的當下就主動關閉，否則 Ctrl+C 會卡住。
    """
    if threading.current_thread() is not threading.main_thread():
        yield  # 只有主執行緒能設定訊號處理器（例如測試環境）
        return

    loop = asyncio.get_running_loop()
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def handle(signum: int, frame: FrameType | None) -> None:
        loop.call_soon_threadsafe(callback)
        original = previous[signal.Signals(signum)]
        if callable(original):
            original(signum, frame)

    replaced = [sig for sig, original in previous.items() if callable(original)]
    for sig in replaced:
        signal.signal(sig, handle)
    try:
        yield
    finally:
        for sig in replaced:
            signal.signal(sig, previous[sig])


def create_app(config: AppConfig | None = None) -> FastAPI:
    """建立應用程式；未提供設定時於啟動階段載入設定檔。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = config or load_config()
        _setup_logging(settings.server.log_level)
        pipeline = Pipeline(settings)
        app.state.pipeline = pipeline
        try:
            pipeline.start()
            logger.info("服務已啟動，共 %d 路串流", len(pipeline.workers))
            with _notify_on_exit_signal(pipeline.close_connections):
                yield
        finally:
            await pipeline.stop()
            logger.info("所有背景執行緒已結束")

    app = FastAPI(title="RTSP ONNX Vision MVP", version="0.1.0", lifespan=lifespan)
    app.include_router(routes.router)
    app.include_router(training.router)
    app.include_router(ws.router)
    return app


app = create_app()


def main() -> None:
    """使用設定檔中的位址啟動伺服器。"""
    config = load_config()
    uvicorn.run(
        create_app(config),
        host=config.server.host,
        port=config.server.port,
        log_level=config.server.log_level,
    )


if __name__ == "__main__":
    main()
