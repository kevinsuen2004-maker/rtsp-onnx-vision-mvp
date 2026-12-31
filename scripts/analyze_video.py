"""預先分析影片，供網頁以原始速度播放辨識結果。

使用 ``VISION_CONFIG`` 指定的設定檔，也可以用 ``--config`` 指定::

    python scripts/analyze_video.py --config configs/pier.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.angler import AnglerDetector, save_analysis  # noqa: E402
from src.angler.replay import analyze_video  # noqa: E402
from src.config import load_config  # noqa: E402
from src.inference import Detector  # noqa: E402
from src.training.models import ModelRegistry  # noqa: E402


def main() -> None:
    """命令列進入點。"""
    parser = argparse.ArgumentParser(description="預先分析釣客影片")
    parser.add_argument("--config", help="設定檔路徑，預設依 VISION_CONFIG")
    parser.add_argument("--stream", help="串流 id；只有一路釣客分析串流時可省略")
    args = parser.parse_args()

    config = load_config(args.config)
    registry = ModelRegistry(config)
    config = registry.apply()  # 使用網頁上目前啟用的模型版本
    candidates = [s for s in config.streams if s.angler and args.stream in (None, s.id)]
    if config.angler is None or len(candidates) != 1:
        parser.error("找不到唯一的釣客分析串流，請確認設定檔或以 --stream 指定")
    stream = candidates[0]
    assert stream.angler is not None
    if stream.source_type != "file" or stream.angler.analysis_path is None:
        parser.error(f"串流 {stream.id} 需使用影片檔，並設定 analysis_path")
    video = Path(stream.source)
    if not video.is_file():
        parser.error(f"找不到影片：{video}")

    detector = AnglerDetector(
        Detector(config.model), Detector(config.angler.rod_model), config.angler
    )

    def show(done: int, total: int) -> None:
        print(f"\r分析中 {100 * done // max(total, 1)}%", end="", flush=True)

    started = time.perf_counter()
    analysis = analyze_video(video, detector, config.angler, show, model_id=registry.active)
    save_analysis(analysis, stream.angler.analysis_path)
    print(f"\r完成：{len(analysis.frames)} 格，耗時 {time.perf_counter() - started:.1f} 秒")
    print(f"已儲存：{stream.angler.analysis_path}")


if __name__ == "__main__":
    main()
