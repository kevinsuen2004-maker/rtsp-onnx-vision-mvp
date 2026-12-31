"""從影片挑出畫面，以現有模型產生初步的框，輸出單一網頁檔的標註修正工具。

輸出的 HTML 內含畫面，以瀏覽器開啟即可修正並匯出訓練包，不需安裝其他軟體::

    python scripts/make_label_tool.py --video samples/pier.mp4

沒有現成模型的新用途，指定類別名稱即可從空白開始標註::

    python scripts/make_label_tool.py --video samples/sea.mp4 --classes oil
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT, load_config  # noqa: E402
from src.training.models import ModelRegistry  # noqa: E402
from src.training.proposals import (  # noqa: E402, F401
    DISPLAY_NAMES, Finder, Found, build_finder, dataset_name, pick_times, read_frames, tile_origins,
)

TEMPLATE = PROJECT_ROOT / "training" / "label_template.html"


def build_page(
    name: str, source: str, classes: list[str],
    frames: list[tuple[float, str, np.ndarray]], find: Finder | None,
) -> str:
    """將畫面與初步的框嵌入標註工具網頁。"""
    digest = hashlib.sha256()
    items = []
    for time, split, image in frames:
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        assert ok
        digest.update(jpeg.tobytes())
        boxes = [
            {"c": c, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "pending": not sure}
            for (c, _, x1, y1, x2, y2), sure in (find(image) if find else [])
        ]
        items.append({
            "file": f"{name}_{time:07.2f}".replace(".", "-"), "time": time, "split": split,
            "width": image.shape[1], "height": image.shape[0], "boxes": boxes,
            "jpeg": base64.b64encode(jpeg.tobytes()).decode(),
        })
        print(f"\r處理畫面 {len(items)}/{len(frames)}", end="", flush=True)
    print()
    data = {
        "id": f"{name}-{digest.hexdigest()[:12]}", "name": name, "source": source,
        "classes": classes, "labels": [DISPLAY_NAMES.get(c, c) for c in classes], "frames": items,
    }
    # "<" 以跳脫字元寫入，內容不會提早結束 script 標籤
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)


def main() -> None:
    """命令列進入點。"""
    parser = argparse.ArgumentParser(description="產生標註修正工具")
    parser.add_argument("--video", type=Path, required=True, help="影片路徑")
    parser.add_argument("--config", default="configs/pier.yaml", help="提供現有模型的設定檔")
    parser.add_argument("--classes", nargs="+", help="新用途的類別名稱；指定後不使用現有模型")
    parser.add_argument("--every", type=float, help="每隔幾秒取一張，預設約取 25 張")
    parser.add_argument("--max-side", type=int, default=1188,
                        help="畫面長邊上限，需與 MVP 辨識時的大小相同")
    parser.add_argument("--output", type=Path, help="預設為 labeling/<影片名稱>.html")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"找不到影片：{args.video}")
    if args.every is not None and args.every <= 0:
        parser.error("--every 必須大於 0")

    find: Finder | None = None
    if args.classes:
        classes = list(args.classes)
    else:
        config = load_config(args.config)
        config = ModelRegistry(config).apply()
        classes = list(config.model.target_classes)
        if config.angler:
            classes += config.angler.rod_model.target_classes
        if not classes:
            parser.error("設定檔沒有 target_classes，請以 --classes 指定類別")
        find = build_finder(config, classes)

    name = dataset_name(args.video)
    try:
        frames = read_frames(args.video, args.every, args.max_side)
    except ValueError as error:
        parser.error(str(error))
    output = args.output or PROJECT_ROOT / "labeling" / f"{name}.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_page(name, args.video.name, classes, frames, find), encoding="utf-8")
    counts = [sum(split == kind for _, split, _ in frames) for kind in ("train", "val")]
    print(f"已產生：{output}（訓練 {counts[0]} 張、驗證 {counts[1]} 張）")
    print("以瀏覽器開啟這個檔案即可開始修正。")


if __name__ == "__main__":
    main()
