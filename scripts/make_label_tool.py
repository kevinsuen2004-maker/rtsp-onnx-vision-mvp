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
import re
import sys
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT, AppConfig, ModelConfig, load_config  # noqa: E402
from src.inference import Detector  # noqa: E402
from src.inference.detector import nms  # noqa: E402

TEMPLATE = PROJECT_ROOT / "training" / "label_template.html"
DISPLAY_NAMES = {"person": "人物", "fishing_rod": "釣竿"}
TRAIN_UNTIL = 0.70  # 影片前 70% 供訓練
VAL_FROM = 0.78     # 最後 22% 供驗證；中間留空，避免相鄰的相似畫面分屬兩邊
MAYBE_CONF = 0.12   # 介於此值與正式門檻之間的框顯示為虛線，由人決定

# 一個框：(類別索引, 信心, x1, y1, x2, y2)
Found = tuple[int, float, float, float, float, float]
Finder = Callable[[np.ndarray], list[tuple[Found, bool]]]


def pick_times(duration: float, every: float) -> list[tuple[float, str]]:
    """依固定間隔挑選時間點，並標明屬於訓練或驗證；跳過中間的緩衝段。"""
    result: list[tuple[float, str]] = []
    time = 0.0
    while time < duration * TRAIN_UNTIL:
        result.append((round(time, 2), "train"))
        time += every
    time = duration * VAL_FROM
    while time < duration - 0.05:
        result.append((round(time, 2), "val"))
        time += every
    return result


def tile_origins(width: int, height: int, size: int) -> list[tuple[int, int]]:
    """以約三成重疊的方形區塊涵蓋整張畫面。"""
    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        count = -(-(length - size) // max(1, int(size * 0.7))) + 1
        return [round(i * (length - size) / (count - 1)) for i in range(count)]

    return [(x, y) for y in starts(height) for x in starts(width)]


def build_finder(config: AppConfig, classes: list[str]) -> Finder:
    """以設定檔中的模型產生初步的框；釣竿等小物件以區塊方式檢查整張畫面。"""
    jobs: list[tuple[Detector, ModelConfig, float, int | None]] = []
    sure = config.angler.new_person_conf if config.angler else config.model.conf_threshold
    jobs.append((_low_conf_detector(config.model), config.model, sure, None))
    if config.angler:
        rod = config.angler.rod_model
        jobs.append((_low_conf_detector(rod), rod, rod.conf_threshold, config.angler.tile_size))

    def find(image: np.ndarray) -> list[tuple[Found, bool]]:
        height, width = image.shape[:2]
        result: list[tuple[Found, bool]] = []
        for detector, model, threshold, tile in jobs:
            found: list[Found] = []
            origins = tile_origins(width, height, tile) if tile else [(0, 0)]
            for left, top in origins:
                part = image[top:top + tile, left:left + tile] if tile else image
                for item in detector.detect(part):
                    if item.label in classes:
                        x1, y1, x2, y2 = item.bbox
                        found.append((classes.index(item.label), item.confidence,
                                      x1 + left, y1 + top, x2 + left, y2 + top))
            result += [(box, box[1] >= threshold) for box in _merge(found, model.iou_threshold)]
        return result

    return find


def _low_conf_detector(model: ModelConfig) -> Detector:
    return Detector(model.model_copy(update={"conf_threshold": MAYBE_CONF}))


def _merge(found: list[Found], iou: float) -> list[Found]:
    """去除重複的框；被大框包住大部分的小框（區塊邊緣切出的殘框）也一併移除。"""
    if not found:
        return []
    boxes = np.array([item[2:] for item in found], np.float32)
    kept: list[Found] = []
    for index in nms(boxes, np.array([item[1] for item in found], np.float32), iou):
        box = found[index]
        if all(_contained(box, other) < 0.6 for other in kept):
            kept.append(box)
    return kept


def _contained(a: Found, b: Found) -> float:
    width = min(a[4], b[4]) - max(a[2], b[2])
    height = min(a[5], b[5]) - max(a[3], b[3])
    smaller = min((a[4] - a[2]) * (a[5] - a[3]), (b[4] - b[2]) * (b[5] - b[3]))
    return max(0.0, width) * max(0.0, height) / max(1.0, smaller)


def read_frames(
    video: Path, every: float | None, max_side: int
) -> list[tuple[float, str, np.ndarray]]:
    """讀取挑選的畫面，並縮到與 MVP 相同的大小。"""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if not capture.isOpened() or fps <= 0 or total <= 0:
        raise SystemExit(f"無法讀取影片：{video}")
    duration = total / fps
    times = pick_times(duration, every or max(0.5, duration / 27))
    wanted = {int(time * fps): (time, split) for time, split in times}
    frames: list[tuple[float, str, np.ndarray]] = []
    for index in range(int(total)):  # 依序讀取，避免部分編碼格式跳轉不準
        if not capture.grab():
            break
        if index in wanted:
            ok, image = capture.retrieve()
            if ok:
                frames.append((*wanted[index], _limit(image, max_side)))
    capture.release()
    return frames


def _limit(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    if max(height, width) <= max_side:
        return image
    scale = max_side / max(height, width)
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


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


def dataset_name(video: Path) -> str:
    """以檔名產生只含英數字的名稱；中文檔名補上短碼以免重複。"""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", video.stem).strip("-")
    if slug != video.stem:
        code = hashlib.sha256(video.stem.encode()).hexdigest()[:4]
        slug = f"{slug or 'video'}-{code}"
    return slug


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
        classes = list(config.model.target_classes)
        if config.angler:
            classes += config.angler.rod_model.target_classes
        if not classes:
            parser.error("設定檔沒有 target_classes，請以 --classes 指定類別")
        find = build_finder(config, classes)

    name = dataset_name(args.video)
    frames = read_frames(args.video, args.every, args.max_side)
    output = args.output or PROJECT_ROOT / "labeling" / f"{name}.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_page(name, args.video.name, classes, frames, find), encoding="utf-8")
    counts = [sum(split == kind for _, split, _ in frames) for kind in ("train", "val")]
    print(f"已產生：{output}（訓練 {counts[0]} 張、驗證 {counts[1]} 張）")
    print("以瀏覽器開啟這個檔案即可開始修正。")


if __name__ == "__main__":
    main()
