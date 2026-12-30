"""將 Ultralytics YOLOv8 的 .pt 權重匯出為本專案使用的 .onnx。

需先安裝 ultralytics（建議使用獨立虛擬環境，因為它依賴的 opencv-python
會與本專案的 opencv-python-headless 衝突）::

    pip install ultralytics onnx
    python scripts/export_onnx.py --weights yolov8n.pt
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRIDE = 32  # YOLOv8 的最大下採樣倍率


def parse_args() -> argparse.Namespace:
    """解析命令列參數。"""
    parser = argparse.ArgumentParser(description="匯出 YOLOv8 ONNX 模型")
    parser.add_argument(
        "--weights", default="yolov8n.pt", help=".pt 路徑；官方權重名稱會自動下載"
    )
    parser.add_argument(
        "--output", type=Path, help="輸出路徑，預設為 models/<權重名稱>.onnx"
    )
    parser.add_argument(
        "--input-size", type=int, nargs=2, metavar=("寬", "高"), default=(640, 640),
        help="需與 config.yaml 的 input_size 相同，且為 32 的倍數",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset 版本")
    args = parser.parse_args()
    if any(size <= 0 or size % STRIDE for size in args.input_size):
        parser.error(f"--input-size 必須是 {STRIDE} 的正整數倍")
    return args


def export(weights: str, output: Path, input_size: tuple[int, int], opset: int) -> Path:
    """匯出模型並移動到指定位置。"""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("缺少 ultralytics，請先執行：pip install ultralytics onnx") from error

    width, height = input_size
    # Ultralytics 的 imgsz 順序為 [高, 寬]，與本專案設定相反
    exported = YOLO(weights).export(
        format="onnx", imgsz=[height, width], opset=opset, dynamic=False, simplify=False
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), output)
    return output


def main() -> None:
    """命令列進入點。"""
    args = parse_args()
    output = args.output or PROJECT_ROOT / "models" / f"{Path(args.weights).stem}.onnx"
    path = export(args.weights, output, tuple(args.input_size), args.opset)
    print(f"已匯出：{path}")
    print("在 .env 設定 MOCK_MODE=false 與 MODEL_PATH 後即可使用。")


if __name__ == "__main__":
    main()
