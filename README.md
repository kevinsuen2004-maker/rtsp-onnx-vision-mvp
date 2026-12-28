# rtsp-onnx-vision-mvp

即時 RTSP 影像串流與 YOLOv8（ONNX Runtime）物件偵測的輕量 MVP。偵測事件帶有經緯度，可直接接上 WebGIS 圖台。

> **開發進度**：專案分三批完成，目前為第 1 批。
>
> - [x] 第 1 批：專案設定、影像擷取（`src/capture`）、推論與繪圖（`src/inference`）
> - [ ] 第 2 批：事件規則、Webhook、API 與 WebSocket、應用程式進入點
> - [ ] 第 3 批：網頁介面、模型匯出與推流腳本、Docker Compose、單元測試

## 特色

- **低延遲抓幀**：每路串流使用獨立執行緒，新畫面直接覆蓋舊畫面，不累積緩衝。
- **自動重連**：斷線後以 1、2、4 … 最長 30 秒的間隔重試，恢復後重新計算。
- **免模型、免攝影機即可展示**：模擬模式提供動態畫面與對齊的偵測框。
- **CPU / GPU 切換**：改一個環境變數即可使用 CUDA；環境不支援時自動退回 CPU。
- **與解析度無關的 ROI**：多邊形以 0.0-1.0 的比例座標定義。

## 架構

```mermaid
flowchart LR
    S["RTSP / 影片檔 / mock://"] --> R["RtspReader<br/>最新幀覆蓋"]
    R --> D["Detector<br/>ONNX Runtime"]
    D --> V["Visualizer"]
    D -.-> E["事件規則<br/>ROI + Cooldown"]
    V -.-> M["MJPEG"]
    E -.-> W["WebSocket"]
    E -.-> H["Webhook"]
```

虛線部分於第 2 批完成。

## 安裝

需要 Python 3.11 以上。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # 可省略，預設即為模擬模式
```

## 試跑第 1 批

以下指令擷取一張模擬畫面、執行偵測並存成 `preview.jpg`：

```bash
python - <<'PY'
import cv2
from src.capture import RtspReader
from src.config import load_config
from src.inference import Detector, annotate

config = load_config()
stream = config.streams[0]
detector = Detector(config.model)
reader = RtspReader(stream)
reader.start()
frame = reader.wait_next(timeout=10)
reader.stop()
if frame is None:
    raise SystemExit("10 秒內沒有收到畫面")
detections = detector.detect(frame.image, frame.timestamp)
cv2.imwrite("preview.jpg", annotate(frame.image, detections, stream.roi_polygons))
print(*detections, sep="\n")
PY
```

## 設定

主要設定位於 [`configs/config.yaml`](configs/config.yaml)，其中的 `${VAR:-預設值}` 會由系統環境變數或 `.env` 取代。攝影機帳密請放在 `.env`，不要寫進 YAML。

| 環境變數 | 預設值 | 說明 |
| --- | --- | --- |
| `VISION_CONFIG` | `configs/config.yaml` | 設定檔路徑 |
| `SERVER_HOST` / `SERVER_PORT` | `127.0.0.1` / `8000` | 服務位址 |
| `LOG_LEVEL` | `info` | 日誌等級 |
| `MOCK_MODE` | `true` | 使用模擬偵測，不載入模型 |
| `MODEL_PATH` | `models/yolov8n.onnx` | ONNX 模型路徑 |
| `ORT_PROVIDERS` | `CPUExecutionProvider` | 逗號分隔，依優先順序排列 |
| `CAM_01_URL` | `mock://demo` | 第一路影像來源 |
| `CAM_02_URL` | `rtsp://localhost:8554/cam-02` | 第二路影像來源（預設停用） |
| `WEBHOOK_URL` | 空 | 留空則不推送 |

### 影像來源

`streams[].url` 支援三種寫法：

| 寫法 | 用途 |
| --- | --- |
| `mock://demo` | 內建動態模擬畫面 |
| `rtsp://user:pass@host:554/path` | 真實攝影機；帳密中的特殊字元需 URL 編碼 |
| `samples/demo.mp4` | 本地影片，自動循環播放 |

`mock_mode` 只決定**偵測**是否為模擬，**畫面**來源由 `url` 決定。因此可以用真實 RTSP 搭配模擬偵測，先驗證串流；此時偵測框不會對應畫面內容。

### 使用真實模型

1. 將 YOLOv8 的 ONNX 檔放到 `models/yolov8n.onnx`（匯出腳本於第 3 批提供）。
2. 在 `.env` 設定 `MOCK_MODE=false`。
3. `input_size` 為 `[寬, 高]`，必須與匯出尺寸一致，不符時啟動會直接報錯。

類別名稱會自動讀取模型內的 metadata，沒有時採用 COCO 80 類。

### 使用 GPU

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```

接著設定 `ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`。CUDA 與 cuDNN 版本需符合 [ONNX Runtime 相容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)。

## 專案結構

```text
configs/config.yaml          伺服器、模型、串流與事件設定
src/config.py                設定載入與驗證
src/capture/rtsp_reader.py   背景抓幀、重連、影片循環
src/capture/synthetic.py     模擬場景
src/inference/detector.py    ONNX 推論與模擬偵測
src/inference/labels.py      COCO 類別名稱
src/inference/visualizer.py  偵測框、ROI 與 FPS 繪製
```

## 範圍限制

本 MVP 不含資料庫、帳號權限、錄影回放與物件追蹤。服務沒有身分驗證，請勿直接暴露於公開網路。

## 授權注意

Ultralytics YOLOv8 的程式碼與預訓練權重採 AGPL-3.0 或商業授權。用於閉源的商業交付前，請先確認[授權條款](https://www.ultralytics.com/license)。
