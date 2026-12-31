# rtsp-onnx-vision-mvp

即時 RTSP 影像串流與 YOLOv8（ONNX Runtime）物件偵測的輕量 MVP。偵測事件帶有經緯度，可直接接上 WebGIS 圖台。

![網頁介面：即時影像、偵測框、ROI 與事件清單](docs/screenshot.jpg)

## 特色

- **低延遲抓幀**：每路串流使用獨立執行緒，新畫面直接覆蓋舊畫面，不累積緩衝。
- **自動重連**：斷線後以 1、2、4 … 最長 30 秒的間隔重試，恢復後重新計算。
- **免模型、免攝影機即可展示**：模擬模式提供動態畫面與對齊的偵測框。
- **CPU / GPU 切換**：改一個環境變數即可使用 CUDA；環境不支援時自動退回 CPU。
- **影片播放控制**：來源為影片檔時，可暫停、拖曳進度條，並顯示目前時間與總長度。
- **上傳影片辨識**：在網頁選一支 MP4，上傳後立即播放並即時辨識，可隨時切回原本的來源。
- **空拍釣客分析**：辨識小人物與釣竿、標出疑似釣客，可切換即時辨識與預先分析播放。
- **與解析度無關的 ROI**：多邊形以 0.0-1.0 的比例座標定義。

## 架構

```mermaid
flowchart LR
    S["RTSP / 影片檔 / mock://"] --> R["RtspReader<br/>最新幀覆蓋"]
    R --> D["Detector<br/>ONNX Runtime"]
    D --> V["Visualizer"]
    D --> E["事件規則<br/>ROI + Cooldown"]
    V --> M["MJPEG"]
    E --> W["WebSocket"]
    E --> H["Webhook"]
```

## 安裝

需要 Python 3.11 以上。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # 可省略，預設即為模擬模式
```

## 執行

```bash
uvicorn src.main:app --reload
```

或使用設定檔中的位址與連接埠：`python -m src.main`。預設為模擬模式，不需模型或攝影機。

啟動後開啟 <http://localhost:8000>，即可看到即時影像、偵測框與事件清單。互動式 API 文件位於 <http://localhost:8000/docs>。

## 以 RTSP 串流測試

需要 Docker 與 FFmpeg。Windows 請在 Git Bash 或 WSL 中執行 `.sh` 腳本。

1. 啟動 MediaMTX（本機 RTSP 伺服器）：

   ```bash
   docker compose up -d
   ```

2. 推送測試影像並保持執行。不指定影片時會推送測試圖案：

   ```bash
   ./scripts/push_sample_rtsp.sh samples/demo.mp4
   ```

3. 在 `.env` 設定 `CAM_01_URL=rtsp://localhost:8554/cam-01`，再重新啟動服務。

中斷推流腳本後，網頁會顯示重新連線中；重新推流即會自動恢復。

## API

| 方法 | 路徑 | 說明 |
| --- | --- | --- |
| GET | `/` | 網頁介面 |
| GET | `/api/health` | 服務狀態；有啟用中的串流未連線時為 `degraded` |
| GET | `/api/streams` | 串流清單、狀態、FPS、座標與 ROI |
| PUT | `/api/streams/{stream_id}/mode` | 切換釣客分析模式，內容為 `{"mode": "live"}` 或 `{"mode": "replay"}` |
| PUT | `/api/streams/{stream_id}/playback` | 控制影片檔播放，內容為 `{"paused": true}`、`{"position_seconds": 12.5}` 或兩者；其他來源回傳 409 |
| PUT | `/api/streams/{stream_id}/upload?name=clip.mp4` | 上傳 MP4 並立即改播；請求內容即為影片檔，不使用 multipart |
| PUT | `/api/streams/{stream_id}/source` | 切換影片來源，內容為 `{"source": "default"}` 或 `{"source": "upload"}` |
| POST / DELETE | `/api/streams/{stream_id}/analysis` | 開始或取消上傳影片的預先分析，進度見 `/api/streams` 的 `source.analysis` |
| GET | `/api/streams/{stream_id}/mjpeg` | 標註後的即時影像 |
| GET | `/api/events?limit=50` | 最近事件，由新到舊，`limit` 上限 1000 |
| WS | `/ws/events` | 即時事件與每秒 FPS 統計 |

WebSocket 訊息以 `type` 區分：

```json
{"type": "stats", "data": {"streams": [{"stream_id": "cam-01", "status": "connected", "fps": 25.0, "capture_fps": 25.0}]}}
```

```json
{
  "type": "event",
  "data": {
    "event_id": "9b9f04a7cbff455aa8267a0a29a75eb1",
    "stream_id": "cam-01",
    "timestamp": "2026-12-30T08:12:21.590084Z",
    "label": "truck",
    "confidence": 0.9174,
    "bbox": [748, 460, 1055, 619],
    "in_roi": true,
    "zone": "crossing",
    "location": {"lat": 25.0339, "lng": 121.5645, "is_demo": true},
    "source_name": null
  }
}
```

`location.is_demo` 為 `true` 時代表示範座標，並非實際拍攝位置，WebGIS 端請勿當成真實位置。設定檔的 `location` 換成實際座標後，請移除 `is_demo`。

`source_name` 為上傳影片的檔名；事件來自設定檔中的來源時為 `null`。

`bbox` 為辨識畫面的像素座標 `[x1, y1, x2, y2]`，`timestamp` 為 UTC。Webhook 以 POST 傳送 `data` 的內容。

### 事件規則

- 有設定 ROI 的串流：物件中心點位於 ROI 內（含邊界）才產生事件。
- 未設定 ROI 的串流：監看整個畫面，事件的 `in_roi` 為 `false`、`zone` 為 `null`。
- 同一串流、同一區域、同一類別在 `cooldown_seconds` 內只產生一次事件；物件持續停留時，每次冷卻結束會再次通知。
- Webhook 遇到連線錯誤、429 或 5xx 時最多嘗試 3 次，因此接收端請以 `event_id` 去除重複。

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

影片檔會在畫面下方顯示播放鍵與進度條，也可點擊畫面暫停，或在進度條上以左右方向鍵跳轉 5 秒。播放由伺服器控制，因此所有觀看者共用同一進度；暫停期間不會產生事件。RTSP 與模擬畫面沒有總長度，不顯示進度條。

`mock_mode` 只決定**偵測**是否為模擬，**畫面**來源由 `url` 決定。因此可以用真實 RTSP 搭配模擬偵測，先驗證串流；此時偵測框不會對應畫面內容。

### 上傳影片

按網頁上的「上傳影片」選擇一支 MP4，完成後會立即播放並即時辨識，事件會附上檔名。左上方的來源選單可切回原本的來源。

- 每路串流只保留一支，存放在執行服務的電腦上的 `uploads/`；上傳新的會刪除舊的，重新啟動後仍可從選單選取。
- 所有觀看者共用同一來源，切換時會一起改變，並從頭播放。
- 釣客分析串流會先即時辨識上傳影片。按「開始預先分析」可在背景分析整支影片，網頁會顯示進度並可取消；完成後自動切換為「預先分析」。
- 分析期間所有串流暫停即時辨識，避免互搶 CPU，影片仍可播放。所需時間大致與片長成正比，只用 CPU 時約等於或長於片長。
- 分析檔與該支影片綁在一起，重新啟動後仍可使用，影片被取代時一併刪除。更換模型或規則後，請重新上傳再分析。
- 上傳影片的拍攝地點未知，座標一律標為示範座標。
- 長邊超過 `upload_max_side` 的影片會先縮小再辨識；單檔上限為 `uploads.max_size_mb`。
- `mock_mode: true` 時不開放上傳，因為模擬偵測框與影片內容無關。

### 使用真實模型

1. 匯出 ONNX 模型。`ultralytics` 依賴的 `opencv-python` 會與本專案的 headless 版衝突，請使用獨立虛擬環境：

   ```bash
   python -m venv .venv-export
   source .venv-export/bin/activate
   pip install ultralytics onnx
   python scripts/export_onnx.py --weights yolov8n.pt
   ```

   模型會輸出至 `models/yolov8n.onnx`。
2. 在 `.env` 設定 `MOCK_MODE=false`。
3. `input_size` 為 `[寬, 高]`，必須與匯出時的 `--input-size` 一致，不符時啟動會直接報錯。

類別名稱會自動讀取模型內的 metadata，沒有時採用 COCO 80 類。

### 使用 GPU

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```

接著設定 `ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`。CUDA 與 cuDNN 版本需符合 [ONNX Runtime 相容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)。

## 空拍釣客分析

[`configs/pier.yaml`](configs/pier.yaml) 用於由上往下的碼頭空拍影片：黃框為人物、藍線為釣竿、紅框為疑似釣客。只有疑似釣客會產生事件，結果需人工核對。

| 模式 | 做法 | 適用 |
| --- | --- | --- |
| `live` 即時辨識 | 背景每秒偵測一次人物、每兩次檢查一次釣竿（CPU 較慢時自動拉長），其餘畫面以光流追蹤 | 影片、RTSP |
| `replay` 預先分析 | 先分析整支影片並存檔，播放時不需推論，畫面會標示 `PRE-ANALYZED` | 只限影片檔 |

準備步驟（模型、影片與分析檔都不會進入版本控制）：

1. 在匯出用的虛擬環境，將人物與釣竿權重轉成 ONNX：

   ```bash
   python scripts/export_onnx.py --weights person.pt --output models/pier-person.onnx --input-size 1920 992
   python scripts/export_onnx.py --weights rod.pt --output models/pier-rod.onnx --input-size 640 640
   ```

   模型類別名稱需為 `person` 與 `fishing_rod`，輸出需為 YOLOv8 格式 `(1, 4 + 類別數, 候選框數)`。
2. 將影片放在 `samples/pier.mp4`。
3. 在 `.env` 設定 `VISION_CONFIG=configs/pier.yaml`。
4. 若要使用預先分析，先執行一次；更換影片、模型或規則後需重新執行：

   ```bash
   python scripts/analyze_video.py
   ```
5. 啟動服務。分析檔存在時，網頁左上方會出現「即時辨識／預先分析」選單；以 `PIER_MODE=replay` 可設定啟動時的模式。

判斷規則：人與釣竿距離在 `pair_distance_px` 內，且兩者都在水邊 `water_near_px` 內，且最近 3 次釣竿檢查中至少 2 次符合，才標為疑似釣客。人離開釣竿 1.5 秒，或連續 3 次檢查都沒有釣竿時取消。水面依顏色判斷，不同水色或光線可能需要調整。模型在訓練影片以外的場景，準確度可能明顯下降。

## 場景更新與重新訓練

無人機的場景常改變，新場景出現漏框時，可以在網頁上走完整個循環。按右上角的「重新訓練」會看到五個步驟：

1. **找出漏框**：上傳新場景的影片，用即時辨識或預先分析播放，看到漏框或誤框時按「標記這個畫面」。
2. **修正標註**：系統再自動挑約 25 張畫面，並用目前的模型先畫好框，在網頁上修正即可，會自動儲存。
3. **到 Colab 訓練**：下載訓練包，在 [notebook](training/train_colab.ipynb) 選 L4 GPU 後「全部執行」並上傳。
4. **匯入新模型**：選擇 Colab 下載的結果 zip，不用解壓縮。
5. **驗證並啟用**：用驗證畫面實測，看清楚是模型沒找到，還是被信心門檻、水面或大小規則濾掉；啟用立即生效，可隨時換回。

- 每支影片是一個場景，標註會一直累積。訓練包一律包含所有場景和目前的模型，避免學會新場景卻忘記舊場景。
- 影片前 70% 用於訓練、最後 22% 用於驗證。手動標記的畫面一律用於訓練，前後 2 秒內的驗證畫面會停用，成績才不會虛高。
- 匯入的模型放在 `models/versions/`，不會覆寫 `models/` 中原本的模型。
- 準備標註和實測期間會暫停即時辨識。切換模型後，預先分析檔需要重新產生；範例影片請重新執行 `scripts/analyze_video.py`。
- 第一次使用前，請先在第 4 步匯入上一次的 Colab 結果，或將舊模型的 `.pt` 放在 `weights/`，否則無法產生訓練包。
- 標註、權重和模型都只存在本機（`labeling/`、`weights/`、`models/`），不會進入版本控制。

相關 API：`GET /api/training` 與其下的 `flags`、`prepare`、`scenes`、`package`、`import`、`check`、`active`，格式見 `/docs`。

## 專案結構

```text
configs/config.yaml          伺服器、模型、串流與事件設定
configs/pier.yaml            空拍碼頭釣客分析設定
src/config.py                設定載入與驗證
src/capture/rtsp_reader.py   背景抓幀、重連、影片循環
src/capture/synthetic.py     模擬場景
src/inference/detector.py    ONNX 推論與模擬偵測
src/inference/labels.py      COCO 類別名稱
src/inference/visualizer.py  偵測框、ROI 與 FPS 繪製
src/angler/detector.py       人物與釣竿偵測、大小與水面過濾
src/angler/tracker.py        光流追蹤與人竿配對
src/angler/live.py           背景偵測的即時模式
src/angler/replay.py         預先分析的產生與讀取
src/training/scenes.py       標註場景與訓練包內容
src/training/models.py       模型版本的匯入、切換與退回
src/training/check.py        以驗證畫面實測並說明漏框原因
src/training/service.py      重訓流程與背景工作
src/events/rules.py          ROI 判斷、冷卻與事件格式
src/events/store.py          事件 Ring Buffer
src/events/notifier.py       Webhook 推送
src/api/routes.py            REST、MJPEG 與首頁
src/api/ws.py                WebSocket 廣播
src/uploads.py               上傳影片的存放與檢查
src/analysis_job.py          上傳影片的背景預先分析
src/pipeline.py              串接各模組的處理執行緒
src/main.py                  FastAPI 進入點與生命週期
web/index.html               網頁介面（免打包）
web/retrain.html             重訓流程頁面
scripts/export_onnx.py       YOLOv8 .pt 轉 .onnx
scripts/analyze_video.py     預先分析影片
scripts/push_sample_rtsp.sh  FFmpeg 循環推流
docker-compose.yml           MediaMTX 測試伺服器
tests/                       單元測試
```

## 測試

```bash
pytest
```

測試不需要模型檔、攝影機或網路。

## 範圍限制

本 MVP 不含資料庫、帳號權限、上傳歷史、錄影回放與跨畫面的身分識別。服務沒有身分驗證，請勿直接暴露於公開網路。

## 重新訓練模型

影片標註、Google Colab 訓練與換上新模型的步驟，見 [`training/README.md`](training/README.md)。

## 授權注意

Ultralytics YOLOv8 的程式碼與預訓練權重採 AGPL-3.0 或商業授權。用於閉源的商業交付前，請先確認[授權條款](https://www.ultralytics.com/license)。
