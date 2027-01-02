# 重新訓練模型

本機只負責標註和展示，訓練交給 Google Colab 的 GPU。這套流程不限於碼頭釣客，換資料和類別名稱就能訓練其他用途的模型。

```text
影片 ─ make_label_tool.py ─▶ 標註工具（HTML）─ 人工修正 ─▶ 訓練包（zip）
                                                              │
MVP 的 models/ ◀─ 結果（zip）◀─ train_colab.ipynb（Colab GPU）◀┘
```

影片、標註工具、訓練包和模型都含有畫面或權重，請勿放進公開的 repo。`.gitignore` 已排除 `labeling/` 與 `*-dataset.zip` 等檔案。

## 1. 產生標註工具

使用 MVP 原本的虛擬環境，不需另外安裝套件：

```powershell
.\.venv\Scripts\python.exe scripts\make_label_tool.py --video samples\pier.mp4
```

程式會依時間間隔挑選約 25 張畫面，用 `configs/pier.yaml` 的現有模型產生初步的框，輸出 `labeling\pier.html`。

| 參數 | 用途 |
| --- | --- |
| `--every 0.5` | 每 0.5 秒取一張，短片可用來增加張數 |
| `--classes oil` | 新用途：指定類別名稱，不使用現有模型，從空白開始標 |
| `--config` | 改用其他設定檔中的模型 |
| `--max-side` | 畫面長邊上限，預設 1188，需與 MVP 辨識時的大小相同 |

影片前 70% 用於訓練，最後 22% 用於驗證，中間 8% 不取，避免相鄰的相似畫面同時出現在兩邊。

## 2. 修正標註

用 Chrome 或 Edge 開啟 HTML，修正每張畫面後按 Enter，最後按「匯出訓練包」。進度會自動存在瀏覽器；換電腦時，可用「載入先前的訓練包」接續。

- **實線框**會用來訓練，**虛線框**是模型不確定的，點一下才會採用。
- 人物框住身體與頭，不含影子和釣竿。釣竿框住看得見的竿身。
- 燈罩、保冰箱、車輛、石塊等**不要框**。沒有框的東西就是「這不是人」的教材。
- 看得到的人和釣竿都要框，漏框會讓模型學到錯的答案。

## 3. 在 Colab 訓練

1. 開啟 [Colab](https://colab.research.google.com/)，選「上傳」，選取 `training/train_colab.ipynb`。
2. 「執行階段」→「變更執行階段類型」→ **L4 GPU**。
3. 「執行階段」→「全部執行」，依提示連接雲端硬碟，並上傳訓練包和舊模型（`*-weights.zip`）。
4. 完成後會下載 `<用途>-result-<時間>.zip`，同時存一份在雲端硬碟。

斷線時重新連線並再按一次「全部執行」，會接續上次的進度。之後加入新影片時，將 notebook 的 `UPLOAD_NEW` 改成 `True`，只需上傳新的訓練包。

## 4. 換上新模型

將結果 zip 解壓到專案根目錄，再重新啟動服務。只有比舊模型好的 ONNX 會放在 `models/`，其餘在 `candidates/`，不會影響現有模型。換模型後，請重新執行 `scripts/analyze_video.py` 更新預先分析檔。

zip 內的 `weights/` 是下次重訓的舊模型：將這個資料夾壓縮成 `pier-weights.zip` 上傳即可。

## 其他用途

修改 notebook 第 1 節的 `PROJECT` 與 `MODELS`，並讓 `output`、`input_size` 與 MVP 設定檔一致。沒有上傳舊模型時，會從官方的 `yolo26n.pt` 開始訓練。

## 成績能代表什麼

驗證畫面和訓練畫面來自同一支影片時，成績只代表「同一個場景的後半段」，無法說明新場景的表現。要評估實際使用效果，請準備一支完全沒有用於訓練的影片。
