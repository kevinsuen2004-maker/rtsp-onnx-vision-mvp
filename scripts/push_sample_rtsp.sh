#!/usr/bin/env bash
# 將影片循環推流到 MediaMTX，用來模擬 RTSP 攝影機。按 Ctrl+C 結束。
#
# 用法：scripts/push_sample_rtsp.sh [影片檔] [RTSP 網址]
#   未指定影片檔時，推送 FFmpeg 內建的測試圖案。
set -euo pipefail

video="${1:-}"
url="${2:-rtsp://localhost:8554/cam-01}"

if ! command -v ffmpeg >/dev/null; then
  echo "找不到 ffmpeg，請先安裝：https://ffmpeg.org/download.html" >&2
  exit 1
fi

if [[ -z "$video" ]]; then
  input=(-re -f lavfi -i "testsrc2=size=1280x720:rate=25")
  echo "未指定影片檔，改推送測試圖案"
elif [[ -f "$video" ]]; then
  input=(-re -stream_loop -1 -i "$video")
else
  echo "找不到影片檔：$video" >&2
  exit 1
fi

echo "推流至 $url"
# 重新編碼為無 B-frame 的 H.264，並每 2 秒產生關鍵影格，讓讀取端能快速接上
exec ffmpeg -hide_banner -loglevel warning "${input[@]}" \
  -an -c:v libx264 -preset veryfast -tune zerolatency -pix_fmt yuv420p \
  -force_key_frames "expr:gte(t,n_forced*2)" \
  -f rtsp -rtsp_transport tcp "$url"
