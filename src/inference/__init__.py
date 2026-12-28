"""物件偵測與繪圖模組。"""

from src.inference.detector import Detection, Detector
from src.inference.visualizer import annotate

__all__ = ["Detection", "Detector", "annotate"]
