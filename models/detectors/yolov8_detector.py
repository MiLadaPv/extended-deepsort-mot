"""YOLOv8 person detector (Ultralytics)."""

from __future__ import annotations

from typing import List

import numpy as np

from models.base import BaseDetector, BBoxDetection
from models.registry import _register_detector


@_register_detector("yolov8n")
@_register_detector("yolov8s")
class YOLOv8Detector(BaseDetector):
  """Ultralytics YOLOv8 — https://github.com/ultralytics/ultralytics"""

  _WEIGHTS = {"yolov8n": "yolov8n.pt", "yolov8s": "yolov8s.pt"}

  def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.25,
               device: str = "cuda"):
    from ultralytics import YOLO
    key = model_name.replace(".pt", "")
    weights = self._WEIGHTS.get(key, model_name)
    self.model = YOLO(weights)
    self.conf = conf
    self.device = device
    self.name = model_name.replace(".pt", "")

  def detect(self, image: np.ndarray) -> List[BBoxDetection]:
    results = self.model.predict(
        image, conf=self.conf, classes=[0], verbose=False, device=self.device)
    detections: List[BBoxDetection] = []
    if not results:
      return detections
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
      return detections
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    for (x1, y1, x2, y2), c in zip(xyxy, confs):
      tlwh = np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float64)
      detections.append(BBoxDetection(tlwh=tlwh, confidence=float(c)))
    return detections
