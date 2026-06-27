"""YOLOv8 instance segmentation for person masks."""

from __future__ import annotations

from typing import List

import numpy as np

from models.base import BaseDetector, BBoxDetection
from models.registry import _register_segmenter


@_register_segmenter("yolov8n_seg")
@_register_segmenter("yolov8s_seg")
class YOLOv8Segmenter(BaseDetector):
  """Ultralytics YOLOv8-seg — https://github.com/ultralytics/ultralytics"""

  _WEIGHTS = {"yolov8n_seg": "yolov8n-seg.pt", "yolov8s_seg": "yolov8s-seg.pt"}

  def __init__(self, model_name: str = "yolov8n-seg.pt", conf: float = 0.25,
               device: str = "cuda"):
    from ultralytics import YOLO
    key = model_name.replace(".pt", "").replace("-", "_")
    if not key.endswith("_seg"):
      key = model_name.replace(".pt", "")
    weights = self._WEIGHTS.get(key, model_name)
    self.model = YOLO(weights)
    self.conf = conf
    self.device = device
    self.name = model_name.replace(".pt", "")

  @property
  def supports_masks(self) -> bool:
    return True

  def detect(self, image: np.ndarray) -> List[BBoxDetection]:
    results = self.model.predict(
        image, conf=self.conf, classes=[0], verbose=False, device=self.device)
    detections: List[BBoxDetection] = []
    if not results:
      return detections
    result = results[0]
    boxes = result.boxes
    masks = result.masks
    if boxes is None or len(boxes) == 0:
      return detections
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    mask_data = masks.data.cpu().numpy() if masks is not None else None
    for i, ((x1, y1, x2, y2), c) in enumerate(zip(xyxy, confs)):
      tlwh = np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float64)
      mask = None
      if mask_data is not None and i < len(mask_data):
        mask = mask_data[i].astype(np.uint8)
      detections.append(BBoxDetection(tlwh=tlwh, confidence=float(c), mask=mask))
    return detections
