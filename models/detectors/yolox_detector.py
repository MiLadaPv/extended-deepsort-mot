"""YOLOX person detector (Megvii-Base YOLOX via torch hub)."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
import torch

from models.base import BaseDetector, BBoxDetection
from models.registry import _register_detector

COCO_PERSON = 0


@_register_detector("yolox_s")
@_register_detector("yolox_m")
class YOLOXDetector(BaseDetector):
  """YOLOX — https://github.com/Megvii-BaseDetection/YOLOX"""

  _EXP_MAP = {
      "yolox_s": ("yolox-s", "yolox_s.pth"),
      "yolox_m": ("yolox-m", "yolox_m.pth"),
  }

  def __init__(self, model_name: str = "yolox_s", conf: float = 0.3,
               device: str = "cuda"):
    self.name = model_name
    self.conf = conf
    self.device = device if torch.cuda.is_available() else "cpu"
    exp_name, _ = self._EXP_MAP[model_name]
    self.model = torch.hub.load(
        "Megvii-BaseDetection/YOLOX", exp_name, pretrained=True)
    self.model.eval()
    self.model.to(self.device)
    self.input_size = (640, 640)

  def detect(self, image: np.ndarray) -> List[BBoxDetection]:
    h, w = image.shape[:2]
    ratio = min(self.input_size[0] / h, self.input_size[1] / w)
    resized = cv2.resize(
        image, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR)
    padded = np.full(
        (self.input_size[0], self.input_size[1], 3), 114, dtype=np.uint8)
    padded[:resized.shape[0], :resized.shape[1]] = resized
    tensor = torch.from_numpy(padded).permute(2, 0, 1).float().unsqueeze(0)
    tensor = tensor.to(self.device)
    with torch.no_grad():
      outputs = self.model(tensor)
      if isinstance(outputs, tuple):
        outputs = outputs[0]
      outputs = outputs.cpu().numpy()
    detections: List[BBoxDetection] = []
    if outputs is None:
      return detections
    for det in outputs[0]:
      x1, y1, x2, y2, score, cls_id = det
      if int(cls_id) != COCO_PERSON or score < self.conf:
        continue
      x1, y1, x2, y2 = [v / ratio for v in (x1, y1, x2, y2)]
      tlwh = np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float64)
      detections.append(BBoxDetection(tlwh=tlwh, confidence=float(score)))
    return detections
