"""RT-DETR person detector (HuggingFace Transformers)."""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from PIL import Image

from models.base import BaseDetector, BBoxDetection
from models.registry import _register_detector

COCO_PERSON = 1  # DETR COCO label for person


@_register_detector("rtdetr_r50")
class RTDETRDetector(BaseDetector):
  """RT-DETR — https://github.com/lyuwenyu/RT-DETR (via HF)."""

  def __init__(self, model_name: str = "rtdetr_r50",
               conf: float = 0.3, device: str = "cuda"):
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
    hf_id = "PekingU/rtdetr_r50vd" if model_name == "rtdetr_r50" else model_name
    self.processor = RTDetrImageProcessor.from_pretrained(hf_id)
    self.model = RTDetrForObjectDetection.from_pretrained(hf_id)
    self.device = device if torch.cuda.is_available() else "cpu"
    self.model.to(self.device)
    self.model.eval()
    self.conf = conf
    self.name = "rtdetr_r50"

  def detect(self, image: np.ndarray) -> List[BBoxDetection]:
    rgb = image[:, :, ::-1]
    pil = Image.fromarray(rgb)
    inputs = self.processor(images=pil, return_tensors="pt")
    inputs = {k: v.to(self.device) for k, v in inputs.items()}
    with torch.no_grad():
      outputs = self.model(**inputs)
    target_sizes = torch.tensor([[pil.height, pil.width]], device=self.device)
    results = self.processor.post_process_object_detection(
        outputs, threshold=self.conf, target_sizes=target_sizes)[0]
    detections: List[BBoxDetection] = []
    for score, label, box in zip(
        results["scores"], results["labels"], results["boxes"]):
      if int(label) != COCO_PERSON:
        continue
      x1, y1, x2, y2 = box.cpu().numpy()
      tlwh = np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float64)
      detections.append(BBoxDetection(tlwh=tlwh, confidence=float(score)))
    return detections
