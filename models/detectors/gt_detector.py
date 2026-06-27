"""Ground-truth detector for component evaluation and pipeline validation."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from models.base import BaseDetector, BBoxDetection
from models.registry import _register_detector


@_register_detector("gt")
class GTDetector(BaseDetector):
  """Return MOT ground-truth boxes for the current frame."""

  name = "gt"

  def __init__(self, groundtruth: Optional[np.ndarray] = None,
               model_name: str = "gt", **_kwargs):
    self.groundtruth = groundtruth
    self._frame_idx = 1

  def set_groundtruth(self, gt: np.ndarray):
    self.groundtruth = gt

  def set_frame(self, frame_idx: int):
    self._frame_idx = frame_idx

  def detect(self, image: np.ndarray) -> List[BBoxDetection]:
    if self.groundtruth is None:
      return []
    mask = self.groundtruth[:, 0].astype(int) == self._frame_idx
    rows = self.groundtruth[mask]
    detections = []
    for row in rows:
      if len(row) > 6 and row[6] != 1:
        continue
      tlwh = row[2:6].astype(np.float64)
      detections.append(BBoxDetection(tlwh=tlwh, confidence=1.0))
    return detections
