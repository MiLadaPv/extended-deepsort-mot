"""Abstract base classes for detection and ReID backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class BBoxDetection:
  """Single person detection."""
  tlwh: np.ndarray
  confidence: float
  class_id: int = 1
  mask: Optional[np.ndarray] = None


class BaseDetector(ABC):
  """Person detector interface."""

  name: str = "base"

  @abstractmethod
  def detect(self, image: np.ndarray) -> List[BBoxDetection]:
    """Return person detections for a BGR image."""

  @property
  def supports_masks(self) -> bool:
    return False


class BaseReID(ABC):
  """Appearance embedding extractor."""

  name: str = "base"
  feature_dim: int = 128

  @abstractmethod
  def extract(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Extract L2-normalized features for N boxes in tlwh format.

    Returns ndarray of shape (N, feature_dim).
    """

  def extract_single(self, crop: np.ndarray) -> np.ndarray:
    boxes = np.array([[0, 0, crop.shape[1], crop.shape[0]]], dtype=np.float64)
    return self.extract(crop, boxes)[0]
