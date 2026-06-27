"""OSNet ReID (torchreid)."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from models.base import BaseReID
from models.registry import _register_reid


@_register_reid("osnet_x1_0")
@_register_reid("osnet_ibn_x1_0")
class OSNetReID(BaseReID):
  """OSNet — https://github.com/KaiyangZhou/deep-person-reid"""

  _DIM = 512

  def __init__(self, model_name: str = "osnet_x1_0", device: str = "cuda"):
    import torchreid
    self.device = device if torch.cuda.is_available() else "cpu"
    self.model = torchreid.models.build_model(
        name=model_name, num_classes=1, pretrained=True)
    self.model.eval()
    self.model.to(self.device)
    self.name = model_name
    self.feature_dim = self._DIM
    self._h, self._w = 256, 128

  def _preprocess(self, crop: np.ndarray) -> torch.Tensor:
    img = cv2.resize(crop, (self._w, self._h))
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)
    return tensor.to(self.device)

  def extract(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
      return np.zeros((0, self.feature_dim), dtype=np.float32)
    feats = []
    h, w = image.shape[:2]
    with torch.no_grad():
      for box in boxes:
        x, y, bw, bh = box.astype(int)
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 <= x1 or y2 <= y1:
          feats.append(np.zeros(self.feature_dim, dtype=np.float32))
          continue
        crop = image[y1:y2, x1:x2]
        tensor = self._preprocess(crop)
        feat = self.model(tensor)
        feat = feat.cpu().numpy().flatten()
        norm = np.linalg.norm(feat) + 1e-12
        feats.append((feat / norm).astype(np.float32))
    return np.stack(feats, axis=0)
