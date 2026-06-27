"""ResNet50-based ReID (torchvision, Market-1501 style)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T

from models.base import BaseReID
from models.registry import _register_reid


@_register_reid("resnet50_reid")
class ResNet50ReID(BaseReID):
  """ResNet50 backbone with BNNeck — torchvision custom head."""

  def __init__(self, model_name: str = "resnet50_reid", device: str = "cuda", **_kwargs):
    self.device = device if torch.cuda.is_available() else "cpu"
    backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    self.feature_dim = 2048
    self.backbone = nn.Sequential(*list(backbone.children())[:-1])
    self.bottleneck = nn.BatchNorm1d(self.feature_dim)
    self.backbone.to(self.device)
    self.bottleneck.to(self.device)
    self.backbone.eval()
    self.bottleneck.eval()
    self.name = "resnet50_reid"
    self._transform = T.Compose([
        T.ToPILImage(),
        T.Resize((256, 128)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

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
        tensor = self._transform(crop[:, :, ::-1]).unsqueeze(0).to(self.device)
        feat = self.backbone(tensor).squeeze(-1).squeeze(-1)
        feat = self.bottleneck(feat)
        feat = feat.cpu().numpy().flatten()
        norm = np.linalg.norm(feat) + 1e-12
        feats.append((feat / norm).astype(np.float32))
    return np.stack(feats, axis=0)
