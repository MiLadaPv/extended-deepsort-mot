"""CLIP-based ReID (OpenAI CLIP via HuggingFace)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

from models.base import BaseReID
from models.registry import _register_reid


@_register_reid("clip_vit_b32")
class CLIPReID(BaseReID):
  """CLIP ViT-B/32 visual encoder — https://github.com/openai/CLIP"""

  _HF_ID = "openai/clip-vit-base-patch32"

  def __init__(self, model_name: str = "clip_vit_b32",
               device: str = "cuda", **_kwargs):
    from transformers import CLIPModel, CLIPProcessor
    hf_id = self._HF_ID if model_name == "clip_vit_b32" else model_name
    self.device = device if torch.cuda.is_available() else "cpu"
    self.processor = CLIPProcessor.from_pretrained(hf_id)
    self.model = CLIPModel.from_pretrained(hf_id)
    self.model.eval()
    self.model.to(self.device)
    self.name = "clip_vit_b32"
    self.feature_dim = self.model.config.projection_dim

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
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model.get_image_features(pixel_values=inputs["pixel_values"])
        if isinstance(out, torch.Tensor):
          feat_tensor = out
        else:
          feat_tensor = getattr(out, "pooler_output", None)
          if feat_tensor is None:
            feat_tensor = out.last_hidden_state[:, 0]
        feat = feat_tensor.detach().cpu().numpy().flatten()
        norm = np.linalg.norm(feat) + 1e-12
        feats.append((feat / norm).astype(np.float32))
    return np.stack(feats, axis=0)
