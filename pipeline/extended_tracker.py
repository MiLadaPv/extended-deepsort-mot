"""Extended DeepSORT pipeline with live detection and optional standalone ReID."""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from application_util import preprocessing
from deep_sort import nn_matching
from deep_sort.detection import Detection
from deep_sort.tracker import Tracker
from identity.standalone_reid import StandaloneReIDManager
from models.base import BaseDetector, BaseReID


class ExtendedDeepSORT:
  """End-to-end tracker: detector + ReID + DeepSORT + optional identity layer."""

  def __init__(
      self,
      detector: BaseDetector,
      reid: BaseReID,
      min_confidence: float = 0.3,
      nms_max_overlap: float = 0.7,
      min_detection_height: int = 0,
      max_cosine_distance: float = 0.2,
      nn_budget: int = 100,
      max_age: int = 30,
      n_init: int = 3,
      disable_kalman: bool = False,
      standalone_reid: Optional[StandaloneReIDManager] = None,
  ):
    self.detector = detector
    self.reid = reid
    self.min_confidence = min_confidence
    self.nms_max_overlap = nms_max_overlap
    self.min_detection_height = min_detection_height
    self.disable_kalman = disable_kalman
    self.standalone_reid = standalone_reid
    metric = nn_matching.NearestNeighborDistanceMetric(
        "cosine", max_cosine_distance, nn_budget)
    self.tracker = Tracker(metric, max_age=max_age, n_init=n_init)
    self._frame_idx = 0
    self._identities: Dict[int, Optional[int]] = {}

  def reset(self):
    metric = self.tracker.metric
    self.tracker = Tracker(
        metric,
        max_age=self.tracker.max_age,
        n_init=self.tracker.n_init,
        max_iou_distance=self.tracker.max_iou_distance)
    self._frame_idx = 0
    self._identities = {}

  def process_frame(self, image: np.ndarray) -> Tuple[List, Dict[int, Optional[int]], float]:
    """Process one frame. Returns (tracks_output, identities, elapsed_sec)."""
    t0 = time.perf_counter()
    raw = self.detector.detect(image)
    raw = [d for d in raw if d.confidence >= self.min_confidence]
    raw = [d for d in raw if d.tlwh[3] >= self.min_detection_height]

    boxes = np.array([d.tlwh for d in raw]) if raw else np.zeros((0, 4))
    scores = np.array([d.confidence for d in raw]) if raw else np.array([])
    if len(boxes) > 0:
      keep = preprocessing.non_max_suppression(
          boxes, self.nms_max_overlap, scores)
      raw = [raw[i] for i in keep]
      boxes = np.array([d.tlwh for d in raw])

    features = self.reid.extract(image, boxes) if len(raw) > 0 else np.zeros((0, self.reid.feature_dim))
    detections = [
        Detection(d.tlwh, d.confidence, features[i])
        for i, d in enumerate(raw)
    ]

    if not self.disable_kalman:
      self.tracker.predict()
    self.tracker.update(detections)

    identities = {}
    if self.standalone_reid is not None:
      assignments = []
      for track in self.tracker.tracks:
        if not track.is_confirmed() or track.time_since_update > 1:
          continue
        if track.features:
          assignments.append(
              (track.track_id, 0, track.features[-1]))
      identities = self.standalone_reid.process_frame(
          self._frame_idx, assignments)
      self._identities = identities

    results = []
    for track in self.tracker.tracks:
      if not track.is_confirmed() or track.time_since_update > 1:
        continue
      bbox = track.to_tlwh()
      identity = self._identities.get(track.track_id)
      results.append((track.track_id, bbox, identity))

    self._frame_idx += 1
    elapsed = time.perf_counter() - t0
    return results, identities, elapsed


def gather_sequence_info(sequence_dir: str):
  """Load MOT sequence metadata (images, gt, timing)."""
  image_dir = os.path.join(sequence_dir, "img1")
  image_filenames = {
      int(os.path.splitext(f)[0]): os.path.join(image_dir, f)
      for f in sorted(os.listdir(image_dir))
  }
  groundtruth_file = os.path.join(sequence_dir, "gt", "gt.txt")
  groundtruth = None
  if os.path.exists(groundtruth_file):
    groundtruth = np.loadtxt(groundtruth_file, delimiter=",")
  sample = cv2.imread(next(iter(image_filenames.values())), cv2.IMREAD_COLOR)
  image_size = sample.shape[:2]
  min_frame_idx = min(image_filenames.keys())
  max_frame_idx = max(image_filenames.keys())
  info_filename = os.path.join(sequence_dir, "seqinfo.ini")
  update_ms = 40
  if os.path.exists(info_filename):
    with open(info_filename) as f:
      for line in f:
        if line.startswith("frameRate"):
          update_ms = 1000 / int(line.split("=")[1].strip())
  return {
      "sequence_name": os.path.basename(sequence_dir),
      "image_filenames": image_filenames,
      "groundtruth": groundtruth,
      "image_size": image_size,
      "min_frame_idx": min_frame_idx,
      "max_frame_idx": max_frame_idx,
      "update_ms": update_ms,
  }


def run_sequence(
    sequence_dir: str,
    pipeline: ExtendedDeepSORT,
    output_file: str,
    max_frames: Optional[int] = None,
) -> Dict[str, float]:
  """Run tracker on a MOT sequence and write MOT format results."""
  seq = gather_sequence_info(sequence_dir)
  results = []
  times = []
  frame_range = range(
      seq["min_frame_idx"],
      seq["max_frame_idx"] + 1)
  if max_frames is not None:
    frame_range = range(
        seq["min_frame_idx"],
        min(seq["min_frame_idx"] + max_frames - 1, seq["max_frame_idx"]) + 1)

  pipeline.reset()
  gt_detector = None
  if hasattr(pipeline.detector, "set_frame"):
    gt_detector = pipeline.detector
    if seq.get("groundtruth") is not None and hasattr(gt_detector, "set_groundtruth"):
      gt_detector.set_groundtruth(seq["groundtruth"])

  for frame_idx in frame_range:
    image = cv2.imread(seq["image_filenames"][frame_idx])
    if image is None:
      continue
    if gt_detector is not None:
      gt_detector.set_frame(frame_idx)
    tracks, _, elapsed = pipeline.process_frame(image)
    times.append(elapsed)
    for track_id, bbox, _ in tracks:
      results.append([frame_idx, track_id, *bbox])

  os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
  with open(output_file, "w") as f:
    for row in results:
      f.write(
          f"{int(row[0])},{int(row[1])},{row[2]:.2f},{row[3]:.2f},"
          f"{row[4]:.2f},{row[5]:.2f},1,-1,-1,-1\n")

  fps = 1.0 / np.mean(times) if times else 0.0
  return {"fps": fps, "frames": len(times), "detections": len(results)}
