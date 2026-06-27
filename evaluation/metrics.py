"""Evaluation utilities: HOTA, detector F1, standalone ReID clustering metrics."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    fowlkes_mallows_score,
    precision_recall_fscore_support,
    silhouette_score,
)


def mot_to_xyxy(gt: np.ndarray, frame_idx: int) -> Tuple[np.ndarray, np.ndarray]:
  """Extract GT boxes and track IDs for a frame."""
  mask = gt[:, 0].astype(int) == frame_idx
  rows = gt[mask]
  if len(rows) == 0:
    return np.zeros((0, 4)), np.array([])
  boxes = rows[:, 2:6].copy()
  boxes[:, 2] += boxes[:, 0]
  boxes[:, 3] += boxes[:, 1]
  ids = rows[:, 1].astype(int)
  return boxes, ids


def det_to_xyxy(boxes_tlwh: np.ndarray) -> np.ndarray:
  if len(boxes_tlwh) == 0:
    return np.zeros((0, 4))
  xyxy = boxes_tlwh.copy()
  xyxy[:, 2] += xyxy[:, 0]
  xyxy[:, 3] += xyxy[:, 1]
  return xyxy


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  if len(a) == 0 or len(b) == 0:
    return np.zeros((len(a), len(b)))
  a = a.astype(float)
  b = b.astype(float)
  tl = np.maximum(a[:, None, :2], b[None, :, :2])
  br = np.minimum(a[:, None, 2:], b[None, :, 2:])
  wh = np.clip(br - tl, 0, None)
  inter = wh[:, :, 0] * wh[:, :, 1]
  area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
  area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
  union = area_a[:, None] + area_b[None, :] - inter
  return inter / np.maximum(union, 1e-12)


def evaluate_detector_f1(
    sequence_dir: str,
    detector,
    iou_thresh: float = 0.5,
    max_frames: Optional[int] = None,
) -> Dict[str, float]:
  """Precision/Recall/F1 of detector vs MOT ground truth."""
  from pipeline.extended_tracker import gather_sequence_info
  seq = gather_sequence_info(sequence_dir)
  tp, fp, fn = 0, 0, 0
  frames = list(range(seq["min_frame_idx"], seq["max_frame_idx"] + 1))
  if max_frames:
    frames = frames[:max_frames]
  for frame_idx in frames:
    import cv2
    image = cv2.imread(seq["image_filenames"][frame_idx])
    gt_boxes, _ = mot_to_xyxy(seq["groundtruth"], frame_idx)
    dets = detector.detect(image)
    pred = det_to_xyxy(np.array([d.tlwh for d in dets]))
    if len(pred) == 0 and len(gt_boxes) == 0:
      continue
    if len(pred) == 0:
      fn += len(gt_boxes)
      continue
    if len(gt_boxes) == 0:
      fp += len(pred)
      continue
    ious = iou_matrix(pred, gt_boxes)
    matched_gt, matched_pred = set(), set()
    for _ in range(min(len(pred), len(gt_boxes))):
      pi, gi = np.unravel_index(ious.argmax(), ious.shape)
      if ious[pi, gi] < iou_thresh:
        break
      if pi in matched_pred or gi in matched_gt:
        ious[pi, gi] = 0
        continue
      tp += 1
      matched_pred.add(pi)
      matched_gt.add(gi)
      ious[pi, :] = 0
      ious[:, gi] = 0
    fp += len(pred) - len(matched_pred)
    fn += len(gt_boxes) - len(matched_gt)
  precision = tp / (tp + fp + 1e-12)
  recall = tp / (tp + fn + 1e-12)
  f1 = 2 * precision * recall / (precision + recall + 1e-12)
  return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def evaluate_reid_tracking_hota(
    sequence_dir: str,
    reid_model,
    max_cosine_distance: float = 0.2,
    nn_budget: int = 100,
    max_frames: Optional[int] = None,
) -> Dict[str, float]:
  """Evaluate ReID with Kalman disabled, GT bboxes (SORT off)."""
  from identity.standalone_reid import StandaloneReIDManager
  from pipeline.extended_tracker import gather_sequence_info
  import cv2
  from deep_sort import nn_matching
  from deep_sort.detection import Detection
  from deep_sort.tracker import Tracker

  seq = gather_sequence_info(sequence_dir)
  metric = nn_matching.NearestNeighborDistanceMetric(
      "cosine", max_cosine_distance, nn_budget)
  tracker = Tracker(metric, max_age=1, n_init=1)
  results = []
  frames = list(range(seq["min_frame_idx"], seq["max_frame_idx"] + 1))
  if max_frames:
    frames = frames[:max_frames]
  for frame_idx in frames:
    image = cv2.imread(seq["image_filenames"][frame_idx])
    gt = seq["groundtruth"]
    mask = gt[:, 0].astype(int) == frame_idx
    rows = gt[mask]
    if len(rows) == 0:
      tracker.predict()
      tracker.update([])
      continue
    boxes_tlwh = rows[:, 2:6]
    features = reid_model.extract(image, boxes_tlwh)
    detections = [
        Detection(boxes_tlwh[i], 1.0, features[i]) for i in range(len(rows))
    ]
    tracker.predict()
    tracker.update(detections)
    for track in tracker.tracks:
      if track.is_confirmed() and track.time_since_update <= 1:
        bbox = track.to_tlwh()
        results.append([frame_idx, track.track_id, *bbox])
  tmp = os.path.join("results", "reid_eval", f"{seq['sequence_name']}.txt")
  os.makedirs(os.path.dirname(tmp), exist_ok=True)
  with open(tmp, "w") as f:
    for row in results:
      f.write(
          f"{int(row[0])},{int(row[1])},{row[2]:.2f},{row[3]:.2f},"
          f"{row[4]:.2f},{row[5]:.2f},1,-1,-1,-1\n")
  hota = compute_hota(sequence_dir, tmp)
  return hota


def evaluate_standalone_reid_clustering(
    crops_dir: str,
    reid_model,
    max_crops: int = 400,
) -> Dict[str, float]:
  """Clustering metrics on pre-saved GT body crops (filename: id_frame.jpg)."""
  import cv2
  import glob
  paths = sorted(glob.glob(os.path.join(crops_dir, "*.jpg")))
  if len(paths) > max_crops:
    step = max(1, len(paths) // max_crops)
    paths = paths[::step][:max_crops]
  if not paths:
    return {}
  features, labels = [], []
  for p in paths:
    name = os.path.splitext(os.path.basename(p))[0]
    label = int(name.split("_")[0])
    crop = cv2.imread(p)
    feat = reid_model.extract_single(crop)
    features.append(feat)
    labels.append(label)
  X = np.stack(features, axis=0)
  y = np.array(labels)
  from sklearn.cluster import AgglomerativeClustering
  from sklearn.preprocessing import normalize
  n_clusters = len(np.unique(y))
  Xn = normalize(X)
  try:
    clusterer = AgglomerativeClustering(
        n_clusters=n_clusters, metric="cosine", linkage="average")
  except TypeError:
    clusterer = AgglomerativeClustering(n_clusters=n_clusters, linkage="average")
    Xn = X
  pred = clusterer.fit_predict(Xn)
  metrics = {
      "fowlkes_mallows": float(fowlkes_mallows_score(y, pred)),
  }
  if n_clusters > 1 and len(X) > n_clusters:
    metrics["silhouette"] = float(silhouette_score(X, pred, metric="cosine"))
    metrics["calinski_harabasz"] = float(calinski_harabasz_score(X, pred))
  return metrics


def compute_hota(sequence_dir: str, result_file: str,
                 trackeval_dir: str = "TrackEval") -> Dict[str, float]:
  """Run TrackEval HOTA for a single sequence."""
  seq_name = os.path.basename(sequence_dir)
  mot_root = os.path.dirname(sequence_dir)
  if not os.path.exists(trackeval_dir):
    return _compute_hota_fallback(sequence_dir, result_file)
  cmd = [
      sys.executable, os.path.join(trackeval_dir, "scripts", "run_mot_challenge.py"),
      "--BENCHMARK", "",
      "--SPLIT_TO_EVAL", "",
      "--TRACKERS_TO_EVAL", "tracker",
      "--TRACKER_SUB_FOLDER", "",
      "--GT_FOLDER", mot_root,
      "--TRACKERS_FOLDER", os.path.dirname(result_file),
      "--SEQ_INFO", seq_name,
  ]
  try:
    subprocess.run(cmd, check=True, capture_output=True, text=True)
  except (subprocess.CalledProcessError, FileNotFoundError):
    return _compute_hota_fallback(sequence_dir, result_file)
  return {"HOTA": 0.0}


def _compute_hota_fallback(sequence_dir: str, result_file: str) -> Dict[str, float]:
  """Simplified CLEAR MOT metrics when TrackEval is unavailable."""
  gt_file = os.path.join(sequence_dir, "gt", "gt.txt")
  if not os.path.exists(gt_file) or not os.path.exists(result_file):
    return {"HOTA": 0.0, "MOTA": 0.0, "IDF1": 0.0}
  gt = np.loadtxt(gt_file, delimiter=",")
  if os.path.getsize(result_file) == 0:
    return {"HOTA": 0.0, "MOTA": 0.0, "IDF1": 0.0}
  pred = np.loadtxt(result_file, delimiter=",")
  if pred.size == 0:
    return {"HOTA": 0.0, "MOTA": 0.0, "IDF1": 0.0}
  if pred.ndim == 1:
    pred = pred.reshape(1, -1)
  gt_frames = set(gt[:, 0].astype(int))
  pred_frames = set(pred[:, 0].astype(int))
  common = gt_frames & pred_frames
  if not common:
    return {"HOTA": 0.0, "MOTA": 0.0, "IDF1": 0.0}
  tp, fp, fn, id_switches = 0, 0, 0, 0
  prev_map = {}
  for frame in sorted(common):
    gt_boxes, gt_ids = mot_to_xyxy(gt, frame)
    mask = pred[:, 0].astype(int) == frame
    pr = pred[mask]
    if len(pr) == 0:
      fn += len(gt_boxes)
      continue
    pred_boxes = pr[:, 2:6].copy()
    pred_boxes[:, 2] += pred_boxes[:, 0]
    pred_boxes[:, 3] += pred_boxes[:, 1]
    pred_ids = pr[:, 1].astype(int)
    ious = iou_matrix(pred_boxes, gt_boxes)
    matched_gt, matched_pred = set(), {}
    for _ in range(min(len(pred_boxes), len(gt_boxes))):
      pi, gi = np.unravel_index(ious.argmax(), ious.shape)
      if ious[pi, gi] < 0.5:
        break
      if pi in matched_pred or gi in matched_gt:
        ious[pi, gi] = 0
        continue
      tp += 1
      matched_gt.add(gi)
      matched_pred[pi] = gi
      gt_id = int(gt_ids[gi])
      tr_id = int(pred_ids[pi])
      if gt_id in prev_map and prev_map[gt_id] != tr_id:
        id_switches += 1
      prev_map[gt_id] = tr_id
      ious[pi, :] = 0
      ious[:, gi] = 0
    fp += len(pred_boxes) - len(matched_pred)
    fn += len(gt_boxes) - len(matched_gt)
  mota = 1.0 - (fp + fn + id_switches) / max(tp + fn, 1)
  idf1 = 2 * tp / (2 * tp + fp + fn + 1e-12)
  hota_approx = np.sqrt(max(mota, 0) * idf1)
  return {"HOTA": float(hota_approx), "MOTA": float(mota), "IDF1": float(idf1)}


def aggregate_hota(per_video: Dict[str, Dict[str, float]]) -> float:
  vals = [m.get("HOTA", 0.0) for m in per_video.values() if m]
  return float(np.mean(vals)) if vals else 0.0
