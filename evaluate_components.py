#!/usr/bin/env python3
"""Component-wise evaluation: detector F1, ReID HOTA, standalone clustering."""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from evaluation.metrics import (
    evaluate_detector_f1,
    evaluate_reid_tracking_hota,
    evaluate_standalone_reid_clustering,
)
from models.registry import create_detector, create_reid, list_detectors, list_reid_models


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--sequence_dir", required=True)
  p.add_argument("--data_root", default=".")
  p.add_argument("--output", default="results/component_eval.json")
  p.add_argument("--device", default="cuda")
  p.add_argument("--max_frames", type=int, default=100)
  p.add_argument("--crops_dir", default=None, help="GT crops for standalone ReID")
  p.add_argument("--max_crops", type=int, default=400,
                 help="Max GT crops for clustering eval")
  return p.parse_args()


def main():
  args = parse_args()
  results = {"detectors": {}, "reid_tracker": {}, "reid_clustering": {}}

  for det_name in list_detectors():
    try:
      det = create_detector(det_name, device=args.device)
      m = evaluate_detector_f1(
          args.sequence_dir, det, max_frames=args.max_frames)
      results["detectors"][det_name] = m
      print(f"Detector {det_name}: F1={m['f1']:.4f}")
    except Exception as e:
      results["detectors"][det_name] = {"error": str(e)}

  for reid_name in list_reid_models():
    try:
      reid = create_reid(reid_name, device=args.device)
      m = evaluate_reid_tracking_hota(
          args.sequence_dir, reid, max_frames=args.max_frames)
      results["reid_tracker"][reid_name] = m
      print(f"ReID {reid_name}: HOTA={m.get('HOTA', 0):.4f}")
    except Exception as e:
      results["reid_tracker"][reid_name] = {"error": str(e)}

  if args.crops_dir and os.path.isdir(args.crops_dir):
    cluster_models = ["osnet_x1_0", "osnet_ibn_x1_0", "resnet50_reid"]
    for reid_name in cluster_models:
      if reid_name not in list_reid_models():
        continue
      try:
        reid = create_reid(reid_name, device=args.device)
        m = evaluate_standalone_reid_clustering(
            args.crops_dir, reid, max_crops=args.max_crops)
        results["reid_clustering"][reid_name] = m
        print(f"Clustering {reid_name}: FM={m.get('fowlkes_mallows', 0):.4f}")
      except Exception as e:
        results["reid_clustering"][reid_name] = {"error": str(e)}

  os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
  with open(args.output, "w") as f:
    json.dump(results, f, indent=2)
  print(f"Saved: {args.output}")


if __name__ == "__main__":
  main()
