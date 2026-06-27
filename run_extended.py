#!/usr/bin/env python3
"""Main entry point for extended DeepSORT tracking."""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
  sys.path.insert(0, ROOT)

from evaluation.metrics import aggregate_hota, compute_hota
from identity.standalone_reid import StandaloneReIDManager
from models.registry import create_detector, create_reid, create_segmenter
from pipeline.extended_tracker import ExtendedDeepSORT, run_sequence


def load_config(path: str) -> dict:
  with open(path) as f:
    return yaml.safe_load(f)


def merge_params(default: dict, seq_name: str, cfg: dict) -> dict:
  params = dict(default)
  if seq_name in cfg.get("sequences", {}):
    params.update(cfg["sequences"][seq_name])
  return params


def build_pipeline(params: dict, device: str = "cuda",
                   enable_standalone: bool = True) -> ExtendedDeepSORT:
  mode = params.get("mode", "detection")
  if mode == "segmentation":
    detector = create_segmenter(
        params["detector"], conf=params.get("min_confidence", 0.3),
        device=device)
  else:
    detector = create_detector(
        params["detector"], conf=params.get("min_confidence", 0.3),
        device=device)
  reid = create_reid(params["reid"], device=device)
  standalone = None
  if enable_standalone and params.get("standalone_reid", {}).get("enabled", False):
    sr = params["standalone_reid"]
    standalone = StandaloneReIDManager(
        time_window=sr.get("time_window", 30),
        k=sr.get("k", 5),
        radius=sr.get("radius", 0.35),
        use_centroid=sr.get("use_centroid", True),
    )
  return ExtendedDeepSORT(
      detector=detector,
      reid=reid,
      min_confidence=params.get("min_confidence", 0.3),
      nms_max_overlap=params.get("nms_max_overlap", 0.7),
      min_detection_height=params.get("min_detection_height", 0),
      max_cosine_distance=params.get("max_cosine_distance", 0.2),
      nn_budget=params.get("nn_budget", 100),
      max_age=params.get("max_age", 30),
      n_init=params.get("n_init", 3),
      standalone_reid=standalone,
  )


def parse_args():
  p = argparse.ArgumentParser(description="Extended DeepSORT")
  p.add_argument("--sequence_dir", required=True)
  p.add_argument("--output_file", default="results/extended/output.txt")
  p.add_argument("--config", default="configs/video_params.yaml")
  p.add_argument("--detector", default=None)
  p.add_argument("--reid", default=None)
  p.add_argument("--mode", choices=["detection", "segmentation"], default=None)
  p.add_argument("--device", default=None)
  p.add_argument("--no-standalone-reid", action="store_true")
  p.add_argument("--max_frames", type=int, default=None)
  p.add_argument("--eval", action="store_true", help="Compute HOTA after run")
  return p.parse_args()


def main():
  args = parse_args()
  import torch
  device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
  cfg = load_config(args.config)
  seq_name = os.path.basename(args.sequence_dir.rstrip("/\\"))
  params = merge_params(cfg["default"], seq_name, cfg)
  if args.detector:
    params["detector"] = args.detector
  if args.reid:
    params["reid"] = args.reid
  if args.mode:
    params["mode"] = args.mode

  pipeline = build_pipeline(
      params, device=device,
      enable_standalone=not args.no_standalone_reid)
  stats = run_sequence(
      args.sequence_dir, pipeline, args.output_file,
      max_frames=args.max_frames)
  print(f"Sequence: {seq_name}")
  print(f"FPS: {stats['fps']:.2f}")
  print(f"Frames: {stats['frames']}")
  if args.eval:
    metrics = compute_hota(args.sequence_dir, args.output_file)
    print(f"HOTA: {metrics.get('HOTA', 0):.4f}")
    print(f"MOTA: {metrics.get('MOTA', 0):.4f}")
    print(f"IDF1: {metrics.get('IDF1', 0):.4f}")


if __name__ == "__main__":
  main()
