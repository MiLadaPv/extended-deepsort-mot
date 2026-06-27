#!/usr/bin/env python3
"""Batch evaluation across all MOT benchmark sequences."""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from evaluation.metrics import aggregate_hota, compute_hota
from run_extended import build_pipeline, load_config, merge_params
from pipeline.extended_tracker import run_sequence


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--data_root", default=".", help="Root with MOT folders")
  p.add_argument("--config", default="configs/video_params.yaml")
  p.add_argument("--sequences_config", default="configs/sequences.yaml")
  p.add_argument("--output_dir", default="results")
  p.add_argument("--variant", choices=["extended", "baseline"], default="extended")
  p.add_argument("--device", default=None)
  p.add_argument("--max_frames", type=int, default=None)
  p.add_argument("--resume", action="store_true",
                 help="Skip sequences with existing non-empty result files")
  return p.parse_args()


def resolve_device(requested: str | None) -> str:
  if requested:
    return requested
  import torch
  return "cuda" if torch.cuda.is_available() else "cpu"


def main():
  args = parse_args()
  args.device = resolve_device(args.device)
  print(f"Using device: {args.device}")
  with open(args.sequences_config) as f:
    seq_cfg = yaml.safe_load(f)
  params_cfg = load_config(args.config)
  all_metrics = {}
  all_fps = {}

  for seq in seq_cfg["sequences"]:
    name = seq["name"]
    seq_dir = os.path.join(args.data_root, seq["path"])
    if not os.path.isdir(seq_dir):
      print(f"SKIP {name}: {seq_dir} not found")
      continue
    params = merge_params(params_cfg["default"], name, params_cfg)
    if args.variant == "baseline":
      params.update(params_cfg.get("baseline_original", {}))
      params["standalone_reid"] = {"enabled": False}
      params["detector"] = "yolov8n"
      params["reid"] = "osnet_x1_0"
      params["mode"] = "detection"

    out = os.path.join(args.output_dir, args.variant, f"{name}.txt")
    if args.resume and os.path.isfile(out) and os.path.getsize(out) > 0:
      metrics = compute_hota(seq_dir, out)
      all_metrics[name] = metrics
      prev_summary = os.path.join(args.output_dir, f"summary_{args.variant}.json")
      fps = 0.0
      if os.path.isfile(prev_summary):
        with open(prev_summary) as pf:
          fps = json.load(pf).get("per_video_fps", {}).get(name, 0.0)
      all_fps[name] = fps
      print(f"RESUME {name}: HOTA={metrics.get('HOTA', 0):.4f} (from {out})")
      continue

    pipeline = build_pipeline(
        params, device=args.device,
        enable_standalone=(args.variant == "extended"))
    stats = run_sequence(seq_dir, pipeline, out, max_frames=args.max_frames)
    metrics = compute_hota(seq_dir, out)
    all_metrics[name] = metrics
    all_fps[name] = stats["fps"]
    print(f"{name}: HOTA={metrics.get('HOTA', 0):.4f} FPS={stats['fps']:.2f}")

  summary = {
      "variant": args.variant,
      "avg_hota": aggregate_hota(all_metrics),
      "per_video_hota": {k: v.get("HOTA", 0) for k, v in all_metrics.items()},
      "per_video_fps": all_fps,
      "per_video_full": all_metrics,
  }
  official = {k: v for k, v in all_metrics.items()
              if k in {"TUD-Campus", "TUD-Stadtmitte", "KITTI-17",
                       "PETS09-S2L1", "MOT16-09", "MOT16-11"}}
  if official:
    summary["avg_hota"] = aggregate_hota(official)
    summary["per_video_hota"] = {k: v.get("HOTA", 0) for k, v in official.items()}
    summary["per_video_fps"] = {k: all_fps[k] for k in official if k in all_fps}
    summary["per_video_full"] = official
  os.makedirs(args.output_dir, exist_ok=True)
  out_json = os.path.join(args.output_dir, f"summary_{args.variant}.json")
  with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
  print(f"\nAverage HOTA ({args.variant}): {summary['avg_hota']:.4f}")
  print(f"Saved: {out_json}")


if __name__ == "__main__":
  main()
