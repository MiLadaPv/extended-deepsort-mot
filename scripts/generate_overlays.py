#!/usr/bin/env python3
"""Generate overlay videos for original vs extended tracker."""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run_extended import build_pipeline, load_config, merge_params
from pipeline.extended_tracker import gather_sequence_info


COLORS = [
    (255, 56, 56), (255, 157, 151), (255, 178, 29), (207, 210, 49),
    (72, 249, 10), (146, 204, 23), (61, 219, 134), (26, 147, 52),
    (0, 212, 187), (44, 153, 168), (0, 194, 255), (52, 69, 147),
    (100, 115, 255), (0, 24, 236), (132, 56, 255), (82, 0, 133),
]


def color_for_id(track_id: int):
  return COLORS[track_id % len(COLORS)]


def draw_tracks(image, tracks, title: str):
  vis = image.copy()
  cv2.putText(vis, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
              (0, 255, 0), 2, cv2.LINE_AA)
  for track_id, bbox, identity in tracks:
    x, y, w, h = [int(v) for v in bbox]
    color = color_for_id(track_id)
    cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
    label = f"T{track_id}"
    if identity is not None:
      label += f" ID{identity}"
    cv2.putText(vis, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 2, cv2.LINE_AA)
  return vis


def run_overlay(sequence_dir, pipeline, output_path, title, max_frames=None):
  seq = gather_sequence_info(sequence_dir)
  os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
  h, w = seq["image_size"][:2]
  fourcc = cv2.VideoWriter_fourcc(*"mp4v")
  writer = cv2.VideoWriter(output_path, fourcc, 25, (w, h))
  pipeline.reset()
  frames = range(seq["min_frame_idx"], seq["max_frame_idx"] + 1)
  if max_frames:
    frames = range(seq["min_frame_idx"],
                   min(seq["min_frame_idx"] + max_frames - 1,
                       seq["max_frame_idx"]) + 1)
  for frame_idx in frames:
    image = cv2.imread(seq["image_filenames"][frame_idx])
    tracks, _, _ = pipeline.process_frame(image)
    vis = draw_tracks(image, tracks, title)
    writer.write(vis)
  writer.release()
  print(f"Saved overlay: {output_path}")


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--sequence_dir", required=True)
  p.add_argument("--output_dir", default="overlays")
  p.add_argument("--config", default="configs/video_params.yaml")
  p.add_argument("--variant", choices=["original", "extended", "both"],
                 default="both")
  p.add_argument("--device", default=None)
  p.add_argument("--max_frames", type=int, default=300)
  return p.parse_args()


def resolve_device(requested):
  if requested:
    return requested
  import torch
  return "cuda" if torch.cuda.is_available() else "cpu"


def main():
  args = parse_args()
  args.device = resolve_device(args.device)
  cfg = load_config(args.config)
  seq_name = os.path.basename(args.sequence_dir.rstrip("/\\"))
  params_ext = merge_params(cfg["default"], seq_name, cfg)
  params_orig = dict(params_ext)
  params_orig.update(cfg.get("baseline_original", {}))
  params_orig["standalone_reid"] = {"enabled": False}
  params_orig["detector"] = "yolov8n"
  params_orig["reid"] = "osnet_x1_0"
  params_orig["mode"] = "detection"

  if args.variant in ("original", "both"):
    pipe = build_pipeline(params_orig, device=args.device, enable_standalone=False)
    out = os.path.join(args.output_dir, f"{seq_name}_original.mp4")
    run_overlay(args.sequence_dir, pipe, out, "Original DeepSORT", args.max_frames)

  if args.variant in ("extended", "both"):
    pipe = build_pipeline(params_ext, device=args.device)
    out = os.path.join(args.output_dir, f"{seq_name}_extended.mp4")
    run_overlay(args.sequence_dir, pipe, out, "Extended DeepSORT (Best)", args.max_frames)


if __name__ == "__main__":
  main()
