#!/usr/bin/env python3
"""Extract GT body crops for standalone ReID clustering evaluation."""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--sequence_dir", required=True)
  p.add_argument("--output_dir", required=True)
  return p.parse_args()


def main():
  args = parse_args()
  gt_file = os.path.join(args.sequence_dir, "gt", "gt.txt")
  img_dir = os.path.join(args.sequence_dir, "img1")
  gt = np.loadtxt(gt_file, delimiter=",")
  os.makedirs(args.output_dir, exist_ok=True)
  count = 0
  for row in gt:
    frame, track_id, x, y, w, h = int(row[0]), int(row[1]), *row[2:6]
    if row[6] != 1:
      continue
    img_path = os.path.join(img_dir, f"{frame:06d}.jpg")
    if not os.path.exists(img_path):
      img_path = os.path.join(img_dir, f"{frame:08d}.jpg")
    image = cv2.imread(img_path)
    if image is None:
      continue
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(image.shape[1], int(x + w)), min(image.shape[0], int(y + h))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
      continue
    out = os.path.join(args.output_dir, f"{track_id}_{frame:06d}.jpg")
    cv2.imwrite(out, crop)
    count += 1
  print(f"Saved {count} crops to {args.output_dir}")


if __name__ == "__main__":
  main()
