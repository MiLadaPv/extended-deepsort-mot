#!/usr/bin/env python3
"""Create a minimal MOT-format sequence for pipeline smoke tests."""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data/synthetic/MOT16-09-mini")
    p.add_argument("--frames", type=int, default=30)
    args = p.parse_args()
    img_dir = os.path.join(args.output, "img1")
    gt_dir = os.path.join(args.output, "gt")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    w, h = 640, 480
    gt_rows = []
    for i in range(1, args.frames + 1):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)
        # Two moving "people" rectangles
        for pid, (ox, oy, vx, vy, color) in enumerate([
            (100, 100, 3, 1, (0, 0, 200)),
            (400, 200, -2, 2, (0, 200, 0)),
        ]):
            x = int(ox + vx * i)
            y = int(oy + vy * i)
            bw, bh = 40, 100
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, -1)
            gt_rows.append([i, pid + 1, x, y, bw, bh, 1, 1, 1])
        cv2.imwrite(os.path.join(img_dir, f"{i:06d}.jpg"), frame)

    np.savetxt(
        os.path.join(gt_dir, "gt.txt"), gt_rows, fmt="%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d")
    with open(os.path.join(args.output, "seqinfo.ini"), "w") as f:
        f.write("[Sequence]\nname=MOT16-09-mini\nimDir=img1\nframeRate=25\n"
                f"seqLength={args.frames}\nimWidth={w}\nimHeight={h}\n"
                "imExt=.jpg\n")
    print(f"Created synthetic sequence: {args.output} ({args.frames} frames)")


if __name__ == "__main__":
    main()
