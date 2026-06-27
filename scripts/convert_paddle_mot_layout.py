#!/usr/bin/env python3
"""Convert PaddleDetection MOT layout to standard MOTChallenge format."""

from __future__ import annotations

import argparse
import os
import shutil


def parse_paddle_label(line: str, w: int, h: int):
    parts = line.strip().split()
    if len(parts) < 6:
        return None
    cls_id, track_id, cx, cy, bw, bh = parts[:6]
    if int(track_id) < 0:
        return None
    cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
    box_w, box_h = bw * w, bh * h
    x = cx * w - box_w / 2
    y = cy * h - box_h / 2
    return int(track_id), x, y, box_w, box_h


def convert_sequence(paddle_root: str, seq: str, out_root: str, split: str = "train"):
    img_src = os.path.join(paddle_root, "images", split, seq, "img1")
    lbl_src = os.path.join(paddle_root, "labels_with_ids", split, seq)
    if not os.path.isdir(img_src):
        raise FileNotFoundError(img_src)
    out_dir = os.path.join(out_root, split, seq)
    img_dst = os.path.join(out_dir, "img1")
    gt_dir = os.path.join(out_dir, "gt")
    os.makedirs(gt_dir, exist_ok=True)
    if not os.path.exists(img_dst):
        os.makedirs(os.path.dirname(img_dst), exist_ok=True)
        if os.name == "nt":
            import subprocess
            subprocess.run(["cmd", "/c", "mklink", "/J", img_dst, os.path.abspath(img_src)],
                           check=False)
        else:
            os.symlink(os.path.abspath(img_src), img_dst)
    import cv2
    sample = cv2.imread(os.path.join(img_src, sorted(os.listdir(img_src))[0]))
    h, w = sample.shape[:2]
    gt_rows = []
    for lbl_file in sorted(os.listdir(lbl_src)):
        if not lbl_file.endswith(".txt"):
            continue
        frame = int(os.path.splitext(lbl_file)[0])
        with open(os.path.join(lbl_src, lbl_file)) as f:
            for line in f:
                parsed = parse_paddle_label(line, w, h)
                if parsed is None:
                    continue
                tid, x, y, bw, bh = parsed
                gt_rows.append(f"{frame},{tid},{x:.2f},{y:.2f},{bw:.2f},{bh:.2f},1,1,1")
    with open(os.path.join(gt_dir, "gt.txt"), "w") as f:
        f.write("\n".join(gt_rows))
    with open(os.path.join(out_dir, "seqinfo.ini"), "w") as f:
        f.write(f"[Sequence]\nname={seq}\nimDir=img1\nframeRate=30\n"
                f"seqLength={len(os.listdir(img_src))}\nimWidth={w}\nimHeight={h}\nimExt=.jpg\n")
    print(f"Converted {seq} -> {out_dir} ({len(gt_rows)} boxes)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paddle_root", default="MOT16")
    p.add_argument("--out_root", default="MOT16")
    p.add_argument("--sequences", nargs="+",
                   default=["MOT16-09", "MOT16-11", "PETS09-S2L1",
                            "TUD-Campus", "TUD-Stadtmitte", "KITTI-17"])
    p.add_argument("--split", default="train")
    args = p.parse_args()
    for seq in args.sequences:
        try:
            convert_sequence(args.paddle_root, seq, args.out_root, args.split)
        except FileNotFoundError as e:
            print(f"SKIP {seq}: {e}")


if __name__ == "__main__":
    main()
