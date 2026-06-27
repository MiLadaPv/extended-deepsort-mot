#!/usr/bin/env python3
"""Setup MOT sequences: link Paddle images + copy TrackEval GT to standard layout."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TE_GT = os.path.join(ROOT, "TrackEval", "data", "gt", "mot_challenge")

# (output_path, image_src_candidates, gt_src_in_TrackEval)
SEQUENCES = [
    ("MOT16/train/MOT16-09",
     ["MOT16/images/train/MOT16-09/img1"],
     "MOT16-train/MOT16-09"),
    ("MOT16/train/MOT16-11",
     ["MOT16/images/train/MOT16-11/img1"],
     "MOT16-train/MOT16-11"),
    ("MOT15/train/PETS09-S2L1",
     ["MOT15/train/PETS09-S2L1/img1"],
     "MOT15-train/PETS09-S2L1"),
    ("2DMOT2015/train/KITTI-17",
     ["MOT15/train/KITTI-17/img1", "2DMOT2015/train/KITTI-17/img1"],
     "MOT15-train/KITTI-17"),
    ("MOT20/train/TUD-Campus",
     ["MOT20/train/TUD-Campus/img1", "MOT20/images/train/TUD-Campus/img1",
      "MOT15/train/TUD-Campus/img1"],
     "MOT15-train/TUD-Campus"),
    ("MOT20/train/TUD-Stadtmitte",
     ["MOT20/train/TUD-Stadtmitte/img1", "MOT20/images/train/TUD-Stadtmitte/img1",
      "MOT15/train/TUD-Stadtmitte/img1"],
     "MOT15-train/TUD-Stadtmitte"),
]


def link_dir(src: str, dst: str):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    src = os.path.abspath(src)
    dst = os.path.abspath(dst)
    if sys.platform == "win32":
        subprocess.run(f'cmd /c mklink /J "{dst}" "{src}"', shell=True, check=False)
    else:
        os.symlink(src, dst)


def setup_sequence(out_rel: str, img_candidates: list, gt_rel: str):
    out = os.path.join(ROOT, out_rel)
    img_dst = os.path.join(out, "img1")
    gt_dst = os.path.join(out, "gt", "gt.txt")
    gt_src = os.path.join(TE_GT, gt_rel, "gt", "gt.txt")
    seqinfo_src = os.path.join(TE_GT, gt_rel, "seqinfo.ini")

    img_src = None
    for c in img_candidates:
        p = os.path.join(ROOT, c)
        if os.path.isdir(p):
            img_src = p
            break
    if img_src is None:
        print(f"SKIP {out_rel}: images not found")
        return False
    if not os.path.isfile(gt_src):
        print(f"SKIP {out_rel}: GT not found at {gt_src}")
        return False

    os.makedirs(os.path.join(out, "gt"), exist_ok=True)
    link_dir(img_src, img_dst)
    shutil.copy2(gt_src, gt_dst)
    if os.path.isfile(seqinfo_src):
        shutil.copy2(seqinfo_src, os.path.join(out, "seqinfo.ini"))
    n_img = len(os.listdir(img_dst))
    n_gt = sum(1 for _ in open(gt_dst))
    print(f"OK {out_rel}: {n_img} frames, {n_gt} gt lines")
    return True


def main():
    if not os.path.isdir(TE_GT):
        print("Run: curl -L -o TrackEval_data.zip "
              "https://omnomnom.vision.rwth-aachen.de/data/TrackEval/data.zip")
        print("Then extract to TrackEval/")
        sys.exit(1)
    ok = 0
    for out_rel, imgs, gt in SEQUENCES:
        if setup_sequence(out_rel, imgs, gt):
            ok += 1
    print(f"\nReady: {ok}/{len(SEQUENCES)} sequences")
    if ok < len(SEQUENCES):
        print("Missing sequences: finish MOT20 download and re-run.")


if __name__ == "__main__":
    main()
