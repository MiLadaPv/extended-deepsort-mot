#!/usr/bin/env python3
"""Print metrics and open overlay videos."""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml
from evaluation.metrics import compute_hota


def main():
    with open(os.path.join(ROOT, "configs", "sequences.yaml")) as f:
        seqs = yaml.safe_load(f)["sequences"]

    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    for variant in ("baseline", "extended"):
        summary_path = os.path.join(ROOT, "results", f"summary_{variant}.json")
        if os.path.isfile(summary_path):
            with open(summary_path) as f:
                s = json.load(f)
            print(f"\n[{variant.upper()}] avg HOTA: {s.get('avg_hota', 0):.4f}")
            for name, h in s.get("per_video_hota", {}).items():
                fps = s.get("per_video_fps", {}).get(name, 0)
                print(f"  {name:20s} HOTA={h:.4f}  FPS={fps:.2f}")

    print("\n" + "-" * 60)
    print("PARTIAL (per-file scan)")
    print("-" * 60)
    for variant in ("baseline", "extended"):
        vdir = os.path.join(ROOT, "results", variant)
        if not os.path.isdir(vdir):
            continue
        for txt in sorted(os.listdir(vdir)):
            if not txt.endswith(".txt"):
                continue
            name = txt[:-4]
            path = os.path.join(vdir, txt)
            if os.path.getsize(path) == 0:
                continue
            seq_dir = None
            for s in seqs:
                if s["name"] == name:
                    seq_dir = os.path.join(ROOT, s["path"])
                    break
            if seq_dir and os.path.isdir(seq_dir):
                m = compute_hota(seq_dir, path)
                print(f"  {variant}/{name}: HOTA={m.get('HOTA',0):.4f} "
                      f"MOTA={m.get('MOTA',0):.4f} IDF1={m.get('IDF1',0):.4f}")

    overlays = os.path.join(ROOT, "overlays")
    if os.path.isdir(overlays):
        vids = [f for f in os.listdir(overlays) if f.endswith(".mp4")]
        if vids:
            print("\n" + "-" * 60)
            print("OVERLAY VIDEOS")
            print("-" * 60)
            for v in sorted(vids):
                p = os.path.join(overlays, v)
                print(f"  {p}")
                if sys.platform == "win32":
                    os.startfile(p)
                else:
                    subprocess.Popen(["xdg-open", p])


if __name__ == "__main__":
    main()
