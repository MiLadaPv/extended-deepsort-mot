#!/usr/bin/env python3
"""Measure pipeline FPS for baseline and extended configs (per sequence)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run_extended import build_pipeline, load_config, merge_params
from pipeline.extended_tracker import run_sequence


def benchmark_sequence(seq_dir: str, params: dict, device: str,
                       max_frames: int) -> float:
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
        out = tmp.name
    try:
        pipe = build_pipeline(params, device=device, enable_standalone=False)
        t0 = time.perf_counter()
        stats = run_sequence(seq_dir, pipe, out, max_frames=max_frames)
        elapsed = time.perf_counter() - t0
        return stats["frames"] / max(elapsed, 1e-6)
    finally:
        if os.path.isfile(out):
            os.remove(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=".")
    p.add_argument("--config", default="configs/video_params.yaml")
    p.add_argument("--sequences_config", default="configs/sequences.yaml")
    p.add_argument("--max_frames", type=int, default=50)
    p.add_argument("--device", default=None)
    p.add_argument("--output", default="results/fps_benchmark.json")
    args = p.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(args.sequences_config) as f:
        seqs = yaml.safe_load(f)["sequences"]
    params_cfg = load_config(args.config)

    realtime = {
        "detector": "yolov8n",
        "reid": "osnet_x1_0",
        "mode": "detection",
        "standalone_reid": {"enabled": False},
    }
    realtime.update(params_cfg.get("baseline_original", {}))

    results = {"device": device, "max_frames": args.max_frames,
               "realtime_config": realtime, "per_video_fps": {}}

    for seq in seqs:
        name = seq["name"]
        seq_dir = os.path.join(args.data_root, seq["path"])
        if not os.path.isdir(seq_dir):
            print(f"SKIP {name}")
            continue
        fps = benchmark_sequence(seq_dir, realtime, device, args.max_frames)
        results["per_video_fps"][name] = fps
        print(f"{name}: {fps:.2f} FPS")

    avg = (sum(results["per_video_fps"].values()) /
           len(results["per_video_fps"])) if results["per_video_fps"] else 0
    results["avg_fps"] = avg
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Average: {avg:.2f} FPS -> {args.output}")


if __name__ == "__main__":
    main()
