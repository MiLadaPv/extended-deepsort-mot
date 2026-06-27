#!/usr/bin/env python3
"""Verify submission artifacts for the MOT DeepSORT assignment."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEQUENCES = [
    "TUD-Campus", "TUD-Stadtmitte", "KITTI-17",
    "PETS09-S2L1", "MOT16-09", "MOT16-11",
]
errors, warnings = [], []


def ok(msg: str):
    print(f"  OK  {msg}")


def fail(msg: str):
    errors.append(msg)
    print(f"  FAIL  {msg}")


def warn(msg: str):
    warnings.append(msg)
    print(f"  WARN  {msg}")


def main():
    print("Submission verification\n")

    for path in ["report/REPORT.pdf", "report/REPORT.md",
                 "colab/Extended_DeepSORT_MOT.ipynb",
                 "identity/standalone_reid.py"]:
        if os.path.isfile(os.path.join(ROOT, path)):
            ok(path)
        else:
            fail(f"Missing {path}")

    base = os.path.join(ROOT, "results", "summary_baseline.json")
    ext = os.path.join(ROOT, "results", "summary_extended.json")
    if os.path.isfile(base) and os.path.isfile(ext):
        with open(base) as f:
            b = json.load(f)
        with open(ext) as f:
            e = json.load(f)
        ok("summary_baseline.json + summary_extended.json")
        for v in SEQUENCES:
            bh = b.get("per_video_hota", {}).get(v)
            eh = e.get("per_video_hota", {}).get(v)
            if bh is None or eh is None:
                fail(f"Missing HOTA for {v}")
            elif eh <= bh:
                fail(f"Extended HOTA not above baseline on {v}: {eh:.4f} vs {bh:.4f}")
            else:
                ok(f"{v}: extended {eh:.4f} > baseline {bh:.4f}")
    else:
        fail("Missing summary JSON files")

    comp = os.path.join(ROOT, "results", "components", "MOT16-09.json")
    if os.path.isfile(comp):
        ok("Component eval MOT16-09.json")
    else:
        warn("Missing results/components/MOT16-09.json")

    for v in SEQUENCES:
        for variant in ("original", "extended"):
            p = os.path.join(ROOT, "overlays", f"{v}_{variant}.mp4")
            if os.path.isfile(p) and os.path.getsize(p) > 1000:
                ok(f"overlay {v}_{variant}.mp4")
            else:
                fail(f"Missing or empty overlay {v}_{variant}.mp4")

    junk = [
        "overlays/MOT16-09-mini_original.mp4",
        "overlays/MOT16-09-mini_extended.mp4",
        "data/synthetic",
        "results/test",
    ]
    for j in junk:
        if os.path.exists(os.path.join(ROOT, j)):
            warn(f"Remove junk before submit: {j}")

    fps = os.path.join(ROOT, "results", "fps_benchmark.json")
    if os.path.isfile(fps):
        ok("fps_benchmark.json")
    else:
        warn("Run: python scripts/benchmark_fps.py")

    print()
    if errors:
        print(f"FAILED ({len(errors)} issues)")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print("All required checks passed.")
    if warnings:
        print(f"Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"  - {w}")


if __name__ == "__main__":
    main()
