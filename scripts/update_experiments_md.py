#!/usr/bin/env python3
"""Refresh report/experiments.md from component eval JSON files."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_component(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def fmt_detectors(dets: dict) -> list[str]:
    rows = ["| Detector | Precision | Recall | F1 |",
            "|----------|-----------|--------|-----|"]
    for name in sorted(dets):
        m = dets[name]
        if "error" in m:
            continue
        rows.append(
            f"| {name} | {m.get('precision', 0):.3f} | "
            f"{m.get('recall', 0):.3f} | {m.get('f1', 0):.3f} |")
    return rows


def fmt_reid(reid: dict) -> list[str]:
    rows = ["| ReID | HOTA |", "|------|------|"]
    for name in sorted(reid):
        m = reid[name]
        if "error" in m:
            continue
        rows.append(f"| {name} | {m.get('HOTA', 0):.3f} |")
    return rows


def fmt_clustering(cl: dict) -> list[str]:
    if not cl:
        return []
    rows = ["| ReID | Fowlkes-Mallows | Silhouette | Calinski-Harabasz |",
            "|------|-----------------|------------|-------------------|"]
    for name in sorted(cl):
        m = cl[name]
        if "error" in m:
            continue
        rows.append(
            f"| {name} | {m.get('fowlkes_mallows', 0):.3f} | "
            f"{m.get('silhouette', 0):.3f} | {m.get('calinski_harabasz', 0):.1f} |")
    return rows


def main():
    comp_path = os.path.join(ROOT, "results", "components", "MOT16-09.json")
    base_path = os.path.join(ROOT, "results", "summary_baseline.json")
    ext_path = os.path.join(ROOT, "results", "summary_extended.json")
    fps_path = os.path.join(ROOT, "results", "fps_benchmark.json")

    comp = load_component(comp_path)
    with open(base_path) as f:
        base = json.load(f)
    with open(ext_path) as f:
        ext = json.load(f)

    lines = [
        "# Experiment Log",
        "",
        "## Tracking evaluation",
        "",
        "```bash",
        "python evaluate_all.py --data_root . --variant baseline",
        "python evaluate_all.py --data_root . --variant extended",
        "```",
        "",
        "## Baseline vs Extended (6 sequences)",
        "",
        "| Video | Baseline HOTA | Extended HOTA | Δ | Ext FPS |",
        "|-------|---------------|---------------|---|---------|",
    ]
    videos = sorted(set(base.get("per_video_hota", {})) |
                    set(ext.get("per_video_hota", {})))
    for v in videos:
        b = base["per_video_hota"].get(v, 0)
        e = ext["per_video_hota"].get(v, 0)
        fp = ext.get("per_video_fps", {}).get(v, 0)
        lines.append(f"| {v} | {b:.4f} | {e:.4f} | {e-b:+.4f} | {fp:.2f} |")
    lines.append(
        f"| **Average** | **{base.get('avg_hota', 0):.4f}** | "
        f"**{ext.get('avg_hota', 0):.4f}** | "
        f"**{ext.get('avg_hota', 0) - base.get('avg_hota', 0):+.4f}** | — |")
    lines += ["", "## Detector F1 (MOT16-09, 100 frames)", ""]
    lines += fmt_detectors(comp.get("detectors", {}))
    lines += ["", "## ReID tracker (GT bbox, SORT off, MOT16-09)", ""]
    lines += fmt_reid(comp.get("reid_tracker", {}))

    cl = comp.get("reid_clustering", {})
    if cl:
        lines += ["", "## Standalone ReID clustering (GT crops, MOT16-09)", ""]
        lines += fmt_clustering(cl)

    if os.path.isfile(fps_path):
        with open(fps_path) as f:
            fps = json.load(f)
        lines += [
            "",
            f"## Real-time FPS (`yolov8n` + `osnet_x1_0`, {fps.get('max_frames', 50)} frames)",
            "",
            f"Device: **{fps.get('device', '?')}**, average: **{fps.get('avg_fps', 0):.2f} FPS**",
            "",
            "| Video | FPS |",
            "|-------|-----|",
        ]
        for v, fp in sorted(fps.get("per_video_fps", {}).items()):
            lines.append(f"| {v} | {fp:.2f} |")

    out = os.path.join(ROOT, "report", "experiments.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Updated: {out}")


if __name__ == "__main__":
    main()
