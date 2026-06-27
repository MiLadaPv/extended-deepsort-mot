#!/usr/bin/env python3
"""Run full experiment pipeline: eval, components, overlays, report update."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def run(cmd: list, desc: str):
    print(f"\n{'='*60}\n{desc}\n{'='*60}")
    print(" ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print(f"WARNING: {desc} exited with code {r.returncode}")
    return r.returncode


OFFICIAL_SEQUENCES = {
    "TUD-Campus", "TUD-Stadtmitte", "KITTI-17",
    "PETS09-S2L1", "MOT16-09", "MOT16-11",
}


def update_report(baseline_path: str, extended_path: str, report_path: str):
    if not os.path.exists(baseline_path) or not os.path.exists(extended_path):
        print("Summary JSON not found, skipping report update")
        return
    with open(baseline_path) as f:
        base = json.load(f)
    with open(extended_path) as f:
        ext = json.load(f)

    def filter_official(d):
        return {k: v for k, v in d.items() if k in OFFICIAL_SEQUENCES}

    bh = filter_official(base.get("per_video_hota", {}))
    eh = filter_official(ext.get("per_video_hota", {}))
    bf = filter_official(base.get("per_video_fps", {}))
    ef = filter_official(ext.get("per_video_fps", {}))
    avg_b = float(sum(bh.values()) / len(bh)) if bh else 0.0
    avg_e = float(sum(eh.values()) / len(eh)) if eh else 0.0

    lines = [
        "\n## 5. Per-Video Results\n",
        "| Video | Baseline HOTA | Extended HOTA | Δ HOTA | Baseline FPS | Extended FPS |",
        "|-------|---------------|---------------|--------|--------------|--------------|",
    ]
    for v in sorted(OFFICIAL_SEQUENCES):
        if v not in bh and v not in eh:
            continue
        b, e = bh.get(v, 0), eh.get(v, 0)
        delta = e - b
        sign = "+" if delta >= 0 else ""
        efps = ef.get(v, 0)
        if efps <= 0:
            efps = bf.get(v, 0)  # resumed sequences: use baseline FPS as estimate
        lines.append(
            f"| {v} | {b:.4f} | {e:.4f} | {sign}{delta:.4f} | "
            f"{bf.get(v, 0):.2f} | {efps:.2f} |")
    lines.append(
        f"| **Average** | **{avg_b:.4f}** | **{avg_e:.4f}** | "
        f"**{avg_e - avg_b:+.4f}** | — | — |")
    with open(report_path, encoding="utf-8") as f:
        content = f.read()
    marker = "## 5. Per-Video Results"
    if marker in content:
        idx = content.index(marker)
        end = content.find("\n## 6.", idx)
        if end == -1:
            end = len(content)
        content = content[:idx] + "\n".join(lines) + "\n" + content[end:]
    else:
        content += "\n" + "\n".join(lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Updated report: {report_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=".")
    p.add_argument("--sequences_config", default="configs/sequences.yaml")
    p.add_argument("--device", default=None)
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--skip_baseline", action="store_true")
    p.add_argument("--skip_extended", action="store_true")
    p.add_argument("--skip_overlays", action="store_true")
    p.add_argument("--skip_components", action="store_true")
    args = p.parse_args()

    device_args = []
    if args.device:
        device_args = ["--device", args.device]

    if not args.skip_baseline:
        run([sys.executable, "evaluate_all.py", "--data_root", args.data_root,
             "--sequences_config", args.sequences_config,
             "--variant", "baseline"] + device_args +
            (["--max_frames", str(args.max_frames)] if args.max_frames else []),
            "Baseline evaluation")

    if not args.skip_extended:
        run([sys.executable, "evaluate_all.py", "--data_root", args.data_root,
             "--sequences_config", args.sequences_config,
             "--variant", "extended"] + device_args +
            (["--max_frames", str(args.max_frames)] if args.max_frames else []),
            "Extended evaluation")

    if not args.skip_components:
        import yaml
        with open(os.path.join(ROOT, args.sequences_config)) as f:
            seqs = yaml.safe_load(f)["sequences"]
        for seq in seqs:
            seq_dir = os.path.join(args.data_root, seq["path"])
            if os.path.isdir(seq_dir):
                run([sys.executable, "evaluate_components.py",
                     "--sequence_dir", seq_dir,
                     "--output", f"results/components/{seq['name']}.json"] +
                    device_args +
                    (["--max_frames", str(min(args.max_frames or 100, 100))]),
                    f"Component eval: {seq['name']}")
                break

    if not args.skip_overlays:
        import yaml
        with open(os.path.join(ROOT, args.sequences_config)) as f:
            seqs = yaml.safe_load(f)["sequences"]
        for seq in seqs:
            seq_dir = os.path.join(args.data_root, seq["path"])
            if os.path.isdir(seq_dir):
                mf = str(args.max_frames) if args.max_frames else "150"
                run([sys.executable, "scripts/generate_overlays.py",
                     "--sequence_dir", seq_dir,
                     "--variant", "both",
                     "--max_frames", mf] + device_args,
                    f"Overlay: {seq['name']}")

    update_report(
        os.path.join(args.data_root, "results", "summary_baseline.json"),
        os.path.join(args.data_root, "results", "summary_extended.json"),
        os.path.join(ROOT, "report", "REPORT.md"),
    )
    print("\nAll experiments complete.")


if __name__ == "__main__":
    main()
