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


def update_report(baseline_path: str, extended_path: str, report_path: str):
    if not os.path.exists(baseline_path) or not os.path.exists(extended_path):
        print("Summary JSON not found, skipping report update")
        return
    with open(baseline_path) as f:
        base = json.load(f)
    with open(extended_path) as f:
        ext = json.load(f)
    lines = [
        "\n## 5. Результаты по видео (автоматически обновлено)\n",
        "| Видео | Baseline HOTA | Extended HOTA | Baseline FPS | Extended FPS |",
        "|-------|---------------|---------------|--------------|--------------|",
    ]
    all_videos = sorted(set(list(base.get("per_video_hota", {})) +
                            list(ext.get("per_video_hota", {}))))
    for v in all_videos:
        bh = base.get("per_video_hota", {}).get(v, 0)
        eh = ext.get("per_video_hota", {}).get(v, 0)
        bf = base.get("per_video_fps", {}).get(v, 0)
        ef = ext.get("per_video_fps", {}).get(v, 0)
        lines.append(f"| {v} | {bh:.4f} | {eh:.4f} | {bf:.2f} | {ef:.2f} |")
    lines.append(
        f"| **Среднее** | **{base.get('avg_hota', 0):.4f}** | "
        f"**{ext.get('avg_hota', 0):.4f}** | — | — |")
    with open(report_path, encoding="utf-8") as f:
        content = f.read()
    marker = "## 5. Результаты по видео"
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
    p.add_argument("--skip_overlays", action="store_true")
    p.add_argument("--skip_components", action="store_true")
    args = p.parse_args()

    device_args = []
    if args.device:
        device_args = ["--device", args.device]

    run([sys.executable, "evaluate_all.py", "--data_root", args.data_root,
         "--sequences_config", args.sequences_config,
         "--variant", "baseline"] + device_args +
        (["--max_frames", str(args.max_frames)] if args.max_frames else []),
        "Baseline evaluation")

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
