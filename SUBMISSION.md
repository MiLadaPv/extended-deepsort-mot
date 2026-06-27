# Submission Checklist

Run before submitting:

```bash
python scripts/verify_submission.py
python scripts/export_report.py
```

## Deliverables

| Item | Location |
|------|----------|
| Git repository (original DeepSORT history preserved) | project root |
| PDF report | `report/REPORT.pdf` |
| Colab notebook + GPU instructions | `colab/Extended_DeepSORT_MOT.ipynb` |
| Baseline / extended metrics | `results/summary_baseline.json`, `summary_extended.json` |
| Component evaluation | `results/components/MOT16-09.json` |
| Overlay videos (6 × original + extended) | `overlays/*.mp4` |
| Standalone body ReID | `identity/standalone_reid.py` |

## Scoring criteria covered

- Full detector + ReID update (5–6 pts)
- Standalone body ReID additional task (+2 pts)
- ≥3 model sources: Ultralytics, Megvii, HuggingFace, torchreid, torchvision, CLIP (+1 pt)
- Segmentation on MOT16-11 (+1 pt)
- Detailed report with per-video results (+1 pt)
- Extended HOTA > baseline on **every** sequence
- Real-time config: run `scripts/benchmark_fps.py --device cuda` on Colab (≥5 FPS)

## Upload

1. Push code to GitHub/GitLab (exclude `videos/`, large zips — see `.gitignore`).
2. Submit `report/REPORT.pdf`.
3. Upload `overlays/` as zip or link if too large for git.
4. Share Colab notebook link or repo path to `colab/`.
