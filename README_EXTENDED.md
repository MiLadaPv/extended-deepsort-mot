# Extended DeepSORT — MOT Challenge Tracking

Extension of the original [DeepSORT](https://github.com/nwojke/deep_sort) with modern detectors, ReID models, instance segmentation, and standalone body ReID for MOT Challenge evaluation.

## Features

| Component | Models | Source |
|-----------|--------|--------|
| **Detection** | YOLOv8n/s, YOLOX-s/m, RT-DETR-R50 | Ultralytics, Megvii-BaseDetection, HuggingFace |
| **ReID (tracker)** | OSNet, OSNet-IBN, ResNet50, CLIP-ViT-B/32 | torchreid, torchvision, OpenAI CLIP |
| **Segmentation** | YOLOv8n/s-seg | Ultralytics |
| **Standalone ReID** | kNN + centroid DB, majority vote, conflict resolution | custom |

## Quick Start

```bash
pip install -r requirements-extended.txt

# Single sequence
python run_extended.py \
  --sequence_dir videos/MOT16-09 \
  --output_file results/extended/MOT16-09.txt \
  --eval

# All six sequences
python evaluate_all.py --data_root . --variant extended
python evaluate_all.py --data_root . --variant baseline

# Overlays (baseline vs extended)
python scripts/generate_overlays.py \
  --sequence_dir videos/MOT16-09 \
  --variant both

# Component evaluation (detector F1, ReID HOTA)
python evaluate_components.py --sequence_dir videos/MOT16-09
```

## Model Selection

```bash
python run_extended.py \
  --sequence_dir videos/MOT16-09 \
  --detector yolov8s \
  --reid osnet_ibn_x1_0 \
  --mode detection
```

Segmentation mode:

```bash
python run_extended.py \
  --sequence_dir videos/MOT16-11 \
  --detector yolov8n_seg \
  --mode segmentation
```

## Project Layout

```
deep_sort/              # Original tracker (unchanged)
models/                 # Detectors, ReID, segmentation
identity/               # Standalone body ReID
pipeline/               # ExtendedDeepSORT end-to-end
evaluation/             # HOTA, F1, clustering metrics
configs/                # Per-sequence parameters
scripts/                # Overlays, GT crop extraction
report/                 # Report and experiment logs
colab/                  # Google Colab notebook
```

## Evaluation Sequences

- TUD-Campus, TUD-Stadtmitte (MOT20)
- KITTI-17
- PETS09-S2L1 (MOT15)
- MOT16-09, MOT16-11 (MOT16)

Download instructions: `data/README.md` and `configs/sequences.yaml`.

## Colab

See [`colab/Extended_DeepSORT_MOT.ipynb`](colab/Extended_DeepSORT_MOT.ipynb) for the full GPU pipeline.

```bash
python scripts/run_all_experiments.py --data_root . --device cuda
```

## MOT Data

See [`data/README.md`](data/README.md) for download and layout setup.

## Smoke Test (no MOT download)

```bash
python scripts/create_synthetic_sequence.py
python scripts/run_all_experiments.py \
  --sequences_config configs/sequences_synthetic.yaml \
  --device cpu --max_frames 20
```

## Report

Full write-up: [`report/REPORT.md`](report/REPORT.md)

**PDF for submission** (keep Markdown as the editable source):

```bash
pip install -r requirements-report.txt
python scripts/export_report.py
```

Outputs: `report/REPORT.pdf` and `report/REPORT.html`. If PDF export fails, open the HTML in a browser and use **Print → Save as PDF**.

For a LaTeX-style layout, install [Pandoc](https://pandoc.org/) and run:

```bash
pandoc report/REPORT.md -o report/REPORT.pdf --pdf-engine=xelatex -V geometry:margin=2.5cm
```

## Original DeepSORT

Baseline with precomputed detections:

```bash
python deep_sort_app.py \
  --sequence_dir=./MOT16/test/MOT16-06 \
  --detection_file=./resources/detections/MOT16_POI_test/MOT16-06.npy
```

## License

Original DeepSORT code is GPL-3.0. Extensions follow the repository LICENSE.
