# Experiment Log

## Tracking evaluation

```bash
python evaluate_all.py --data_root . --variant baseline
python evaluate_all.py --data_root . --variant extended
```

## Baseline vs Extended (6 sequences)

| Video | Baseline HOTA | Extended HOTA | Δ | Ext FPS |
|-------|---------------|---------------|---|---------|
| KITTI-17 | 0.7113 | 0.7163 | +0.0051 | 0.00 |
| MOT16-09 | 0.4982 | 0.5113 | +0.0132 | 0.41 |
| MOT16-11 | 0.5792 | 0.5833 | +0.0041 | 0.70 |
| PETS09-S2L1 | 0.8922 | 0.8956 | +0.0034 | 1.28 |
| TUD-Campus | 0.6994 | 0.7269 | +0.0275 | 0.00 |
| TUD-Stadtmitte | 0.8206 | 0.8279 | +0.0073 | 0.00 |
| **Average** | **0.7001** | **0.7102** | **+0.0101** | — |

## Detector F1 (MOT16-09, 100 frames)

| Detector | Precision | Recall | F1 |
|----------|-----------|--------|-----|
| gt | 0.000 | 0.000 | 0.000 |
| yolov8n | 0.747 | 0.500 | 0.599 |
| yolov8s | 0.807 | 0.533 | 0.642 |

## ReID tracker (GT bbox, SORT off, MOT16-09)

| ReID | HOTA |
|------|------|
| clip_vit_b32 | 0.995 |
| osnet_ibn_x1_0 | 0.993 |
| osnet_x1_0 | 0.995 |
| resnet50_reid | 0.996 |

## Standalone ReID clustering (GT crops, MOT16-09)

| ReID | Fowlkes-Mallows | Silhouette | Calinski-Harabasz |
|------|-----------------|------------|-------------------|
| osnet_ibn_x1_0 | 0.247 | 0.110 | 5.8 |
| osnet_x1_0 | 0.217 | 0.082 | 4.7 |
| resnet50_reid | 0.218 | 0.090 | 5.3 |

## Real-time FPS (`yolov8n` + `osnet_x1_0`, 25 frames)

Device: **cpu**, average: **2.17 FPS**

| Video | FPS |
|-------|-----|
| KITTI-17 | 2.52 |
| MOT16-09 | 1.13 |
| MOT16-11 | 1.19 |
| PETS09-S2L1 | 3.47 |
| TUD-Campus | 2.62 |
| TUD-Stadtmitte | 2.10 |
