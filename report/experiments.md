# Шаблон результатов — заполняется после evaluate_all.py

## Команды

```bash
python evaluate_all.py --data_root . --variant baseline
python evaluate_all.py --data_root . --variant extended
python evaluate_components.py --sequence_dir MOT16/train/MOT16-09 --max_frames 200
```

## Baseline vs Extended

| Video | Baseline HOTA | Extended HOTA | Δ | Ext FPS |
|-------|---------------|---------------|---|---------|
| TUD-Campus | | | | |
| TUD-Stadtmitte | | | | |
| KITTI-17 | | | | |
| PETS09-S2L1 | | | | |
| MOT16-09 | | | | |
| MOT16-11 | | | | |

## Detector F1 (пример MOT16-09)

| Detector | Precision | Recall | F1 |
|----------|-----------|--------|-----|
| yolov8n | | | |
| yolov8s | | | |
| yolox_s | | | |
| rtdetr_r50 | | | |

## ReID (GT bbox, Kalman off)

| ReID | HOTA |
|------|------|
| osnet_x1_0 | |
| osnet_ibn_x1_0 | |
| resnet50_reid | |
| clip_vit_b32 | |
