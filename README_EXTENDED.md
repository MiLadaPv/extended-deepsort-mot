# Extended DeepSORT — MOT Challenge Tracking

Расширение оригинального [DeepSORT](https://github.com/nwojke/deep_sort) современными детекторами, ReID-моделями, сегментацией и standalone body ReID для оценки на MOT Challenge.

## Возможности

| Компонент | Модели | Источник |
|-----------|--------|----------|
| **Detection** | YOLOv8n/s, YOLOX-s/m, RT-DETR-R50 | Ultralytics, Megvii-BaseDetection, HuggingFace |
| **ReID (tracker)** | OSNet, OSNet-IBN, ResNet50, CLIP-ViT-B/32 | torchreid, torchvision, OpenAI CLIP |
| **Segmentation** | YOLOv8n/s-seg | Ultralytics |
| **Standalone ReID** | kNN + centroid DB, majority vote, conflict resolution | custom |

## Быстрый старт

```bash
pip install -r requirements-extended.txt

# Один sequence
python run_extended.py \
  --sequence_dir MOT16/train/MOT16-09 \
  --output_file results/extended/MOT16-09.txt \
  --eval

# Все 6 видео
python evaluate_all.py --data_root . --variant extended
python evaluate_all.py --data_root . --variant baseline

# Оверлеи (original vs best)
python scripts/generate_overlays.py \
  --sequence_dir MOT16/train/MOT16-09 \
  --variant both

# Покомпонентная оценка (F1 детектора, ReID HOTA)
python evaluate_components.py --sequence_dir MOT16/train/MOT16-09
```

## Выбор моделей

```bash
python run_extended.py \
  --sequence_dir MOT16/train/MOT16-09 \
  --detector yolov8s \
  --reid osnet_ibn_x1_0 \
  --mode detection
```

Сегментация вместо детекции:

```bash
python run_extended.py \
  --sequence_dir MOT16/train/MOT16-11 \
  --detector yolov8n_seg \
  --mode segmentation
```

## Структура проекта

```
deep_sort/              # Оригинальный трекер (без изменений)
models/                 # Детекторы, ReID, сегментация
identity/               # Standalone body ReID
pipeline/               # ExtendedDeepSORT end-to-end
evaluation/             # HOTA, F1, clustering metrics
configs/                # Параметры по видео
scripts/                # Оверлеи, извлечение GT crops
report/                 # Отчёт и таблицы экспериментов
colab/                  # Google Colab notebook
```

## Тестовые видео

- TUD-Campus, TUD-Stadtmitte (MOT20)
- KITTI-17
- PETS09-S2L1 (MOT15)
- MOT16-09, MOT16-11 (MOT16)

Скачайте датасеты с [MOT Challenge](https://motchallenge.net/) и разместите согласно `configs/sequences.yaml`.

## Colab

См. [`colab/Extended_DeepSORT_MOT.ipynb`](colab/Extended_DeepSORT_MOT.ipynb) — полный пайплайн с GPU.

```bash
# На Colab после скачивания данных:
python scripts/run_all_experiments.py --data_root . --device cuda
```

## Данные MOT

См. [`data/README.md`](data/README.md) — скачивание и проверка 6 видео.

## Быстрая проверка без датасета

```bash
python scripts/create_synthetic_sequence.py
python scripts/run_all_experiments.py \
  --sequences_config configs/sequences_synthetic.yaml \
  --device cpu --max_frames 20
```

## Отчёт

Детальный отчёт: [`report/REPORT.md`](report/REPORT.md)

## Оригинальный DeepSORT

Базовый запуск с предвычисленными детекциями:

```bash
python deep_sort_app.py \
  --sequence_dir=./MOT16/test/MOT16-06 \
  --detection_file=./resources/detections/MOT16_POI_test/MOT16-06.npy
```

## Лицензия

Оригинальный код DeepSORT — GPL-3.0. Расширения — см. LICENSE.
