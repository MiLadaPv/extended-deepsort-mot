# MOT Challenge Data Setup

## Required sequences

| Video | Path after extract |
|-------|-------------------|
| TUD-Campus | `MOT20/train/TUD-Campus` |
| TUD-Stadtmitte | `MOT20/train/TUD-Stadtmitte` |
| KITTI-17 | `2DMOT2015/train/KITTI-17` |
| PETS09-S2L1 | `MOT15/train/PETS09-S2L1` |
| MOT16-09 | `MOT16/train/MOT16-09` |
| MOT16-11 | `MOT16/train/MOT16-11` |

## Рекомендуемый способ: Google Drive (коллеги)

```bash
pip install gdown
gdown "https://drive.google.com/uc?id=1ujjjDlQZ6eEfdfWqJx-L_pgbJkSqRkU8" -O dlcv-final-project-videos.tar.gz
tar -xzf dlcv-final-project-videos.tar.gz
```

Или одной командой:

```bash
python scripts/download_datasets.py --root . --datasets colleague
```

Все 6 видео окажутся в `videos/` с официальной разметкой `gt/gt.txt`.

## Альтернатива: зеркала Baidu (без motchallenge.net)

Зеркала PaddleDetection / Baidu CDN — работают из РФ:

```bash
python scripts/download_datasets.py --root . --datasets MOT15 MOT16 MOT20
```

| Архив | Зеркало | Размер |
|-------|---------|--------|
| MOT15 | `bj.bcebos.com` | ~1.3 GB |
| MOT16 | `bj.bcebos.com` | ~1.9 GB |
| MOT20 | `dataset.bj.bcebos.com` | ~5 GB |
| 2DMOT2015 (KITTI-17) | входит в **MOT15** (Paddle) + GT из TrackEval | — |

**KITTI-17** уже настроен: картинки из `MOT15/train/KITTI-17`, разметка из TrackEval.

## Полная настройка (один раз)

```bash
python scripts/download_datasets.py --root . --datasets MOT15 MOT16
curl -L -o TrackEval_data.zip https://omnomnom.vision.rwth-aachen.de/data/TrackEval/data.zip
python -c "import zipfile; zipfile.ZipFile('TrackEval_data.zip').extractall('TrackEval')"
python scripts/setup_datasets.py
python scripts/run_all_experiments.py --data_root . --device cpu
```

## Official (motchallenge.net — может не открываться)

```bash
python scripts/download_datasets.py --root .
```

Requires access to https://motchallenge.net (may need VPN from some regions).

## Manual download

1. [MOT15.zip](https://motchallenge.net/data/MOT15.zip) (~1.5 GB)
2. [MOT16.zip](https://motchallenge.net/data/MOT16.zip) (~1.9 GB)
3. [MOT20.zip](https://motchallenge.net/data/MOT20.zip) (~5 GB)
4. [2DMOT2015.zip](https://motchallenge.net/data/2DMOT2015.zip) (KITTI sequences)

Extract all archives into the repository root (`d:\DL`).

## Verify

```bash
python -c "
import os, yaml
with open('configs/sequences.yaml') as f:
    for s in yaml.safe_load(f)['sequences']:
        p = s['path']
        ok = os.path.isdir(p)
        print('OK' if ok else 'MISSING', p)
"
```

## Colab (recommended if local download fails)

Open `colab/Extended_DeepSORT_MOT.ipynb` with **GPU runtime** — datasets download from Colab servers.

## Smoke test without MOT data

```bash
python scripts/create_synthetic_sequence.py
python run_extended.py --sequence_dir data/synthetic/MOT16-09-mini \
  --detector gt --reid osnet_x1_0 --eval --device cpu
```
