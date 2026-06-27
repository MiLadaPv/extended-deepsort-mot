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

## Recommended: evaluation video archive (Google Drive)

```bash
pip install gdown
gdown "https://drive.google.com/uc?id=1ujjjDlQZ6eEfdfWqJx-L_pgbJkSqRkU8" -O dlcv-final-project-videos.tar.gz
tar -xzf dlcv-final-project-videos.tar.gz
```

Or in one step:

```bash
python scripts/download_datasets.py --root . --datasets videos
```

All six sequences are extracted to `videos/` with official `gt/gt.txt` labels.

## Alternative: Baidu mirrors (no motchallenge.net)

PaddleDetection / Baidu CDN mirrors:

```bash
python scripts/download_datasets.py --root . --datasets MOT15 MOT16 MOT20
```

| Archive | Mirror | Size |
|---------|--------|------|
| MOT15 | `bj.bcebos.com` | ~1.3 GB |
| MOT16 | `bj.bcebos.com` | ~1.9 GB |
| MOT20 | `dataset.bj.bcebos.com` | ~5 GB |
| 2DMOT2015 (KITTI-17) | included in **MOT15** (Paddle) + GT from TrackEval | — |

KITTI-17 images come from `MOT15/train/KITTI-17`; ground truth from TrackEval.

## Full setup (mirrors + TrackEval GT)

```bash
python scripts/download_datasets.py --root . --datasets MOT15 MOT16
curl -L -o TrackEval_data.zip https://omnomnom.vision.rwth-aachen.de/data/TrackEval/data.zip
python -c "import zipfile; zipfile.ZipFile('TrackEval_data.zip').extractall('TrackEval')"
python scripts/setup_datasets.py
python scripts/run_all_experiments.py --data_root . --device cpu
```

## Official source (motchallenge.net)

```bash
python scripts/download_datasets.py --root .
```

Requires access to https://motchallenge.net (may need VPN in some regions).

## Manual download

1. [MOT15.zip](https://motchallenge.net/data/MOT15.zip) (~1.5 GB)
2. [MOT16.zip](https://motchallenge.net/data/MOT16.zip) (~1.9 GB)
3. [MOT20.zip](https://motchallenge.net/data/MOT20.zip) (~5 GB)
4. [2DMOT2015.zip](https://motchallenge.net/data/2DMOT2015.zip) (KITTI sequences)

Extract all archives into the repository root.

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

## Colab

Open `colab/Extended_DeepSORT_MOT.ipynb` with **GPU runtime** if local download is slow or blocked.

## Smoke test without MOT data

```bash
python scripts/create_synthetic_sequence.py
python run_extended.py --sequence_dir data/synthetic/MOT16-09-mini \
  --detector gt --reid osnet_x1_0 --eval --device cpu
```
