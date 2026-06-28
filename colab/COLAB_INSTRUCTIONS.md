# Google Colab Instructions

## Prerequisites

- Google account with Colab access
- GPU runtime (T4 recommended)
- Project archive: `DL-colab.zip` (code, configs, pre-computed metrics)

## Steps

1. Open [Google Colab](https://colab.research.google.com/)
2. **Runtime → Change runtime type → T4 GPU**
3. Upload `DL-colab.zip` via the **Files** sidebar (arrow icon)
4. **File → Open notebook** → `/content/DL/colab/Extended_DeepSORT_MOT.ipynb`  
   Or upload the notebook first, then run:

```python
!unzip -q /content/DL-colab.zip -d /content/DL
%cd /content/DL
```

5. Run all cells top to bottom
6. After the install cell: **Runtime → Restart session**, then continue from the model-list cell

## What the notebook runs

1. Extract project and install dependencies
2. Download six MOT sequences (~360 MB) if `videos/` is missing
3. Optional full evaluation (skipped when `results/summary_*.json` exist)
4. Component evaluation on MOT16-09
5. FPS benchmark for the real-time configuration
6. Overlay preview and printed metrics

## Evaluation sequences

TUD-Campus, TUD-Stadtmitte, KITTI-17, PETS09-S2L1, MOT16-09, MOT16-11

## Video data

Sequences are fetched from the shared Google Drive archive configured in `scripts/download_datasets.py` (`--datasets videos`).
