# Running on Google Colab

## Quick start

1. Open [Google Colab](https://colab.research.google.com/)
2. **File → Upload notebook** → select `colab/Extended_DeepSORT_MOT.ipynb`
3. **Runtime → Change runtime type → GPU (T4)**
4. Run all cells in order

## Upload the full project

1. Zip the project folder (exclude large `MOT16.zip` / `MOT15.zip` archives if present)
2. In Colab: **Files → Upload** → upload the zip
3. Extract: `!unzip -q your-project.zip && %cd your-project`
4. Open the notebook from `colab/`

## What the notebook does

1. Installs dependencies (`requirements-extended.txt`)
2. Downloads the six evaluation sequences from Google Drive:
   ```
   gdown ... dlcv-final-project-videos.tar.gz
   tar -xzf dlcv-final-project-videos.tar.gz
   ```
3. Runs `python scripts/run_all_experiments.py --device cuda` (~30–60 min)
4. Displays `results/summary_*.json` and overlay videos

## Video archive link

https://drive.google.com/file/d/1ujjjDlQZ6eEfdfWqJx-L_pgbJkSqRkU8/view?usp=sharing
