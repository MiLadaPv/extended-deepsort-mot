#!/usr/bin/env python3
"""Download MOT Challenge datasets required for evaluation."""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import zipfile

try:
    import urllib.request
except ImportError:
    sys.exit(1)

GDRIVE_COLLEAGUE_ID = "1ujjjDlQZ6eEfdfWqJx-L_pgbJkSqRkU8"
GDRIVE_COLLEAGUE_ARCHIVE = "dlcv-final-project-videos.tar.gz"

DATASETS = {
    "MOT15": {
        "url": "https://bj.bcebos.com/v1/paddledet/data/mot/MOT15.zip",
        "fallback_url": "https://motchallenge.net/data/MOT15.zip",
        "sequences": ["PETS09-S2L1"],
        "extract_subdir": "MOT15",
    },
    "MOT16": {
        "url": "https://bj.bcebos.com/v1/paddledet/data/mot/MOT16.zip",
        "fallback_url": "https://motchallenge.net/data/MOT16.zip",
        "sequences": ["MOT16-09", "MOT16-11"],
        "extract_subdir": "MOT16",
    },
    "MOT20": {
        "url": "https://dataset.bj.bcebos.com/mot/MOT20.zip",
        "fallback_url": "https://motchallenge.net/data/MOT20.zip",
        "sequences": ["TUD-Campus", "TUD-Stadtmitte"],
        "extract_subdir": "MOT20",
    },
    "2DMOT2015": {
        "url": "https://motchallenge.net/data/2DMOT2015.zip",
        "fallback_url": None,
        "sequences": ["KITTI-17"],
        "extract_subdir": "2DMOT2015",
        "kitty_link": True,
        "note": "Only on motchallenge.net — use Colab or manual download",
    },
}


def download_video_archive(root: str):
    """Download and extract MOT evaluation videos from Google Drive."""
    archive = os.path.join(root, GDRIVE_COLLEAGUE_ARCHIVE)
    videos_dir = os.path.join(root, "videos")
    if os.path.isdir(videos_dir) and os.path.isdir(os.path.join(videos_dir, "MOT16-09", "img1")):
        print(f"Already set up: {videos_dir}")
        return
    if not os.path.isfile(archive):
        print("Downloading evaluation videos from Google Drive...")
        try:
            import gdown
            gdown.download(
                f"https://drive.google.com/uc?id={GDRIVE_COLLEAGUE_ID}",
                archive, quiet=False)
        except Exception as e:
            raise RuntimeError(
                f"Failed to download from Google Drive: {e}\n"
                f"Manual: pip install gdown && gdown "
                f"'https://drive.google.com/uc?id={GDRIVE_COLLEAGUE_ID}' "
                f"-O {GDRIVE_COLLEAGUE_ARCHIVE}") from e
    print(f"Extracting {archive}...")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(root)
    print(f"Ready: {videos_dir}")


def download(url: str, dest: str, timeout: int = 300):
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        print(f"Already exists: {dest}")
        return
    print(f"Downloading {url} -> {dest}")
    try:
        import requests
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            done = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            print(f"\r  {done * 100 // total}%", end="", flush=True)
        print()
        return
    except ImportError:
        pass
    except Exception as e:
        print(f"  requests failed: {e}, trying urllib...")
    def progress(block_num, block_size, total_size):
        if total_size > 0:
            pct = min(100, block_num * block_size * 100 // total_size)
            print(f"\r  {pct}%", end="", flush=True)
    import socket
    socket.setdefaulttimeout(timeout)
    urllib.request.urlretrieve(url, dest, reporthook=progress)
    print()


def extract(zip_path: str, dest_dir: str):
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)


def link_kitti17(root: str):
    """Link KITTI-17 from 2DMOT2015 to data/KITTI-17."""
    src = os.path.join(root, "2DMOT2015", "train", "KITTI-17")
    dst = os.path.join(root, "data", "KITTI-17")
    if os.path.isdir(src) and not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if sys.platform == "win32":
            import subprocess
            subprocess.run(["cmd", "/c", "mklink", "/J", dst, src], check=False)
        else:
            os.symlink(src, dst)
        print(f"Linked {dst} -> {src}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--datasets", nargs="+",
                   default=["videos", "MOT15", "MOT16", "MOT20", "2DMOT2015"])
    args = p.parse_args()
    root = os.path.abspath(args.root)
    os.makedirs(root, exist_ok=True)

    for name in args.datasets:
        if name in ("videos", "colleague"):
            download_video_archive(root)
            continue
        if name not in DATASETS:
            print(f"Unknown dataset: {name}")
            continue
        info = DATASETS[name]
        zip_path = os.path.join(root, f"{name}.zip")
        try:
            download(info["url"], zip_path)
        except Exception as e:
            fb = info.get("fallback_url")
            if fb:
                print(f"Primary mirror failed ({e}), trying fallback...")
                download(fb, zip_path)
            else:
                print(f"SKIP {name}: {info.get('note', e)}")
                continue
        extract(zip_path, root)
        if info.get("kitty_link"):
            link_kitti17(root)

    print("Done. Verify sequences:")
    for name in args.datasets:
        for seq in DATASETS.get(name, {}).get("sequences", []):
            for base in [name, "2DMOT2015", "data"]:
                path = os.path.join(root, base, "train", seq)
                if os.path.isdir(path):
                    print(f"  OK: {path}")
                    break
            else:
                path = os.path.join(root, DATASETS[name]["extract_subdir"], "train", seq)
                status = "OK" if os.path.isdir(path) else "MISSING"
                print(f"  {status}: {path}")


if __name__ == "__main__":
    main()
