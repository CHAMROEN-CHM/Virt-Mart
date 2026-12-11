#!/usr/bin/env python3
"""
extract_frames.py — Virtual Mart frame extraction

Reads every .mp4 in dataset_new/raw_videos/, saves one frame every N frames as a
.jpg, and splits each product's frames 80/10/10 into
dataset/images/{train,val,test}/.

The video filename (without extension) is used as the product class name:
    coca_cola.mp4  ->  coca_cola_0.jpg, coca_cola_10.jpg, ...

Usage (from inside the scripts/ directory):
    python extract_frames.py                 # every 10th frame
    python extract_frames.py --interval 5    # every 5th frame
    python extract_frames.py --seed 123      # different (but reproducible) split
    python extract_frames.py --video coca_cola.mp4   # only process one video
"""

import argparse
import random
import re
from pathlib import Path

import cv2

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# The script lives in Virt_Mart/scripts/, so the project root is one level up.
# Resolving from __file__ (not the current working directory) means the
# script works no matter where it is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_VIDEOS_DIR = DATASET_DIR / "raw_videos"
IMAGES_DIR = DATASET_DIR / "images"

# Split names and their ratios. "test" gets whatever is left after rounding,
# so no frame is ever dropped.
SPLITS = ("train", "val", "test")
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

# JPEG quality for saved frames (0-100).
JPEG_QUALITY = 95


def parse_args() -> argparse.Namespace:
    """Read optional command-line settings."""
    parser = argparse.ArgumentParser(description="Extract YOLO training frames from product videos.")
    parser.add_argument(
        "--interval", type=int, default=10,
        help="Save one frame every N frames (default: 10).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for the train/val/test shuffle, so splits are reproducible (default: 42).",
    )
    parser.add_argument(
        "--video", type=str, default=None,
        help="Only process this video file from raw_videos/ (e.g. coca_cola.mp4). "
             "If omitted, every .mp4 in raw_videos/ is processed.",
    )
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be at least 1")
    return args


def clear_previous_frames(product: str) -> None:
    """
    Delete frames left over from an earlier run of this product.

    Without this, re-running the script with a different seed or interval
    would leave old copies behind, and the same frame could end up in both
    train and val (data leakage). The regex makes sure that clearing
    "coca_cola" does not also delete "coca_cola_zero_*.jpg".
    """
    pattern = re.compile(rf"^{re.escape(product)}_\d+$")
    for split in SPLITS:
        for img in (IMAGES_DIR / split).glob(f"{product}_*.jpg"):
            if pattern.match(img.stem):
                img.unlink()


def extract_frames(video_path: Path, product: str, interval: int, staging_dir: Path) -> list[Path]:
    """
    Step 1: read the video and save every `interval`-th frame into staging_dir.

    Returns the list of saved image paths. Frames are named after their
    original frame number in the video: {product}_{frame_number}.jpg
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  WARNING: could not open {video_path.name}, skipping.")
        return []

    saved: list[Path] = []
    frame_number = 0

    while True:
        # Read the next frame; ok is False when the video ends (or is corrupt).
        ok, frame = cap.read()
        if not ok:
            break

        # Keep only one frame every `interval` frames.
        if frame_number % interval == 0:
            out_path = staging_dir / f"{product}_{frame_number}.jpg"
            if cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                saved.append(out_path)
            else:
                print(f"  WARNING: failed to write {out_path.name}")

        frame_number += 1

    cap.release()
    return saved


def split_frames(frames: list[Path], rng: random.Random) -> dict[str, list[Path]]:
    """
    Step 2: shuffle the frames and divide them 80 / 10 / 10.

    The split is done per product, so every class appears in train, val and
    test in the same proportions.
    """
    frames = frames[:]  # don't modify the caller's list
    rng.shuffle(frames)

    n = len(frames)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    return {
        "train": frames[:n_train],
        "val": frames[n_train:n_train + n_val],
        "test": frames[n_train + n_val:],  # remainder, absorbs rounding
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    # Decide which videos to process (before creating any folders, so a typo
    # in --video doesn't leave anything behind).
    if args.video:
        # Accept a bare filename (looked up in raw_videos/) or a path.
        video_path = Path(args.video)
        if not video_path.is_file():
            video_path = RAW_VIDEOS_DIR / video_path.name
        if not video_path.is_file():
            print(f"Video not found: {args.video} (looked in {RAW_VIDEOS_DIR})")
            raise SystemExit(1)
        videos = [video_path]
    else:
        # Find all product videos, sorted so the output order is predictable.
        videos = sorted(RAW_VIDEOS_DIR.glob("*.mp4"))
        if not videos:
            print(f"No .mp4 files found in {RAW_VIDEOS_DIR}")
            return

    # Make sure the output folders exist.
    for split in SPLITS:
        (IMAGES_DIR / split).mkdir(parents=True, exist_ok=True)

    # Temporary folder: frames are written here first, because we only know
    # how many frames a video yields (and therefore how to split them) after
    # reading it to the end. It lives inside images/ so moving files out of
    # it is a cheap rename on the same disk.
    staging_dir = IMAGES_DIR / "_staging"
    staging_dir.mkdir(exist_ok=True)

    totals = {split: 0 for split in SPLITS}
    per_product: dict[str, int] = {}

    try:
        for video_path in videos:
            # The filename (minus .mp4) is the class name.
            product = video_path.stem
            print(f"Processing: {video_path.name}")

            clear_previous_frames(product)

            # Step 1: extract frames into staging.
            frames = extract_frames(video_path, product, args.interval, staging_dir)
            print(f"Extracted: {len(frames)} frames")

            # Step 2: decide which frames go to which split.
            splits = split_frames(frames, rng)

            # Step 3: move each frame from staging into its split folder.
            for split, split_frames_list in splits.items():
                for img in split_frames_list:
                    img.rename(IMAGES_DIR / split / img.name)
                totals[split] += len(split_frames_list)

            per_product[product] = len(frames)
            print(
                f"Train: {len(splits['train'])} | "
                f"Val: {len(splits['val'])} | "
                f"Test: {len(splits['test'])}\n"
            )
    finally:
        # Clean up the staging folder (also runs if the script is interrupted).
        for leftover in staging_dir.glob("*"):
            leftover.unlink()
        staging_dir.rmdir()

    # Step 4: final summary.
    print("=" * 40)
    print("Frames per product:")
    for product, count in per_product.items():
        print(f"  {product}: {count}")
    print(
        f"\nTrain: {totals['train']} | Val: {totals['val']} | Test: {totals['test']}"
    )
    print(f"Done. Total frames: {sum(per_product.values())}")


if __name__ == "__main__":
    main()
