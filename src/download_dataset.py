"""Download the basketball-player-detection-2 dataset from Roboflow in YOLO format.

Runs on: desktop (training machine). Can also be used on the MacBook if needed.

The Roboflow API key is read from the ROBOFLOW_API_KEY environment variable
(or a local, git-ignored .env file). It is never printed or written anywhere.

After downloading, the script:
  1. checks that train/valid/test splits exist and are not empty,
  2. rewrites data.yaml with an absolute `path:` for this machine and relative
     split paths (the original export is kept as data.roboflow.yaml).

Usage:
    python src/download_dataset.py
    python src/download_dataset.py --version 9 --format yolov11 --out datasets

Why version 9: versions 12-20 remap all player-action classes to "player"
(5-6 classes); versions 10-11 add an empty placeholder class. Version 9 is the
only one with exactly the 11 project classes (same 1,398 images and split).
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Roboflow folder name -> key used in data.yaml
SPLITS = {"train": "train", "valid": "val", "test": "test"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download the Roboflow basketball dataset (YOLO format).")
    p.add_argument("--workspace", default="roboflow-jvuqo")
    p.add_argument("--project", default="basketball-player-detection-2")
    p.add_argument("--version", type=int, default=9, help="Roboflow dataset version number (9 = 11 classes)")
    p.add_argument("--format", default="yolov11", help="Roboflow export format (yolov11 or yolov8)")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "datasets", help="Parent folder for the dataset")
    p.add_argument("--force", action="store_true", help="Re-download even if the folder already exists")
    return p.parse_args()


def load_api_key() -> str:
    """Return the API key from the environment, falling back to a local .env file."""
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    env_file = PROJECT_ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "ROBOFLOW_API_KEY":
                key = value.strip().strip('"').strip("'")
    if not key:
        sys.exit("ERROR: ROBOFLOW_API_KEY is not set (environment variable or .env file).")
    return key


def count_split(split_dir: Path) -> tuple[int, int]:
    """Return (number of images, number of label files) in a split folder."""
    images = [f for f in (split_dir / "images").glob("*") if f.suffix.lower() in IMAGE_EXTS]
    labels = list((split_dir / "labels").glob("*.txt"))
    return len(images), len(labels)


def verify_and_fix(dataset_dir: Path) -> bool:
    """Check the splits and rewrite data.yaml. Returns True if all three splits are non-empty."""
    print(f"\nDataset folder: {dataset_dir}")
    all_ok = True
    for folder in SPLITS:
        split_dir = dataset_dir / folder
        if not (split_dir / "images").is_dir():
            print(f"  {folder:<6} MISSING")
            all_ok = False
            continue
        n_img, n_lbl = count_split(split_dir)
        status = "ok" if n_img > 0 else "EMPTY"
        print(f"  {folder:<6} images={n_img:<5} label files={n_lbl:<5} {status}")
        all_ok &= n_img > 0

    yaml_path = dataset_dir / "data.yaml"
    original = dataset_dir / "data.roboflow.yaml"
    if not original.exists():
        shutil.copy(yaml_path, original)  # keep Roboflow's version untouched
    cfg = yaml.safe_load(original.read_text(encoding="utf-8"))

    # Absolute dataset root for this machine + relative split paths.
    fixed = {"path": str(dataset_dir.resolve().as_posix())}
    for folder, key in SPLITS.items():
        if (dataset_dir / folder / "images").is_dir():
            fixed[key] = f"{folder}/images"
    fixed["nc"] = cfg["nc"]
    fixed["names"] = cfg["names"]
    yaml_path.write_text(yaml.safe_dump(fixed, sort_keys=False), encoding="utf-8")
    print(f"\nRewrote {yaml_path.name} (original kept as {original.name}):")
    print(yaml_path.read_text(encoding="utf-8"))
    return all_ok


def main() -> None:
    args = parse_args()
    dataset_dir = (args.out / f"{args.project}-v{args.version}").resolve()

    if dataset_dir.exists() and not args.force:
        print(f"Dataset already present at {dataset_dir} (use --force to re-download).")
    else:
        from roboflow import Roboflow  # imported here so --help works without roboflow

        args.out.mkdir(parents=True, exist_ok=True)
        rf = Roboflow(api_key=load_api_key())
        version = rf.workspace(args.workspace).project(args.project).version(args.version)
        version.download(args.format, location=str(dataset_dir), overwrite=True)

    if not verify_and_fix(dataset_dir):
        print("WARNING: at least one split is missing or empty. Do not create a test split "
              "without documenting it (see CLAUDE.md section 4).")
        sys.exit(1)
    print("All splits present and non-empty.")


if __name__ == "__main__":
    main()
