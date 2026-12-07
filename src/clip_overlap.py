"""Count video clips per split and the clips shared between splits (dataset filenames only).

Runs on: desktop (needs the downloaded dataset). No model, no inference: it only reads the
image filenames in train/valid/test and groups them by clip. The clip rule is the same as
in src/evaluate_extra.py: Roboflow filenames look like "<clip>-0012_jpg.rf.<hash>.jpg", and
the clip is everything before "-<frame>_jpg".

Writes results/clip_overlap.csv with one row per clip:
    clip, train_images, valid_images, test_images, splits, shared_with_train
and a summary block printed to the console. The presentation leakage slide reads this file.

Usage:
    python src/clip_overlap.py
    python src/clip_overlap.py --data datasets/basketball-player-detection-2-v9/data.yaml
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "basketball-player-detection-2-v9" / "data.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "valid", "test"]

# Same rule as CLIP_RE in src/evaluate_extra.py (kept here so this script needs no model imports).
CLIP_RE = re.compile(r"^(.*)-\d+_jpg\.rf\.")


def clip_of(name: str) -> str:
    m = CLIP_RE.match(name)
    return m.group(1) if m else Path(name).stem


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clips per split and clips shared between splits.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="dataset data.yaml")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "clip_overlap.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or args.data.parent)
    folders = {"train": cfg["train"], "valid": cfg["val"], "test": cfg["test"]}

    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        folder = root / folders[split]
        if not folder.is_dir():
            raise SystemExit(f"Missing split folder: {folder}")
        for p in folder.iterdir():
            if p.suffix.lower() in IMAGE_EXTS:
                counts.setdefault(clip_of(p.name), dict.fromkeys(SPLITS, 0))[split] += 1

    rows = []
    for clip, c in sorted(counts.items()):
        present = [s for s in SPLITS if c[s]]
        rows.append({"clip": clip, "train_images": c["train"], "valid_images": c["valid"],
                     "test_images": c["test"], "splits": "+".join(present),
                     "shared_with_train": bool(c["train"]) and len(present) > 1})
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    # Console summary
    print(f"Unique clips: {len(df)}")
    for split in SPLITS:
        col = f"{split}_images"
        print(f"  {split:<5}: {int((df[col] > 0).sum())} clips, {int(df[col].sum())} images")
    for split in ["valid", "test"]:
        col = f"{split}_images"
        shared = df[(df[col] > 0) & (df["train_images"] > 0)]
        print(f"  {split} clips that also have frames in train: {len(shared)} "
              f"({int(shared[col].sum())} of {int(df[col].sum())} {split} images)")
        for _, r in shared.iterrows():
            print(f"    {r['clip']}: train {r['train_images']}, {split} {r[col]}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
