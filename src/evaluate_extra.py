"""Extra measurements for the final model, added after the main test evaluation (src/evaluate.py).

Neither command trains, tunes or changes the model; they only measure the frozen weights.

  speed   Batch-1 inference speed on another device (e.g. desktop CPU, MacBook M2 MPS).
          Appends a row to results/speed.csv (rows for other devices are kept).
          Runs on: any machine.

  clean   Leak-free test evaluation: the same model and settings as evaluate.py, but only on
          test images from video clips that have NO frames in the training split (clip = filename
          prefix before the frame number). Writes results/metrics_test_clean_*.csv/.tex and
          results/test_clean_info.json. Run it ONCE. Runs on: desktop (needs the dataset).

Usage:
    python src/evaluate_extra.py speed --device cpu
    python src/evaluate_extra.py speed --device mps          # MacBook M2 (needs the dataset or --images)
    python src/evaluate_extra.py speed --device mps --images demo_images
    python src/evaluate_extra.py clean --device 0
"""

import argparse
import json
import platform
import re
from pathlib import Path

import yaml

from evaluate import DEFAULT_DATA, IMAGE_EXTS, PROJECT_ROOT, measure_speed, metric_tables

# Roboflow filenames look like "<clip>-0012_jpg.rf.<hash>.jpg"; the clip is everything before "-<frame>_jpg".
CLIP_RE = re.compile(r"^(.*)-\d+_jpg\.rf\.")


def clip_of(path: Path) -> str:
    m = CLIP_RE.match(path.name)
    return m.group(1) if m else path.stem


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extra speed / leak-free evaluation of the final model.")
    p.add_argument("command", choices=["speed", "clean"])
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "best.pt")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--device", default="cpu")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--speed-images", type=int, default=100, help="images used for the speed measurement")
    p.add_argument("--images", type=Path, default=None,
                   help="speed only: folder of images to time (default: the test split)")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    return p.parse_args()


def split_dirs(data: Path) -> dict[str, Path]:
    cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    return {s: root / cfg[k] for s, k in (("train", "train"), ("valid", "val"), ("test", "test"))}


def run_speed(args, model) -> None:
    folder = args.images or split_dirs(args.data)["test"]
    images = list_images(folder)[: args.speed_images]
    assert images, f"No images in {folder}"
    print(f"Timing {len(images)} images from {folder} on device={args.device}")
    measure_speed(model, images, args.imgsz, args.device, args.out, append=True)


def run_clean(args, model) -> None:
    dirs = split_dirs(args.data)
    train_clips = {clip_of(p) for p in list_images(dirs["train"])}
    test_images = list_images(dirs["test"])
    clean = [p for p in test_images if clip_of(p) not in train_clips]
    test_clips = sorted({clip_of(p) for p in test_images})
    clean_clips = sorted({clip_of(p) for p in clean})
    leaked_clips = sorted(set(test_clips) - set(clean_clips))
    print(f"Test: {len(test_images)} images / {len(test_clips)} clips; "
          f"leak-free subset: {len(clean)} images / {len(clean_clips)} clips")

    # Ultralytics accepts a .txt list of image paths as a split; labels are found via images/ -> labels/.
    work = PROJECT_ROOT / "runs" / "detect" / "test_clean"
    work.mkdir(parents=True, exist_ok=True)
    list_file = work / "test_clean_images.txt"
    list_file.write_text("\n".join(str(p.resolve()) for p in clean) + "\n", encoding="utf-8")
    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    cfg["test"] = str(list_file.resolve())
    data_file = work / "data_test_clean.yaml"
    data_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    metrics = model.val(data=str(data_file), split="test", imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                        device=args.device, plots=False, project=str(work.parent), name="test_clean", exist_ok=True)
    metric_tables(metrics, len(clean), args.out, prefix="metrics_test_clean",
                  split_desc="the leak-free test subset (clips not in train)", label_tag="test_clean")

    import torch
    import ultralytics
    info = {
        "weights": str(args.weights.resolve().relative_to(PROJECT_ROOT)
                       if args.weights.resolve().is_relative_to(PROJECT_ROOT) else args.weights.name),
        "subset": "test images whose clip has no frame in train",
        "test_images": len(test_images), "test_clips": len(test_clips),
        "clean_images": len(clean), "clean_clips": clean_clips,
        "excluded_clips_shared_with_train": leaked_clips,
        "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou, "device": str(args.device),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "ultralytics": ultralytics.__version__},
    }
    (args.out / "test_clean_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nWrote metrics_test_clean_* and test_clean_info.json to {args.out}")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(args.weights)
    run_speed(args, model) if args.command == "speed" else run_clean(args, model)


if __name__ == "__main__":
    main()
