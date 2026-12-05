"""Train a YOLO detector on the basketball dataset.

Runs on: desktop (RTX 5070, CUDA). Do not train on the MacBook.

Reads training settings from a YAML config (default configs/train_config.yaml),
applies any command-line overrides, fine-tunes a COCO pre-trained YOLO model and
writes, next to the usual Ultralytics outputs in runs/detect/<name>/:
  run_info.json   package versions, GPU, final settings and wall-clock training time

Validation split = early stopping / model selection. The test split is NOT used here
(see src/evaluate.py).

Usage:
    python src/train.py                                   # baseline from the config
    python src/train.py --imgsz 960 --name y11s_960_e100  # override selected settings
    python src/train.py --epochs 2 --name timing_test --exist-ok   # quick timing run
"""

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "train_config.yaml"
PATH_KEYS = ("data", "project")  # config values resolved against the project root


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLO on the basketball dataset.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="training config YAML")
    # Optional overrides (None = keep the config value).
    p.add_argument("--model", help="weights to start from, e.g. yolo11s.pt, yolo11m.pt, yolov8s.pt")
    p.add_argument("--data", help="dataset data.yaml")
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--batch", type=float, help="batch size (-1 = auto, 0<x<1 = GPU memory fraction)")
    p.add_argument("--device", help="0 (CUDA), cpu, mps")
    p.add_argument("--workers", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--fraction", type=float, help="fraction of the training set to use (timing tests)")
    p.add_argument("--name", help="run name, e.g. y11s_640_e100")
    p.add_argument("--exist-ok", action="store_true", help="allow overwriting an existing run folder")
    return p.parse_args()


def build_train_args(args: argparse.Namespace) -> tuple[str, dict]:
    """Merge config file and CLI overrides; return (model weights, train kwargs)."""
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    overrides = {k: v for k, v in vars(args).items() if k not in ("config", "exist_ok") and v is not None}
    if "batch" in overrides and float(overrides["batch"]).is_integer():
        overrides["batch"] = int(overrides["batch"])
    cfg.update(overrides)
    if args.exist_ok:
        cfg["exist_ok"] = True

    for key in PATH_KEYS:
        if key in cfg and not Path(cfg[key]).is_absolute():
            cfg[key] = str(PROJECT_ROOT / cfg[key])

    model_weights = cfg.pop("model")
    return model_weights, cfg


def environment_info() -> dict:
    """Versions and hardware, recorded for the report."""
    import torch
    import ultralytics

    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if torch.cuda.is_available():
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
    return info


def main() -> None:
    args = parse_args()
    model_weights, train_args = build_train_args(args)

    from ultralytics import YOLO  # imported here so --help stays fast

    env = environment_info()
    print(f"Model: {model_weights}")
    print(f"Environment: {json.dumps(env)}")
    print(f"Train args: {json.dumps(train_args, indent=2)}")

    model = YOLO(model_weights)
    started = datetime.now()
    t0 = time.perf_counter()
    model.train(**train_args)
    duration_s = time.perf_counter() - t0

    save_dir = Path(model.trainer.save_dir)
    epochs_done = model.trainer.epoch + 1
    run_info = {
        "model": model_weights,
        "train_args": train_args,
        "environment": env,
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "training_time_s": round(duration_s, 1),
        "training_time_h": round(duration_s / 3600, 3),
        "epochs_completed": epochs_done,
        "best_weights": str(save_dir / "weights" / "best.pt"),
    }
    (save_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(f"\nTraining finished in {duration_s / 60:.1f} min ({epochs_done} epochs). Run info: {save_dir / 'run_info.json'}")


if __name__ == "__main__":  # required on Windows (DataLoader multiprocessing)
    main()
