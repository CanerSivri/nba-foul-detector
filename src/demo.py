"""Live demo: detect basketball objects and player actions in an image or a folder.

Runs on: MacBook Air M2 for the presentation (MPS), also works on the desktop (CUDA)
or any CPU. Fully offline: weights and images are local, nothing is downloaded.

For each input image the script draws boxes with class names and confidences, saves
the result to --out, prints the detections grouped as airborne actions /
ground-contact actions / court objects, and opens the result in the default image
viewer (disable with --no-show).

Usage:
    python src/demo.py --weights weights/best.pt --source path/to/image.jpg --conf 0.25
    python src/demo.py --source demo_images/ --no-show
    python src/demo.py --source image.jpg --device cpu
"""

import argparse
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

GROUPS = {
    "Airborne action": ["player-jump-shot", "player-layup", "player-shot-block"],
    "Ground / contact action": ["player-fall", "player-screen", "player-dribble", "player"],
    "Court object / official": ["ball", "rim", "referee", "number"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Basketball object and action detection demo.")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "best.pt")
    p.add_argument("--source", type=Path, required=True, help="image file or folder of images")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--imgsz", type=int, default=1024, help="inference size (final model was trained at 1024)")
    # Set explicitly: the Ultralytics default changed between versions (0.7 -> 0.5), and the
    # MacBook may install a different version than the desktop. 0.5 was checked on the demo images.
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--device", default=None, help="override: 0 / cuda, mps, cpu (default: auto)")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "demo_outputs")
    p.add_argument("--no-show", action="store_true", help="save only, do not open the result")
    return p.parse_args()


def select_device(override: str | None) -> str:
    """CUDA if available, else Apple MPS, else CPU (unless overridden)."""
    if override:
        return override
    import torch

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def list_images(source: Path) -> list[Path]:
    if source.is_dir():
        images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    elif source.is_file():
        images = [source]
    else:
        raise SystemExit(f"Source not found: {source}")
    if not images:
        raise SystemExit(f"No images found in {source}")
    return images


def summarize(result) -> str:
    """Detections per group, e.g. 'Airborne action: player-jump-shot x1'."""
    counts = Counter(result.names[int(c)] for c in result.boxes.cls)
    lines = []
    for group, classes in GROUPS.items():
        found = [f"{c} x{counts[c]}" for c in classes if counts[c]]
        lines.append(f"  {group:<24} {', '.join(found) if found else '-'}")
    return "\n".join(lines)


def show(path: Path) -> None:
    """Open the saved image in the OS default viewer (Preview on macOS, Photos on Windows)."""
    from PIL import Image

    Image.open(path).show()


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")
    device = select_device(args.device)
    images = list_images(args.source)
    args.out.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    print(f"Model: {args.weights}  |  device: {device}  |  imgsz: {args.imgsz}  |  conf: {args.conf}  |  iou: {args.iou}")
    model = YOLO(args.weights)
    model.predict(images[0], imgsz=args.imgsz, device=device, verbose=False)  # warm-up (not timed)

    for img in images:
        t0 = time.perf_counter()
        result = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=device, verbose=False)[0]
        elapsed = (time.perf_counter() - t0) * 1000
        out_path = args.out / f"{img.stem}_pred.jpg"
        result.save(filename=str(out_path))

        # Ultralytics' stage timer does not wait for the Apple GPU, so its "inference" time is
        # misleading on MPS (~6 ms instead of ~140 ms); show it only on CUDA/CPU.
        model_ms = "" if device == "mps" else f" (inference {result.speed['inference']:.0f} ms)"
        print(f"\n{img.name}: {len(result.boxes)} detections in {elapsed:.0f} ms{model_ms}")
        print(summarize(result))
        print(f"  saved -> {out_path}")
        if not args.no_show:
            show(out_path)


if __name__ == "__main__":
    main()
