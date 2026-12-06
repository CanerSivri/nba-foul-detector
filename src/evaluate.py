"""Final evaluation of the selected model on the TEST split.

Runs on: desktop (RTX 5070). Run this ONCE for the final model; the test split is
never used for training, model selection or tuning.

Writes to --out (default results/):
  metrics_per_class.csv / .tex   class, test images, instances, P, R, F1, mAP@0.5, mAP@0.5:0.95
  metrics_overall.csv / .tex     mean P, mean R, F1, mAP@0.5, mAP@0.5:0.95
  metrics_by_group.csv / .tex    airborne vs ground/contact vs objects/officials (mean of class metrics)
  confusion_matrix.png           normalized confusion matrix (+ confusion_matrix_raw.png)
  PR_curve.png, F1_curve.png, P_curve.png, R_curve.png
  speed.csv                      inference time per image (batch 1, after warm-up)
  per_image_stats.csv            TP / FP / FN per test image at the demo confidence
  sample_predictions/good/       best-detected test images (left: ground truth, right: prediction)
  sample_predictions/failure/    worst-detected test images (same layout)
  test_eval_info.json            settings, versions, device

Metrics follow CLAUDE.md section 7: conf=0.001, iou=0.6 for mAP. Per-class P/R are
Ultralytics' values at the confidence that maximizes mean F1. F1 = 2PR/(P+R).

Usage:
    python src/evaluate.py
    python src/evaluate.py --weights weights/best.pt --imgsz 1024 --device 0
"""

import argparse
import json
import platform
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "basketball-player-detection-2-v9" / "data.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

GROUPS = {
    "Airborne action": ["player-jump-shot", "player-layup", "player-shot-block"],
    "Ground / contact action": ["player-fall", "player-screen", "player-dribble", "player"],
    "Court object / official": ["ball", "rim", "referee", "number"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the final model on the test split.")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "best.pt")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.001, help="confidence threshold for mAP computation")
    p.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold")
    p.add_argument("--sample-conf", type=float, default=0.25, help="confidence for sample images / per-image stats (= demo default)")
    p.add_argument("--n-samples", type=int, default=6, help="good and failure images to save (each)")
    p.add_argument("--speed-images", type=int, default=100, help="test images used for the speed measurement")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    return p.parse_args()


def f1(p, r):
    """Element-wise F1 with division-by-zero protection."""
    p, r = np.asarray(p, dtype=float), np.asarray(r, dtype=float)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)


def write_latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    path.write_text(df.to_latex(index=False, escape=True, float_format="%.3f", caption=caption, label=label,
                                position="t"), encoding="utf-8")


# ---------------------------------------------------------------- metrics tables
def metric_tables(metrics, n_images: int, out: Path, prefix: str = "metrics",
                  split_desc: str = "the test split", label_tag: str = "test") -> pd.DataFrame:
    """Write <prefix>_per_class / _overall / _by_group (.csv/.tex). Defaults = the main test run."""
    box, names = metrics.box, metrics.names
    rows = []
    for i, c in enumerate(box.ap_class_index):
        c = int(c)
        rows.append({
            "class": names[c],
            "images": int(metrics.nt_per_image[c]),
            "instances": int(metrics.nt_per_class[c]),
            "precision": box.p[i],
            "recall": box.r[i],
            "f1": float(f1(box.p[i], box.r[i])),
            "mAP50": box.ap50[i],
            "mAP50_95": box.ap[i],
        })
    per_class = pd.DataFrame(rows)
    per_class.round(4).to_csv(out / f"{prefix}_per_class.csv", index=False)

    overall = pd.DataFrame([{
        "class": "all",
        "images": n_images,
        "instances": int(metrics.nt_per_class.sum()),
        "precision": box.mp,
        "recall": box.mr,
        "f1": float(f1(box.mp, box.mr)),
        "mAP50": box.map50,
        "mAP50_95": box.map,
    }])
    overall.round(4).to_csv(out / f"{prefix}_overall.csv", index=False)

    headers = {"class": "Class", "images": "Images", "instances": "Inst.", "precision": "P", "recall": "R",
               "f1": "F1", "mAP50": "mAP@0.5", "mAP50_95": "mAP@0.5:0.95"}
    write_latex(pd.concat([per_class, overall]).rename(columns=headers), out / f"{prefix}_per_class.tex",
                f"Per-class and overall detection results on {split_desc}.", f"tab:{label_tag}_per_class")
    write_latex(overall.drop(columns=["class", "images"]).rename(columns=headers), out / f"{prefix}_overall.tex",
                f"Overall detection results on {split_desc}.", f"tab:{label_tag}_overall")

    # Airborne vs ground vs objects: unweighted mean of class metrics within each group.
    group_rows = []
    for group, classes in GROUPS.items():
        g = per_class[per_class["class"].isin(classes)]
        group_rows.append({"group": group, "classes": len(g), "instances": int(g["instances"].sum()),
                           **{k: g[k].mean() for k in ["precision", "recall", "f1", "mAP50", "mAP50_95"]}})
    groups = pd.DataFrame(group_rows)
    groups.round(4).to_csv(out / f"{prefix}_by_group.csv", index=False)
    write_latex(groups.rename(columns={**headers, "group": "Group", "classes": "Classes"}), out / f"{prefix}_by_group.tex",
                f"Results per class group on {split_desc} (mean over classes).", f"tab:{label_tag}_groups")

    pd.set_option("display.width", 200)
    print(pd.concat([per_class, overall]).round(3).to_string(index=False))
    print("\n" + groups.round(3).to_string(index=False))
    return per_class


def copy_plots(save_dir: Path, out: Path) -> None:
    """Copy Ultralytics plots to results/ under stable names."""
    mapping = {
        "confusion_matrix_normalized.png": "confusion_matrix.png",
        "confusion_matrix.png": "confusion_matrix_raw.png",
        "BoxPR_curve.png": "PR_curve.png",
        "BoxF1_curve.png": "F1_curve.png",
        "BoxP_curve.png": "P_curve.png",
        "BoxR_curve.png": "R_curve.png",
    }
    for src, dst in mapping.items():
        if (save_dir / src).exists():
            shutil.copy2(save_dir / src, out / dst)
        else:
            print(f"Warning: {src} not found in {save_dir}")


# ---------------------------------------------------------------- speed
def cpu_name() -> str:
    """Readable CPU model name on Windows / macOS / Linux (falls back to platform.processor())."""
    import subprocess
    try:
        if platform.system() == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown CPU"


@contextmanager
def mps_synced_timing(device: str):
    """Make Ultralytics' stage timer wait for the Apple GPU (MPS) while timing.

    Ultralytics' ops.Profile synchronizes CUDA/NPU/XPU but not MPS. MPS runs asynchronously, so
    without a sync the "inference" time only measures queuing the work (~6 ms on an M2) and the
    real GPU time shows up in "postprocess" instead. Inside this block every timer reading first
    calls torch.mps.synchronize(). Does nothing on other devices.
    """
    if str(device) != "mps":
        yield
        return
    import torch
    from ultralytics.utils import ops

    original = ops.Profile.time

    def synced_time(self):
        torch.mps.synchronize()
        return time.perf_counter()

    ops.Profile.time = synced_time
    try:
        yield
    finally:
        ops.Profile.time = original  # restore, so nothing outside the measurement is affected


def measure_speed(model, images: list[Path], imgsz: int, device: str, out: Path, append: bool = False) -> dict:
    """Batch-1 inference time per image after warm-up (what the demo experiences)."""
    for img in images[:10]:  # warm-up (CUDA kernels, cuDNN autotune, MPS shader compilation)
        model.predict(img, imgsz=imgsz, device=device, verbose=False)
    pre, inf, post = [], [], []
    with mps_synced_timing(device):
        t0 = time.perf_counter()
        for img in images:
            s = model.predict(img, imgsz=imgsz, device=device, verbose=False)[0].speed
            pre.append(s["preprocess"]); inf.append(s["inference"]); post.append(s["postprocess"])
        wall = (time.perf_counter() - t0) / len(images) * 1000
    import torch
    if str(device) not in ("cpu", "mps") and torch.cuda.is_available():
        dev_name = torch.cuda.get_device_name(0)
    else:
        dev_name = f"{device} ({cpu_name()})"  # e.g. "cpu (AMD Ryzen 7 9800X3D ...)" or "mps (Apple M2)"
    row = {"device": dev_name, "imgsz": imgsz, "images": len(images), "batch": 1,
           "preprocess_ms": np.mean(pre), "inference_ms": np.mean(inf), "postprocess_ms": np.mean(post),
           "total_ms": np.mean(pre) + np.mean(inf) + np.mean(post), "wall_ms_incl_io": wall,
           "fps": 1000 / (np.mean(pre) + np.mean(inf) + np.mean(post))}
    new = pd.DataFrame([row]).round(2)
    if append and (out / "speed.csv").exists():  # keep earlier rows (other devices), replace same device+imgsz
        old = pd.read_csv(out / "speed.csv")
        old = old[~((old["device"] == dev_name) & (old["imgsz"] == imgsz))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(out / "speed.csv", index=False)
    print(f"\nSpeed on {dev_name}: {row['inference_ms']:.1f} ms inference, {row['total_ms']:.1f} ms total per image")
    return row


# ---------------------------------------------------------------- per-image analysis
def load_gt(label_path: Path, w: int, h: int) -> np.ndarray:
    """YOLO label file -> array of [cls, x1, y1, x2, y2] in pixels."""
    if not label_path.exists():
        return np.zeros((0, 5))
    rows = [list(map(float, line.split()[:5])) for line in label_path.read_text().splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 5))
    a = np.array(rows)
    cls, xc, yc, bw, bh = a.T
    return np.stack([cls, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], axis=1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(gt: np.ndarray, pred_cls: np.ndarray, pred_box: np.ndarray, iou_thr: float = 0.5) -> tuple[int, int, int]:
    """Greedy same-class matching (predictions sorted by confidence). Returns TP, FP, FN."""
    tp = 0
    used = np.zeros(len(gt), dtype=bool)
    for k in range(len(pred_box)):
        same = np.where((gt[:, 0] == pred_cls[k]) & ~used)[0] if len(gt) else []
        if len(same):
            ious = iou_matrix(pred_box[k:k + 1], gt[same, 1:])[0]
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr:
                used[same[j]] = True
                tp += 1
    return tp, len(pred_box) - tp, len(gt) - tp


def draw_gt(img: np.ndarray, gt: np.ndarray, names: dict) -> np.ndarray:
    img = img.copy()
    for c, x1, y1, x2, y2 in gt:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, (0, 200, 0), 2)
        cv2.putText(img, names[int(c)], (p1[0], max(p1[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
    return img


def side_by_side(gt_img: np.ndarray, pred_img: np.ndarray, title: str) -> np.ndarray:
    panel = np.concatenate([gt_img, pred_img], axis=1)
    bar = np.full((36, panel.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(bar, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return np.concatenate([bar, panel], axis=0)


def per_image_analysis(model, images: list[Path], labels_dir: Path, args, out: Path) -> None:
    names = model.names
    records, cache = [], {}
    for img_path in images:
        r = model.predict(img_path, imgsz=args.imgsz, conf=args.sample_conf, iou=args.iou, device=args.device, verbose=False)[0]
        h, w = r.orig_shape
        gt = load_gt(labels_dir / f"{img_path.stem}.txt", w, h)
        order = np.argsort(-r.boxes.conf.cpu().numpy())
        pred_cls = r.boxes.cls.cpu().numpy()[order]
        pred_box = r.boxes.xyxy.cpu().numpy()[order]
        tp, fp, fn = match(gt, pred_cls, pred_box)
        gt_names = sorted({names[int(c)] for c in gt[:, 0]})
        records.append({"image": img_path.name, "gt": len(gt), "pred": len(pred_box), "tp": tp, "fp": fp, "fn": fn,
                        "f1": float(f1(tp / max(tp + fp, 1), tp / max(tp + fn, 1))),
                        "airborne_gt": any(n in GROUPS["Airborne action"] for n in gt_names),
                        "ground_action_gt": any(n in GROUPS["Ground / contact action"][:3] for n in gt_names),
                        "gt_classes": ";".join(gt_names)})
        cache[img_path.name] = (img_path, gt, r)
    df = pd.DataFrame(records)
    df.round(4).to_csv(out / "per_image_stats.csv", index=False)

    # Good = highest F1 among images containing an action class; failure = lowest F1.
    has_action = df["airborne_gt"] | df["ground_action_gt"]
    good = df[has_action].sort_values(["f1", "gt"], ascending=[False, False]).head(args.n_samples)
    bad = df.sort_values(["f1", "fn"], ascending=[True, False]).head(args.n_samples)
    for subset, folder in [(good, "good"), (bad, "failure")]:
        d = out / "sample_predictions" / folder
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for _, row in subset.iterrows():
            img_path, gt, r = cache[row["image"]]
            title = f"{img_path.name[:40]}  |  left: ground truth  right: prediction (conf>={args.sample_conf})  |  TP {row.tp} FP {row.fp} FN {row.fn}"
            panel = side_by_side(draw_gt(r.orig_img, gt, names), r.plot(), title)
            cv2.imwrite(str(d / f"{img_path.stem}.jpg"), panel)
    print(f"\nPer-image stats: mean F1 {df['f1'].mean():.3f} at conf {args.sample_conf}. "
          f"Saved {len(good)} good and {len(bad)} failure samples.")


# ---------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    import ultralytics
    from ultralytics import YOLO

    data_cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    test_images_dir = Path(data_cfg["path"]) / data_cfg["test"]
    test_images = sorted(p for p in test_images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    assert test_images, f"No test images found in {test_images_dir}"
    labels_dir = test_images_dir.parent / "labels"
    print(f"Test split: {len(test_images)} images ({test_images_dir})")

    model = YOLO(args.weights)
    metrics = model.val(data=str(args.data), split="test", imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                        device=args.device, plots=True, project=str(PROJECT_ROOT / "runs" / "detect"),
                        name="test_eval", exist_ok=True)

    metric_tables(metrics, len(test_images), args.out)
    copy_plots(Path(metrics.save_dir), args.out)
    speed = measure_speed(model, test_images[: args.speed_images], args.imgsz, args.device, args.out)
    per_image_analysis(model, test_images, labels_dir, args, args.out)

    info = {
        "weights": str(args.weights.relative_to(PROJECT_ROOT) if args.weights.is_relative_to(PROJECT_ROOT) else args.weights),
        "split": "test", "test_images": len(test_images), "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou,
        "sample_conf": args.sample_conf, "device": speed["device"],
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                     "ultralytics": ultralytics.__version__},
    }
    (args.out / "test_eval_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nAll outputs written to {args.out}")


if __name__ == "__main__":
    main()
