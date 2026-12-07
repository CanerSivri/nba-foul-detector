"""Per-class TP / FP / FN counts on the test split at the confidence threshold used for the reported P and R.

Runs on: desktop GPU (needs the dataset). Evaluation only: the same final model and settings as
src/evaluate.py (weights/best.pt, split=test, imgsz 1024, conf 0.001, NMS IoU 0.6). Nothing is trained
or tuned; it only re-runs the validator once to read out the per-detection matches, which
evaluate.py does not save.

How the counts are made (same rules as Ultralytics 8.4 `ap_per_class`):
  - A detection is a TP if it matches a ground-truth box of the same class at IoU >= 0.5, else FP.
  - The threshold is the confidence that maximizes the class-mean F1 curve (smoothed), i.e. the
    point at which Ultralytics reports P and R.
  - TP and FP count the detections with confidence >= that threshold; FN = test instances - TP.
  - TN is not defined for object detection (there is no countable set of "negative boxes").
Ultralytics reads P and R off curves interpolated between detections, so TP/(TP+FP) and
TP/(TP+FN) can differ slightly from the reported values; the script prints and saves both.

Writes results/test_tp_fp_fn.csv and results/test_tp_fp_fn_info.json.

Usage:
    python src/test_counts.py --device 0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import smooth

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "basketball-player-detection-2-v9" / "data.yaml"


class CountingValidator(DetectionValidator):
    """DetectionValidator that keeps the concatenated per-detection statistics before they are cleared."""

    captured: dict = {}

    def get_stats(self):
        keys = ("tp", "conf", "pred_cls", "target_cls")
        CountingValidator.captured = {k: np.concatenate(self.metrics.stats[k], 0) for k in keys}
        return super().get_stats()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-class TP/FP/FN on the test split at the max-mean-F1 threshold.")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "best.pt")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--device", default="0")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    metrics = model.val(data=str(args.data), split="test", imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                        device=args.device, plots=False, validator=CountingValidator,
                        project=str(PROJECT_ROOT / "runs" / "detect"), name="test_counts", exist_ok=True)
    st = CountingValidator.captured
    box = metrics.box

    # Threshold at which Ultralytics reports P and R (index of the smoothed max of the class-mean F1 curve)
    i = int(smooth(box.f1_curve.mean(0), 0.1).argmax())
    thr = float(box.px[i])

    correct = st["tp"][:, 0].astype(bool)  # IoU 0.5 column
    keep = st["conf"] >= thr
    names = metrics.names
    rows = []
    for k, c in enumerate(box.ap_class_index):
        n_gt = int((st["target_cls"] == c).sum())
        sel = keep & (st["pred_cls"] == c)
        tp = int((sel & correct).sum())
        fp = int((sel & ~correct).sum())
        fn = n_gt - tp
        rows.append({"class": names[int(c)], "instances": n_gt, "tp": tp, "fp": fp, "fn": fn,
                     "precision_from_counts": tp / (tp + fp) if tp + fp else 0.0,
                     "recall_from_counts": tp / n_gt if n_gt else 0.0,
                     "precision_reported": float(box.p[k]), "recall_reported": float(box.r[k])})
    df = pd.DataFrame(rows)
    tot = {"class": "total", "instances": int(df["instances"].sum()), "tp": int(df["tp"].sum()),
           "fp": int(df["fp"].sum()), "fn": int(df["fn"].sum())}
    tot["precision_from_counts"] = tot["tp"] / (tot["tp"] + tot["fp"])  # micro (pooled) precision
    tot["recall_from_counts"] = tot["tp"] / tot["instances"]             # micro (pooled) recall
    tot["precision_reported"], tot["recall_reported"] = float(box.mp), float(box.mr)  # macro means (reported P/R)
    df = pd.concat([df, pd.DataFrame([tot])], ignore_index=True)
    df["p_diff"] = df["precision_from_counts"] - df["precision_reported"]
    df["r_diff"] = df["recall_from_counts"] - df["recall_reported"]

    args.out.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(args.out / "test_tp_fp_fn.csv", index=False)
    info = {"weights": str(args.weights.relative_to(PROJECT_ROOT)), "split": "test", "imgsz": args.imgsz,
            "conf": args.conf, "iou": args.iou, "match_iou": 0.5, "threshold_max_mean_f1": round(thr, 4),
            "note": "TP/FP counted from detections with confidence >= threshold; FN = instances - TP. "
                    "Total row: counts are summed; its precision/recall_from_counts are pooled (micro), "
                    "while precision/recall_reported are the class means (macro) reported as overall P/R. "
                    "TN is not defined for object detection.",
            "overall_reported": {"P": float(box.mp), "R": float(box.mr), "mAP50": float(box.map50),
                                 "mAP50_95": float(box.map)}}
    (args.out / "test_tp_fp_fn_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(f"\nThreshold (max mean F1): {thr:.4f}")
    print(df.round(4).to_string(index=False))
    print(f"Saved {args.out / 'test_tp_fp_fn.csv'}")


if __name__ == "__main__":
    main()
