"""Compare training runs on the VALIDATION split and select the final model.

Runs on: desktop (RTX 5070). Uses the validation split only; the test split is
never touched here (see src/evaluate.py for the final test-set evaluation).

For each run in runs/detect/<name>/ the script re-validates weights/best.pt on the
validation split at the run's training imgsz, reads run_info.json (training time,
epochs) and results.csv (best epoch), and writes to --out (default results/):
  model_comparison.csv             overall metrics per run (+ `selected` column)
  model_comparison.tex             LaTeX table snippet for the report
  model_comparison_per_class.csv   mAP@0.5 / mAP@0.5:0.95 for every class
  model_comparison_per_class.tex   LaTeX table snippet for the report

Selection rule: highest validation mAP@0.5:0.95. If another run is within
--tie-margin (default 0.01) of the best, the one with the fastest inference wins
(better for the live demo on the MacBook).

Usage:
    python src/compare_runs.py
    python src/compare_runs.py --runs y11s_640_e100 y11s_1024_e150 y11m_1024_e150
"""

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "basketball-player-detection-2-v9" / "data.yaml"
DEFAULT_RUNS = ["y11s_640_e100", "y11s_640_e150", "y8s_640_e150", "y11s_1024_e150", "y11m_1024_e150"]
# All 11 classes, ordered by group (CLAUDE.md section 4).
DETAIL_CLASSES = ["ball", "number", "rim", "referee",                                   # court objects / officials
                  "player", "player-dribble", "player-screen", "player-fall",          # ground / contact actions
                  "player-jump-shot", "player-layup", "player-shot-block"]             # airborne actions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare runs on the validation split and select the final model.")
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="run names under runs/detect/")
    p.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs" / "detect")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--device", default="0")
    p.add_argument("--tie-margin", type=float, default=0.01)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    return p.parse_args()


def best_epoch(results_csv: Path) -> int:
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()
    return int(df.loc[df["metrics/mAP50-95(B)"].idxmax(), "epoch"])


def evaluate_run(run_dir: Path, data: Path, device: str) -> tuple[dict, dict]:
    """Validate best.pt on the val split; return (overall row, per-class rows)."""
    from ultralytics import YOLO

    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    imgsz = info["train_args"]["imgsz"]
    model = YOLO(run_dir / "weights" / "best.pt")
    n_params = sum(p.numel() for p in model.model.parameters())
    m = model.val(data=str(data), split="val", imgsz=imgsz, device=device, plots=False, verbose=False)

    overall = {
        "run": run_dir.name,
        "model": Path(info["model"]).stem,
        "imgsz": imgsz,
        "params_M": round(n_params / 1e6, 1),
        "best_epoch": best_epoch(run_dir / "results.csv"),
        "epochs_completed": info["epochs_completed"],
        "train_time_min": round(info["training_time_s"] / 60, 1),
        "precision": m.box.mp,
        "recall": m.box.mr,
        "mAP50": m.box.map50,
        "mAP50_95": m.box.map,
        "inference_ms": m.speed["inference"],
    }
    per_class = {}
    for i, c in enumerate(m.box.ap_class_index):
        name = m.names[int(c)]
        per_class[name] = (m.box.ap50[i], m.box.ap[i])
    return overall, per_class


def select_final(df: pd.DataFrame, margin: float) -> str:
    best = df["mAP50_95"].max()
    close = df[df["mAP50_95"] >= best - margin]
    return close.sort_values("inference_ms").iloc[0]["run"]


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    return df.to_latex(index=False, escape=True, float_format="%.3f", caption=caption, label=label, position="t")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, class_rows = [], []
    for name in args.runs:
        print(f"Validating {name} ...")
        overall, per_class = evaluate_run(args.runs_dir / name, args.data, args.device)
        rows.append(overall)
        for cls in DETAIL_CLASSES:
            ap50, ap = per_class.get(cls, (float("nan"), float("nan")))
            class_rows.append({"run": name, "class": cls, "mAP50": ap50, "mAP50_95": ap})

    df = pd.DataFrame(rows)
    final = select_final(df, args.tie_margin)
    df["selected"] = df["run"] == final
    df.round(4).to_csv(args.out / "model_comparison.csv", index=False)

    tex = df[["run", "params_M", "best_epoch", "train_time_min", "precision", "recall", "mAP50", "mAP50_95", "inference_ms"]]
    tex = tex.rename(columns={"run": "Run", "params_M": "Params (M)", "best_epoch": "Best ep.", "train_time_min": "Train (min)",
                              "precision": "P", "recall": "R", "mAP50": "mAP@0.5", "mAP50_95": "mAP@0.5:0.95",
                              "inference_ms": "Inf. (ms)"})
    (args.out / "model_comparison.tex").write_text(
        to_latex(tex, "Model comparison on the validation split (RTX 5070).", "tab:model_comparison"), encoding="utf-8")

    cdf = pd.DataFrame(class_rows)
    cdf.round(4).to_csv(args.out / "model_comparison_per_class.csv", index=False)
    # Wide LaTeX table: one row per class, "mAP@0.5 / mAP@0.5:0.95" per run.
    wide = cdf.assign(cell=cdf["mAP50"].map("{:.3f}".format) + " / " + cdf["mAP50_95"].map("{:.3f}".format))
    wide = wide.pivot(index="class", columns="run", values="cell").reindex(DETAIL_CLASSES)[args.runs].reset_index()
    wide_tex = to_latex(wide, "Validation mAP@0.5 / mAP@0.5:0.95 for every class.",
                        "tab:model_comparison_per_class")
    wide_tex = wide_tex.replace("{table}", "{table*}")  # spans both IEEE columns (too wide for one)
    (args.out / "model_comparison_per_class.tex").write_text(wide_tex, encoding="utf-8")

    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print(f"\nFinal model (val mAP@0.5:0.95, tie margin {args.tie_margin}): {final}")


if __name__ == "__main__":
    main()
