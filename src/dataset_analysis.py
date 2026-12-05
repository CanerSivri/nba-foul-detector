"""Exploratory analysis of the basketball dataset (YOLO format).

Runs on: desktop (or any machine with the dataset downloaded).

Produces in --out (default results/dataset_analysis/):
  split_stats.csv            images, instances and instances/image per split
  class_distribution.csv     instances per class per split (+ share of total)
  class_distribution.tex     LaTeX table snippet for the report
  box_stats.csv              per-class box size statistics at the training input size
  class_distribution.png     instances per class (train split, log scale)
  box_sizes.png              box size distribution per class (sqrt(area) in px)
  samples_train.png          training images with their ground-truth boxes

Box sizes are measured in pixels at --imgsz (the YOLO training input size), and
classified with the COCO convention: small < 32^2, medium < 96^2, large >= 96^2.

Only images and labels are read; nothing is modified. The sample grid uses the
TRAIN split only.

Usage:
    python src/dataset_analysis.py
    python src/dataset_analysis.py --data datasets/basketball-player-detection-2-v9/data.yaml --imgsz 640
"""

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; figures are saved to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "basketball-player-detection-2-v9" / "data.yaml"
SPLITS = {"train": "train", "valid": "val", "test": "test"}  # folder -> data.yaml key
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Class groups used throughout the project (CLAUDE.md section 4).
GROUPS = {
    "Airborne action": ["player-jump-shot", "player-layup", "player-shot-block"],
    "Ground / contact action": ["player-fall", "player-screen", "player-dribble", "player"],
    "Court object / official": ["ball", "rim", "referee", "number"],
}
# Categorical slots 1-3 of the validated reference palette (all-pairs safe).
GROUP_COLORS = {
    "Airborne action": "#257de0",
    "Ground / contact action": "#f47230",
    "Court object / official": "#00b894",
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dataset statistics and figures.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to data.yaml")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "dataset_analysis")
    p.add_argument("--imgsz", type=int, default=640, help="Training input size for box-size stats")
    p.add_argument("--samples", type=int, default=4, help="Number of sample training images")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def group_of(name: str) -> str:
    return next(g for g, members in GROUPS.items() if name in members)


def load_labels(data_yaml: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str], Path]:
    """Read every label file. Returns (boxes, images, class names, dataset root)."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", data_yaml.parent))
    names = list(cfg["names"].values()) if isinstance(cfg["names"], dict) else list(cfg["names"])

    boxes, images = [], []
    for folder in SPLITS:
        img_dir = root / folder / "images"
        for img in sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS):
            with Image.open(img) as im:
                w, h = im.size
            label = root / folder / "labels" / f"{img.stem}.txt"
            rows = [l.split() for l in label.read_text().splitlines() if l.strip()] if label.exists() else []
            images.append({"split": folder, "image": img.name, "width": w, "height": h, "n_boxes": len(rows)})
            for cls, xc, yc, bw, bh in rows:
                boxes.append({"split": folder, "image": img.name, "class_id": int(cls),
                              "xc": float(xc), "yc": float(yc), "w": float(bw), "h": float(bh)})
    boxes = pd.DataFrame(boxes)
    boxes["class"] = boxes["class_id"].map(dict(enumerate(names)))
    return boxes, pd.DataFrame(images), names, root


def split_stats(boxes: pd.DataFrame, images: pd.DataFrame) -> pd.DataFrame:
    df = images.groupby("split", sort=False).agg(images=("image", "count"),
                                                 instances=("n_boxes", "sum"),
                                                 max_per_image=("n_boxes", "max"))
    df["instances_per_image"] = (df["instances"] / df["images"]).round(2)
    df["share_of_images_%"] = (100 * df["images"] / df["images"].sum()).round(1)
    df.loc["total"] = [df["images"].sum(), df["instances"].sum(), df["max_per_image"].max(),
                       round(df["instances"].sum() / df["images"].sum(), 2), 100.0]
    return df.reset_index()


def class_distribution(boxes: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    df = (boxes.pivot_table(index="class", columns="split", values="xc", aggfunc="count", fill_value=0)
          .reindex(index=names, columns=list(SPLITS), fill_value=0))
    df["total"] = df.sum(axis=1)
    df["share_%"] = (100 * df["total"] / df["total"].sum()).round(2)
    df["imbalance_vs_max"] = (df["total"].max() / df["total"]).round(1)  # 1.0 = most frequent class
    df.insert(0, "group", [group_of(n) for n in df.index])
    return df.reset_index()


def box_stats(boxes: pd.DataFrame, names: list[str], imgsz: int) -> pd.DataFrame:
    b = boxes.assign(w_px=boxes["w"] * imgsz, h_px=boxes["h"] * imgsz)
    b["area_px"] = b["w_px"] * b["h_px"]
    b["size"] = pd.cut(b["area_px"], [0, 32**2, 96**2, np.inf], labels=["small", "medium", "large"], right=False)
    rows = []
    for name in names:
        c = b[b["class"] == name]
        share = c["size"].value_counts(normalize=True)
        rows.append({"class": name, "instances": len(c),
                     "median_w_px": round(c["w_px"].median(), 1), "median_h_px": round(c["h_px"].median(), 1),
                     "median_sqrt_area_px": round(np.sqrt(c["area_px"]).median(), 1),
                     "small_%": round(100 * share.get("small", 0), 1),
                     "medium_%": round(100 * share.get("medium", 0), 1),
                     "large_%": round(100 * share.get("large", 0), 1)})
    return pd.DataFrame(rows)


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    ax.set_axisbelow(True)


def legend_handles() -> list[Patch]:
    return [Patch(facecolor=c, label=g) for g, c in GROUP_COLORS.items()]


def plot_class_distribution(dist: pd.DataFrame, path: Path) -> None:
    d = dist.sort_values("train")
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    ax.barh(d["class"], d["train"], color=[GROUP_COLORS[g] for g in d["group"]],
            height=0.7, edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlim(10, d["train"].max() * 3)
    for y, v in enumerate(d["train"]):
        ax.text(v * 1.08, y, f"{v:,}", va="center", fontsize=8, color=TEXT)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel("Instances in training split (log scale)", color=TEXT)
    ax.set_title("Class distribution (train split)", loc="left", color=TEXT, fontsize=11)
    style_axes(ax)
    ax.legend(handles=legend_handles(), frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_box_sizes(boxes: pd.DataFrame, dist: pd.DataFrame, imgsz: int, path: Path) -> None:
    order = dist.sort_values("train")["class"].tolist()
    b = boxes.assign(side=np.sqrt(boxes["w"] * boxes["h"]) * imgsz)
    data = [b.loc[b["class"] == n, "side"].to_numpy() for n in order]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    bp = ax.boxplot(data, orientation="horizontal", tick_labels=order, patch_artist=True, widths=0.6,
                    showfliers=True, flierprops=dict(marker=".", markersize=2, alpha=0.3, markeredgecolor=TEXT_2),
                    medianprops=dict(color=TEXT, linewidth=1.5), whiskerprops=dict(color=TEXT_2),
                    capprops=dict(color=TEXT_2))
    for patch, name in zip(bp["boxes"], order):
        patch.set_facecolor(GROUP_COLORS[group_of(name)])
        patch.set_edgecolor("white")
    for x, label in ((32, "32 px (COCO small)"), (96, "96 px (COCO large)")):
        ax.axvline(x, color=TEXT_2, linestyle="--", linewidth=0.8)
        ax.text(x * 1.04, len(order) + 0.3, label, fontsize=7, color=TEXT_2, va="bottom")
    ax.set_xscale("log")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel(f"Box size: sqrt(width x height) in px at {imgsz}x{imgsz} input (log scale)", color=TEXT)
    ax.set_title("Bounding box size per class (all splits)", loc="left", color=TEXT, fontsize=11)
    style_axes(ax)
    ax.legend(handles=legend_handles(), frameon=False, fontsize=8, ncol=3,
              loc="upper center", bbox_to_anchor=(0.4, -0.16))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_samples(boxes: pd.DataFrame, images: pd.DataFrame, names: list[str], root: Path,
                 n: int, seed: int, path: Path) -> None:
    """Grid of training images with GT boxes. Prefers images that contain rare action classes."""
    rng = random.Random(seed)
    train = boxes[boxes["split"] == "train"]
    rare = ["player-fall", "player-layup", "player-shot-block", "player-screen", "player-jump-shot", "player-dribble"]
    chosen = []
    for cls in rare:  # one image per rare action class, then fill randomly
        cands = sorted(set(train.loc[train["class"] == cls, "image"]) - set(chosen))
        if cands and len(chosen) < n:
            chosen.append(rng.choice(cands))
    pool = sorted(set(images.loc[images["split"] == "train", "image"]) - set(chosen))
    chosen += rng.sample(pool, max(0, n - len(chosen)))

    color = {name: GROUP_COLORS[group_of(name)] for name in names}
    font = ImageFont.load_default(size=26)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 4.2), dpi=200)
    for ax, img_name in zip(np.atleast_1d(axes).ravel(), chosen):
        im = Image.open(root / "train" / "images" / img_name).convert("RGB")
        W, H = im.size
        draw = ImageDraw.Draw(im)
        for _, r in train[train["image"] == img_name].iterrows():
            x0, y0 = (r.xc - r.w / 2) * W, (r.yc - r.h / 2) * H
            x1, y1 = (r.xc + r.w / 2) * W, (r.yc + r.h / 2) * H
            draw.rectangle([x0, y0, x1, y1], outline=color[r["class"]], width=4)
            if r["class"] not in ("number", "player", "referee"):  # label only the less common classes
                ty = max(0, y0 - 30)
                tb = draw.textbbox((x0, ty), r["class"], font=font)
                draw.rectangle([tb[0] - 3, tb[1] - 3, tb[2] + 3, tb[3] + 3], fill=color[r["class"]])
                draw.text((x0, ty), r["class"], fill="white", font=font)
        ax.imshow(im)
        ax.set_axis_off()
    for ax in np.atleast_1d(axes).ravel()[len(chosen):]:
        ax.set_axis_off()
    fig.legend(handles=legend_handles(), loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Training images with ground-truth boxes", x=0.02, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def latex_table(dist: pd.DataFrame, path: Path) -> None:
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Number of annotated instances per class and split.}",
             r"\label{tab:class_distribution}", r"\begin{tabular}{lrrrr}", r"\hline",
             r"Class & Train & Valid & Test & Total \\", r"\hline"]
    for _, r in dist.iterrows():
        lines.append(f"{r['class']} & {r['train']:,} & {r['valid']:,} & {r['test']:,} & {r['total']:,} \\\\")
    t = dist[["train", "valid", "test", "total"]].sum()
    lines += [r"\hline", f"Total & {t['train']:,} & {t['valid']:,} & {t['test']:,} & {t['total']:,} \\\\",
              r"\hline", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines).replace(",", "{,}") + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    boxes, images, names, root = load_labels(args.data)

    splits = split_stats(boxes, images)
    dist = class_distribution(boxes, names)
    sizes = box_stats(boxes, names, args.imgsz)
    splits.to_csv(args.out / "split_stats.csv", index=False)
    dist.to_csv(args.out / "class_distribution.csv", index=False)
    sizes.to_csv(args.out / "box_stats.csv", index=False)
    latex_table(dist, args.out / "class_distribution.tex")

    plot_class_distribution(dist, args.out / "class_distribution.png")
    plot_box_sizes(boxes, dist, args.imgsz, args.out / "box_sizes.png")
    plot_samples(boxes, images, names, root, args.samples, args.seed, args.out / "samples_train.png")

    pd.set_option("display.width", 160)
    print(f"Image sizes: {images.groupby(['width', 'height']).size().to_dict()}")
    print(f"Images without any box: {(images['n_boxes'] == 0).sum()}\n")
    print("Split statistics:\n", splits.to_string(index=False), "\n")
    print("Class distribution:\n", dist.to_string(index=False), "\n")
    print(f"Box sizes at {args.imgsz}x{args.imgsz}:\n", sizes.to_string(index=False), "\n")
    print(f"Saved outputs to {args.out}")


if __name__ == "__main__":
    main()
