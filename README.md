# Basketball Foul Play and Object Detection with YOLO

AIDE 3628 – Image Processing (2026 Fall) term project, İstanbul University.
Caner Sivri (5001230018).

A YOLOv11 detector fine-tuned on the Roboflow `basketball-player-detection-2`
dataset (11 classes: player actions, ball, rim, referee, number).

## Repository layout

```
src/        download_dataset.py, dataset_analysis.py, train.py, compare_runs.py,
            evaluate.py, evaluate_extra.py, clip_overlap.py, test_counts.py,
            demo.py (CLI demo), gui_demo.py (browser demo)
configs/    training configuration
weights/    best.pt (final model for the demo)
demo_images/  7 test-split images for the live demo (see SOURCES.txt)
results/    metrics tables, plots, sample predictions
report/     IEEE report (LaTeX source + PDF, written and compiled on Overleaf)
presentation/  slides (PowerPoint PPTX + PDF)
```

The dataset is **not** included. Download it with the script below.

## Setup: desktop (Windows, NVIDIA RTX 5070, training)

```powershell
py install 3.12          # PyTorch has no cu128 wheels for Python 3.15 yet
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Setup: MacBook (Apple Silicon, demo)

Inference only, no training. See [Demo](#demo-macbook-air-m2-live-presentation) for the full steps.
Needs **Python 3.10 or newer** (gradio 6 does not support older versions); the macOS built-in
`python3` is 3.9, so install Python 3.12 first, for example with [uv](https://docs.astral.sh/uv/)
(user-level, no admin rights):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # installs uv to ~/.local/bin
~/.local/bin/uv python install 3.12
~/.local/bin/uv venv --python 3.12 --seed .venv     # --seed adds pip to the venv
source .venv/bin/activate
pip install ultralytics==8.4.224 gradio==6.33.0
```

## Download the dataset

Set your Roboflow API key as an environment variable (never commit it):

```powershell
$env:ROBOFLOW_API_KEY = "<your key>"     # PowerShell
python src/download_dataset.py
```

This creates `datasets/basketball-player-detection-2-<version>/` with `train/`, `valid/`, `test/` and `data.yaml`.

## Training (desktop GPU)

`src/train.py` reads `configs/train_config.yaml` (YOLOv11s, imgsz 640, 100 epochs,
patience 20, batch 16, seed 42, deterministic, COCO pre-trained weights, default
augmentations). Any setting can be overridden on the command line. Each run is saved to
`runs/detect/<name>/` together with a `run_info.json` (package versions, GPU, settings,
training time).

```powershell
python src/train.py                                                    # baseline (config as is)
python src/train.py --epochs 150 --patience 50 --name y11s_640_e150
python src/train.py --epochs 150 --patience 50 --imgsz 1024 --batch 8 --name y11s_1024_e150
python src/train.py --epochs 150 --patience 50 --model yolov8s.pt --name y8s_640_e150
python src/train.py --epochs 150 --patience 50 --model yolo11m.pt --imgsz 1024 --batch 8 --name y11m_1024_e150   # final
```

Runs were compared on the **validation** split only (`src/compare_runs.py`, which writes
`results/model_comparison*.csv/.tex`). Final model: highest validation mAP@0.5:0.95.

| Run | Params | Train time (RTX 5070) | Val mAP@0.5 | Val mAP@0.5:0.95 |
|---|---|---|---|---|
| y11s_640_e100 (baseline) | 9.4M | 9.4 min | 0.688 | 0.481 |
| y11s_640_e150 | 9.4M | 16.2 min | 0.698 | 0.482 |
| y8s_640_e150 | 11.1M | 12.0 min | 0.674 | 0.480 |
| y11s_1024_e150 | 9.4M | 22.6 min | 0.753 | 0.535 |
| **y11m_1024_e150 (final)** | 20.1M | 59.9 min | **0.796** | **0.580** |

The final weights are copied to `weights/best.pt`:

```powershell
Copy-Item runs/detect/y11m_1024_e150/weights/best.pt weights/best.pt
```

## Evaluation (test split, run once)

```powershell
python src/evaluate.py --weights weights/best.pt --imgsz 1024 --device 0
```

The test split (169 images, 3,107 objects) was never used for training or model
selection. `evaluate.py` uses conf 0.001 and NMS IoU 0.6 and writes to `results/`:
per-class / overall / per-group metrics (`metrics_*.csv` + `.tex`), the normalized
confusion matrix, PR / F1 / P / R curves, inference speed, per-image statistics and
good / failure sample predictions (`results/sample_predictions/`).

**Test results (final model, YOLOv11m @ 1024):**

| Class | Instances | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| ball | 151 | 0.909 | 0.868 | 0.888 | 0.916 | 0.584 |
| number | 765 | 0.916 | 0.916 | 0.916 | 0.946 | 0.582 |
| rim | 163 | 0.996 | 1.000 | 0.998 | 1.000 | 0.685 |
| referee | 433 | 0.979 | 0.975 | 0.977 | 0.986 | 0.848 |
| player | 1450 | 0.964 | 0.957 | 0.961 | 0.980 | 0.832 |
| player-dribble | 77 | 0.720 | 0.770 | 0.744 | 0.779 | 0.579 |
| player-screen | 8 | 0.207 | 0.250 | 0.226 | 0.232 | 0.184 |
| player-fall | 8 | 0.396 | 0.125 | 0.190 | 0.161 | 0.133 |
| player-jump-shot | 25 | 0.763 | 0.772 | 0.768 | 0.850 | 0.635 |
| player-layup | 9 | 0.089 | 0.111 | 0.099 | 0.047 | 0.026 |
| player-shot-block | 18 | 0.526 | 0.556 | 0.541 | 0.501 | 0.371 |
| **all** | **3107** | **0.679** | **0.664** | **0.671** | **0.673** | **0.496** |

Most classes stay close to their validation mAP@0.5:0.95 (e.g. player 0.832 vs 0.824,
referee 0.848 vs 0.851, rim 0.685 vs 0.687); `number` is somewhat lower on test (0.582 vs
0.623). The drop from validation (0.580) to test (0.496) comes almost entirely from three
rare action classes with only 8–9 test instances each: `player-layup` (0.364 → 0.026),
`player-fall` (0.590 → 0.133) and `player-screen` (0.353 → 0.184).
Speed (batch 1, 1024 px, FP32, 100 test images, `results/speed.csv`): RTX 5070 12.3 ms
inference / 15.6 ms total per image (~64 FPS); desktop CPU (Ryzen 7 9800X3D) 128.8 ms
inference / 132.1 ms total (7.6 FPS), measured with `python src/evaluate_extra.py speed --device cpu`;
MacBook Air M2 (MPS) 139.4 ms inference / 143.7 ms total (7.0 FPS, the 5 demo images 01–05 present on Dec 6), measured with
`python src/evaluate_extra.py speed --device mps --images demo_images`. On MPS the timer waits for
the GPU (`torch.mps.synchronize()`), because Ultralytics' own timer does not and would report ~6 ms.

**Leak-free test subset.** Roboflow split the data by frame, not by video clip: 3 of the 8
test clips (51 of 169 test images, all `*-jump-shots` compilations) also have frames in the
training split. To measure the effect, the same model and settings were evaluated once on
the 5 test clips that do not occur in training (118 images, 2,170 objects):

```bash
python src/evaluate_extra.py clean --device 0   # writes results/metrics_test_clean_* and test_clean_info.json
```

| Test set | Images | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| Full test split | 169 | 0.679 | 0.664 | 0.671 | 0.673 | 0.496 |
| Leak-free subset | 118 | 0.722 | 0.588 | 0.648 | 0.625 | 0.435 |

The common classes are almost unchanged (player 0.824, referee 0.834, ball 0.583). Most of
the drop is `player-jump-shot` (0.635 → 0.330): 19 of its 25 test instances come from the
leaked clips, so its full-test score is optimistic.

## Demo (MacBook Air M2, live presentation)

The demo runs fully offline: the final model (`weights/best.pt`, YOLOv11m trained at
1024 px) and seven test images (`demo_images/`) are in the repository. There are two ways
to run it: a local browser app (`src/gui_demo.py`, main option) and a command-line script
(`src/demo.py`, fallback) that prints results in the terminal and opens them in Preview.

### One-time setup (do this while online, at least two days before the presentation)

```bash
git clone <repo-url> && cd <repo-folder>
~/.local/bin/uv venv --python 3.12 --seed .venv    # Python >= 3.10 needed, see "Setup: MacBook" above
source .venv/bin/activate
pip install ultralytics==8.4.224 gradio==6.33.0   # same versions as the desktop; ultralytics also installs torch with Apple MPS support
python -c "import torch; print(torch.backends.mps.is_available())"   # expect True
python src/demo.py --source demo_images/ --no-show                   # check detections on all seven images
python src/gui_demo.py                                               # check the browser app opens
```

Only the installation needs the internet. The demo itself makes no network requests (box
labels are drawn without downloading a font), verified on the MacBook with Wi-Fi off on Dec 6,
2026. Test once with Wi-Fi off anyway before the presentation.

### GUI demo (main option for the presentation)

`src/gui_demo.py` is a small Gradio web app that runs entirely on the laptop:

```bash
source .venv/bin/activate
python src/gui_demo.py                       # opens http://127.0.0.1:7860 in the browser
python src/gui_demo.py --device cpu          # if MPS causes problems
python src/gui_demo.py --port 7861 --no-browser
```

- Upload an image, or click one of the seven test-set examples from `demo_images/`.
- The **confidence slider** (default 0.25) re-runs detection when released; NMS IoU is 0.5, as in `demo.py`.
- The output shows the annotated image and a summary grouped as **Airborne actions**,
  **Ground-contact actions** and **Court objects & officials** with counts, plus the
  detection time (wall clock, ~150 ms per image on the M2) and device.
- Offline by design: served on `127.0.0.1` only (no public share link), Gradio analytics
  disabled, system fonts only, model loaded once from `weights/best.pt`.
- Options: `--weights` (default `weights/best.pt`), `--device` (default auto: CUDA > MPS > CPU),
  `--examples` (default `demo_images/`), `--port` (default 7860), `--no-browser`.

### Command-line demo (fallback)

If the browser app fails, `src/demo.py` does the same in the terminal:

```bash
source .venv/bin/activate
python src/demo.py --source demo_images/01_airborne_jump_shot.jpg     # one image
python src/demo.py --source demo_images/                              # all seven images
python src/demo.py --source demo_images/ --conf 0.4                   # fewer, more confident boxes
python src/demo.py --source demo_images/ --device cpu                 # if MPS causes problems
```

| Option | Default | Meaning |
|---|---|---|
| `--weights` | `weights/best.pt` | model file |
| `--source` | (required) | image file or folder |
| `--conf` | `0.25` | confidence threshold |
| `--imgsz` | `1024` | inference size (the model was trained at 1024) |
| `--iou` | `0.5` | NMS IoU threshold (set explicitly; the Ultralytics default differs between versions) |
| `--device` | auto | `mps`, `cpu` or `0` (CUDA); auto picks CUDA > MPS > CPU |
| `--out` | `demo_outputs/` | where annotated images are saved |
| `--no-show` | off | save only, do not open the images |

For each image the script prints the detections grouped as **airborne actions**
(jump shot, layup, shot block), **ground / contact actions** (fall, screen, dribble,
player) and **court objects / officials** (ball, rim, referee, number), saves
`demo_outputs/<name>_pred.jpg`, and opens it.

### Demo images

| File | Shows | Clip also in train? |
|---|---|---|
| `01_airborne_jump_shot.jpg` | jump shot | **yes** |
| `02_airborne_layup_shot_block.jpg` | layup contested by a shot block at the rim | no |
| `03_airborne_jump_shot_vs_block.jpg` | jump shot vs. shot block | **yes** |
| `04_ground_player_fall.jpg` | player on the floor (fall) | **yes** |
| `05_ground_screen_dribble.jpg` | screen set on the ball handler (dribble) | **yes** |
| `06_unseen_clip_jump_shot_vs_block.jpg` | jump shot vs. shot block, detected correctly | no |
| `07_unseen_clip_struggle_layup_block.jpg` | layup vs. shot block at the rim, **both predicted as `player`** (struggle case) | no |

All seven are from the dataset's **test split** (never used for training or model
selection); sources are listed in `demo_images/SOURCES.txt`.

**Leakage note.** Roboflow split the dataset by frame, not by clip (`results/clip_overlap.csv`,
written by `python src/clip_overlap.py`). Images 01, 03, 04 and 05 are test frames from the three
`*-jump-shots` clips that also have frames in train, so the model has seen near-identical frames
of those plays. Images 02, 06 and 07 come from clips with no frames in train; 06 and 07 were
added on Dec 8 to show "a clip the model never saw", including a case where it struggles.

### Backup

Pre-rendered outputs of all seven images are in `results/sample_predictions/demo_backup/`.
If the live run fails, open those instead.

## Report and slides

The report (`report/`, IEEE format) was written and compiled on Overleaf, and the slides
(`presentation/`) were made in PowerPoint. Both use only numbers and figures from `results/`.
Two extra scripts produce results used there (desktop, need the dataset):

```bash
python src/clip_overlap.py              # clips per split / clips shared with train -> results/clip_overlap.csv (filenames only)
python src/test_counts.py --device 0    # per-class TP/FP/FN on the test split -> results/test_tp_fp_fn.csv (evaluation only)
```

## Dataset license

basketball-player-detection-2 by roboflow-jvuqo, Roboflow Universe, CC BY 4.0.
