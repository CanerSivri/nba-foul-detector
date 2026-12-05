# Basketball Foul Play and Object Detection with YOLO

AIDE 3628 – Image Processing (2026 Fall) term project, İstanbul University.
Caner Sivri (5001230018).

A YOLOv11 detector fine-tuned on the Roboflow `basketball-player-detection-2`
dataset (11 classes: player actions, ball, rim, referee, number).

> Work in progress. Sections marked TODO are filled in as the project advances.

## Repository layout

```
src/        download_dataset.py, dataset_analysis.py, train.py, evaluate.py, demo.py
configs/    training configuration
weights/    best.pt (final model for the demo)
demo_images/  5 test-split images for the live demo
results/    metrics tables, plots, sample predictions
report/     IEEE report (LaTeX + PDF)
presentation/  slides (PDF)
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

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ultralytics
```

## Download the dataset

Set your Roboflow API key as an environment variable (never commit it):

```powershell
$env:ROBOFLOW_API_KEY = "<your key>"     # PowerShell
python src/download_dataset.py
```

This creates `datasets/basketball-player-detection-2-<version>/` with `train/`, `valid/`, `test/` and `data.yaml`.

## Training

TODO (`src/train.py`)

## Evaluation

TODO (`src/evaluate.py`, test split only)

## Demo (MacBook Air M2, live presentation)

The demo runs fully offline: the final model (`weights/best.pt`, YOLOv11m trained at
1024 px) and five test images (`demo_images/`) are in the repository. No GUI is needed;
results are printed in the terminal, saved, and opened in Preview.

### One-time setup (do this while online, at least two days before the presentation)

```bash
git clone <repo-url> && cd <repo-folder>
python3 -m venv .venv
source .venv/bin/activate
pip install ultralytics              # also installs torch with Apple MPS support
python -c "import torch; print(torch.backends.mps.is_available())"   # expect True
python src/demo.py --source demo_images/ --no-show                   # first run caches Arial.ttf
```

The first run must be online: Ultralytics downloads the `Arial.ttf` font used for box labels
once and caches it. After that no network access is needed. Test once with Wi-Fi off.

### Running the demo

```bash
source .venv/bin/activate
python src/demo.py --source demo_images/01_airborne_jump_shot.jpg     # one image
python src/demo.py --source demo_images/                              # all five images
python src/demo.py --source demo_images/ --conf 0.4                   # fewer, more confident boxes
python src/demo.py --source demo_images/ --device cpu                 # if MPS causes problems
```

| Option | Default | Meaning |
|---|---|---|
| `--weights` | `weights/best.pt` | model file |
| `--source` | (required) | image file or folder |
| `--conf` | `0.25` | confidence threshold |
| `--imgsz` | `1024` | inference size (the model was trained at 1024) |
| `--device` | auto | `mps`, `cpu` or `0` (CUDA); auto picks CUDA > MPS > CPU |
| `--out` | `demo_outputs/` | where annotated images are saved |
| `--no-show` | off | save only, do not open the images |

For each image the script prints the detections grouped as **airborne actions**
(jump shot, layup, shot block), **ground / contact actions** (fall, screen, dribble,
player) and **court objects / officials** (ball, rim, referee, number), saves
`demo_outputs/<name>_pred.jpg`, and opens it.

### Demo images

| File | Shows |
|---|---|
| `01_airborne_jump_shot.jpg` | jump shot |
| `02_airborne_layup_shot_block.jpg` | layup contested by a shot block at the rim |
| `03_airborne_jump_shot_vs_block.jpg` | jump shot vs. shot block |
| `04_ground_player_fall.jpg` | player on the floor (fall) |
| `05_ground_screen_dribble.jpg` | screen set on the ball handler (dribble) |

All five are from the dataset's **test split** (never used for training or model
selection); sources are listed in `demo_images/SOURCES.txt`.

### Backup

Pre-rendered outputs of all five images are in `results/sample_predictions/demo_backup/`.
If the live run fails, open those instead.

## Dataset license

basketball-player-detection-2 by roboflow-jvuqo, Roboflow Universe, CC BY 4.0.
