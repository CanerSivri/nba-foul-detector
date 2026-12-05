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

## Demo

TODO, planned usage:

```bash
python src/demo.py --weights weights/best.pt --source path/to/image.jpg --conf 0.25
```

## Dataset license

basketball-player-detection-2 by roboflow-jvuqo, Roboflow Universe, CC BY 4.0.
