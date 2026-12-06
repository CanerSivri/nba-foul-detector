"""Browser-based live demo (Gradio) for the basketball detector.

Runs on: MacBook Air M2 for the presentation (MPS); also works on the desktop (CUDA)
or CPU. Fully offline: the app is served on localhost only (no public share link),
Gradio analytics are disabled, the theme uses system fonts (no Google Fonts request),
and the model and example images are local files.

The command-line demo (src/demo.py) remains the fallback if the browser app fails.

Usage:
    python src/gui_demo.py                      # opens http://127.0.0.1:7860 in the browser
    python src/gui_demo.py --device cpu --port 7861 --no-browser
"""

import os

# Must be set before gradio is imported: disables usage analytics and version checks.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import argparse
import time
from collections import Counter
from pathlib import Path

import gradio as gr

from demo import GROUPS, IMAGE_EXTS, PROJECT_ROOT, select_device  # same folder (src/)

DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.5     # same as demo.py
IMGSZ = 1024          # the final model was trained at 1024
GROUP_LABELS = {      # plain-language headings for the summary
    "Airborne action": "Airborne actions",
    "Ground / contact action": "Ground-contact actions",
    "Court object / official": "Court objects & officials",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gradio demo for basketball object and action detection.")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "best.pt")
    p.add_argument("--device", default=None, help="override: 0 / cuda, mps, cpu (default: auto)")
    p.add_argument("--examples", type=Path, default=PROJECT_ROOT / "demo_images")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    return p.parse_args()


def device_label(device: str) -> str:
    """Readable device name for the summary, e.g. 'CUDA (NVIDIA GeForce RTX 5070)'."""
    import torch

    if device == "mps":
        return "MPS (Apple GPU)"
    if device == "cpu":
        return "CPU"
    return f"CUDA ({torch.cuda.get_device_name(0)})"


def summarize(result, elapsed_ms: float, device: str) -> str:
    """Markdown summary: detections per group with counts, plus timing and device."""
    counts = Counter(result.names[int(c)] for c in result.boxes.cls)
    lines = [f"**{len(result.boxes)} objects detected**", ""]
    for group, classes in GROUPS.items():
        found = [f"{c} ×{counts[c]}" for c in classes if counts[c]]
        lines.append(f"- **{GROUP_LABELS[group]}:** {', '.join(found) if found else 'none'}")
    # Main figure: wall-clock time for the whole detection (correct on every device). Ultralytics'
    # per-stage "inference" time is shown only off MPS: its timer does not wait for the Apple GPU,
    # so on MPS it reports ~6 ms instead of the real ~140 ms.
    model_ms = "" if device == "mps" else f" (model inference {result.speed['inference']:.0f} ms)"
    lines += ["", f"Detection time: **{elapsed_ms:.0f} ms**{model_ms} on **{device_label(device)}**, "
                  f"image size {IMGSZ}"]
    return "\n".join(lines)


def build_app(weights: Path, device: str, examples_dir: Path) -> gr.Blocks:
    from ultralytics import YOLO

    model = YOLO(weights)  # loaded once, shared by all requests
    examples = sorted(str(p) for p in examples_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS) if examples_dir.is_dir() else []
    if examples:
        model.predict(examples[0], imgsz=IMGSZ, device=device, verbose=False)  # warm-up

    def detect(image_path, conf):
        if image_path is None:
            return None, "Upload an image or click one of the examples."
        t0 = time.perf_counter()
        result = model.predict(image_path, imgsz=IMGSZ, conf=conf, iou=DEFAULT_IOU, device=device, verbose=False)[0]
        elapsed = (time.perf_counter() - t0) * 1000
        annotated = result.plot()[:, :, ::-1]  # BGR -> RGB for display
        return annotated, summarize(result, elapsed, device)

    with gr.Blocks(title="Basketball Action Detector", analytics_enabled=False) as app:
        gr.Markdown(
            "# Basketball Foul Play and Object Detection (YOLOv11)\n"
            "A YOLOv11m detector that finds players, their actions (in the air or on the ground), "
            "the ball, rim, referees and jersey numbers in a still match image, to help referees review plays faster."
        )
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="filepath", label="Input image", sources=["upload"])
                conf = gr.Slider(0.05, 0.95, value=DEFAULT_CONF, step=0.05, label="Confidence threshold")
                btn = gr.Button("Detect", variant="primary")
                if examples:
                    gr.Examples(examples=examples, inputs=inp, label="Test-set examples (click one)")
            with gr.Column():
                out_img = gr.Image(type="numpy", label="Detections")
                out_txt = gr.Markdown()
        btn.click(detect, inputs=[inp, conf], outputs=[out_img, out_txt])
        inp.change(detect, inputs=[inp, conf], outputs=[out_img, out_txt])      # run on upload / example click
        conf.release(detect, inputs=[inp, conf], outputs=[out_img, out_txt])    # re-run when the slider is released
    return app


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")
    device = select_device(args.device)
    print(f"Model: {args.weights}  |  device: {device}  |  imgsz: {IMGSZ}  |  iou: {DEFAULT_IOU}")
    app = build_app(args.weights, device, args.examples)
    # System fonts only, so the page makes no request to Google Fonts (works offline).
    theme = gr.themes.Default(font=["ui-sans-serif", "system-ui", "sans-serif"],
                              font_mono=["ui-monospace", "monospace"])
    app.launch(server_name="127.0.0.1", server_port=args.port, share=False,
               inbrowser=not args.no_browser, theme=theme)


if __name__ == "__main__":
    main()
