# Clothing Tag Detection using YOLOv8

A computer vision project for detecting clothing tags
in video recordings using a fine-tuned YOLOv8s model.

The model was trained on a custom dataset of manually
annotated images extracted from retail surveillance videos.

## Features

- Clothing tag detection
- Video playback with bounding boxes
- Confidence score visualization
- Adjustable playback speed
- Automatic GPU/CPU selection
- FPS monitoring

## Technologies

- Python 3.11
- PyTorch
- Ultralytics YOLOv8
- OpenCV
- CUDA
- Label Studio

## Training configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8s |
| Epochs | 50 |
| Batch size | 2 |
| Training image size | 1024 |
| Inference image size | 2048 |
| Optimizer | AdamW |
| Initial learning rate | 0.0005 |
| GPU | NVIDIA RTX 5060 Ti |

## Validation results

Results obtained at epoch 50:

| Metric | Value |
|---|---|
| Precision | 91.48% |
| Recall | 56.51% |
| mAP50 | 61.62% |
| mAP50-95 | 19.38% |

The included best.pt checkpoint may have different
metrics from the final epoch.

## Installation

Python 3.11 is recommended.

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Place a video named TestVideo.avi in the project directory.

```bash
python test.py
```

## Controls

| Key | Action |
|---|---|
| Space | Pause / Resume |
| A | Decrease playback speed |
| D | Increase playback speed |
| S | Reset playback speed |
| Q | Exit |
| Esc | Exit |

## Limitations

The model is an educational prototype trained on a
relatively small dataset. Detection performance may
vary depending on lighting, camera angle, object size
and occlusion.

## Author

Andrey Timofeev

Moscow Institute of Physics and Technology (MIPT)