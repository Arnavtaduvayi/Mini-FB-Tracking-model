# football-vision

End-to-end pipeline for **detecting**, **tracking**, and **analysing** players in broadcast American-football footage using deep learning and computer vision.

## Features

| Stage | Module | Description |
|---|---|---|
| Detection | `src/detection.py` | YOLOv8-based player & ball detection |
| Tracking | `src/tracking.py` | Multi-object tracking via ByteTrack or BoT-SORT |
| Team ID | `src/team_classifier.py` | Jersey-colour clustering (K-Means on HSV) |
| Actions | `src/action_classifier.py` | Classify per-player actions (standing, sprinting, tackling, …) |
| Field Map | `src/field_mapper.py` | Homography transform — pixel coords → yard-line coords |
| Annotation | `src/annotator.py` | Draw boxes, labels, trails, and a live mini-map |
| Video I/O | `src/video_io.py` | Read/write video files with OpenCV |

## Project Structure

```
football-vision/
├── main.py                 # CLI entry point
├── config.py               # Dataclass with all tuneable parameters
├── requirements.txt
├── README.md
├── models/                 # Downloaded model weights (auto-populated)
├── output/                 # Processed video output
├── src/
│   ├── __init__.py
│   ├── detection.py
│   ├── tracking.py
│   ├── team_classifier.py
│   ├── action_classifier.py
│   ├── field_mapper.py
│   ├── annotator.py
│   ├── video_io.py
│   └── utils.py
└── tests/
    └── test_detection.py
```

## Prerequisites

- Python 3.10+
- A CUDA-capable GPU is recommended but not required (the pipeline falls back to CPU automatically).

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd football-vision

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run with defaults (reads sample.mp4, writes to output/annotated.mp4)
python main.py

# Override input/output paths and confidence threshold
python main.py --input game_clip.mp4 --output output/game_annotated.mp4 --confidence 0.4

# Force CPU inference
python main.py --device cpu

# Use a smaller YOLO model for faster inference
python main.py --model yolov8s.pt
```

### CLI Arguments

| Flag | Type | Default | Description |
|---|---|---|---|
| `--input` | str | `sample.mp4` | Path to input video |
| `--output` | str | `output/annotated.mp4` | Path for annotated output |
| `--model` | str | `yolov8x.pt` | YOLOv8 checkpoint name or path |
| `--confidence` | float | `0.35` | Minimum detection confidence |
| `--device` | str | auto | `cpu`, `cuda`, or `mps` |

All other parameters (IoU threshold, tracker type, team count, field dimensions, …) can be edited in `config.py`.

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT
