# football-vision

End-to-end pipeline for **detecting**, **tracking**, and **analysing** players in broadcast American-football footage using deep learning and computer vision.

## Features

| Stage | Module | Description |
|---|---|---|
| Detection | `src/detection.py` | YOLOv8-based player & ball detection with FP16 support |
| Tracking | `src/tracking.py` | Multi-object tracking via ByteTrack with camera-cut and zoom detection |
| Team ID | `src/team_classifier.py` | Jersey-colour clustering (K-Means on HSV) |
| Actions | `src/action_classifier.py` | Classify per-player actions (stationary, sprinting, cutting, …) |
| Field Map | `src/field_mapper.py` | Homography transform — pixel coords → yard-line coords |
| Annotation | `src/annotator.py` | Draw boxes, labels, trails, and a live mini-map |
| Video I/O | `src/video_io.py` | Read/write video files with OpenCV |
| Data Export | `main.py` | CSV and JSON-lines per-frame per-player data dumps |

## Project Structure

```
football-vision/
├── main.py                 # CLI entry point & pipeline orchestration
├── config.py               # Dataclass with all tuneable parameters
├── requirements.txt
├── README.md
├── models/                 # Downloaded model weights (auto-populated)
├── output/                 # Processed video & reports
├── src/
│   ├── __init__.py
│   ├── detection.py        # YOLOv8 person + ball detection
│   ├── tracking.py         # ByteTrack persistent ID assignment
│   ├── team_classifier.py  # Jersey colour K-Means clustering
│   ├── action_classifier.py # Heuristic + pose action classification
│   ├── field_mapper.py     # Pixel ↔ yard homography mapping
│   ├── annotator.py        # Bounding boxes, trails, mini-map overlay
│   ├── video_io.py         # VideoReader / VideoWriter wrappers
│   └── utils.py            # Shared helpers (bbox conversion, IoU, crop)
└── tests/
    ├── test_detection.py
    ├── test_tracking.py
    ├── test_team_classifier.py
    ├── test_action_classifier.py
    ├── test_field_mapper.py
    ├── test_annotator.py
    ├── test_video_io.py
    └── test_main.py
```

## Prerequisites

- **Python 3.10+**
- A CUDA-capable GPU is recommended but not required (the pipeline falls back to CPU automatically).
- For interactive field calibration, install `opencv-python` instead of `opencv-python-headless`.

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-user>/Mini-FB-Tracking-model.git
cd Mini-FB-Tracking-model/football-vision

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Model Downloads

YOLOv8 weights are downloaded automatically on first run. If you want to pre-download them:

```bash
# Standard detection model
python -c "from ultralytics import YOLO; YOLO('yolov8x.pt')"

# Pose model (optional, for TIER 2 action classification)
python -c "from ultralytics import YOLO; YOLO('yolov8x-pose.pt')"
```

Weights are cached by Ultralytics (typically `~/.config/Ultralytics/`), not in the `models/` directory.

## Usage

### Basic

```bash
# Run with defaults (reads sample.mp4, writes to output/annotated.mp4)
python main.py

# Override input/output paths
python main.py --input game_clip.mp4 --output output/game_annotated.mp4

# Use a smaller model for faster inference
python main.py --model yolov8s.pt

# Force CPU inference
python main.py --device cpu
```

### Performance Tuning

```bash
# Enable FP16 (half-precision) on GPU — ~1.5× faster
python main.py --half

# Skip detection on every other frame (2× speedup, positions interpolated)
python main.py --detect-every-n 2

# Combine both for maximum speed
python main.py --half --detect-every-n 3
```

### ROI Masking

Broadcast footage often has score overlays at the top and ticker at the bottom. Mask those zones to avoid false detections:

```bash
# Ignore the top 10% and bottom 15% of the frame
python main.py --roi-mask-top 0.10 --roi-mask-bottom 0.15
```

### Live Preview

```bash
# Show annotated frames in a window (press 'q' to quit)
python main.py --input game.mp4 --preview

# Process only frames 100–500 (useful for debugging)
python main.py --input game.mp4 --frame-range 100 500
```

### Data Export

```bash
# Export per-frame, per-player data as CSV
python main.py --input game.mp4 --output-format csv

# Export as JSON-lines
python main.py --input game.mp4 --output-format json
```

The export file is saved alongside the output video (e.g. `output/annotated_data.csv`).

**CSV columns:**

| Column | Description |
|---|---|
| `frame` | Frame index |
| `timestamp` | Seconds from start |
| `track_id` | Persistent player ID |
| `team` | Team assignment (0, 1, or -1 for referee) |
| `bbox_x1..y2` | Bounding box pixel coordinates |
| `center_x`, `center_y` | Bounding box centre |
| `field_x`, `field_y` | Field coordinates in yards (if calibrated) |
| `speed_mph` | Estimated speed (if calibrated) |
| `action` | Primary action label |

### CLI Reference

| Flag | Type | Default | Description |
|---|---|---|---|
| `--input` | str | `sample.mp4` | Path to input video |
| `--output` | str | `output/annotated.mp4` | Path for annotated output |
| `--model` | str | `yolov8x.pt` | YOLOv8 checkpoint name or path |
| `--confidence` | float | `0.35` | Minimum detection confidence |
| `--device` | str | auto | `cpu`, `cuda`, or `mps` |
| `--half` | flag | off | Use FP16 inference on GPU |
| `--detect-every-n` | int | `1` | Run detection every Nth frame |
| `--preview` | flag | off | Show live OpenCV preview window |
| `--frame-range` | int int | all | Process only frames START..END |
| `--output-format` | str | none | `csv` or `json` per-frame data export |
| `--roi-mask-top` | float | `0.0` | Fraction of frame height to mask at top |
| `--roi-mask-bottom` | float | `0.0` | Fraction of frame height to mask at bottom |
| `--calibrate` | flag | off | Interactive field calibration, then exit |
| `--log-level` | str | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |

Additional parameters (IoU threshold, tracker type, team count, field dimensions, annotation toggles, action classifier thresholds, etc.) can be edited in `config.py`.

## Field Calibration Walkthrough

Field calibration maps pixel coordinates to real-world yard-line positions, enabling speed (mph) and distance (yards) calculations.

### Step 1 — Run the calibration tool

```bash
python main.py --calibrate --input game_clip.mp4
```

An OpenCV window will open showing the first frame.

### Step 2 — Click 4 landmarks

Click 4 clearly identifiable points on the field (e.g. corners of the end zone, yard-line intersections with the sideline). The points are numbered as you click.

### Step 3 — Enter yard coordinates

After clicking, switch to the terminal. For each point you'll be prompted:

```
Point 1 pixel=(342, 510) → enter yard coords as 'x,y': 0,0
Point 2 pixel=(1580, 508) → enter yard coords as 'x,y': 100,0
Point 3 pixel=(1420, 280) → enter yard coords as 'x,y': 100,53.3
Point 4 pixel=(500, 282) → enter yard coords as 'x,y': 0,53.3
```

The coordinate system is: X = yards from the left goal line (0–100), Y = yards from the near sideline (0–53.3).

### Step 4 — Verify

The calibration is saved to `calibration.json`. On subsequent runs the pipeline loads it automatically and populates field coordinates, speed, and the mini-map overlay.

### Without Calibration

If no `calibration.json` exists, the pipeline still works but:
- Speed is shown in pixels/frame (not mph).
- The mini-map overlay is disabled.
- Distance is not calculated in the game report.

## Output

After processing, the pipeline produces:

1. **Annotated video** — bounding boxes coloured by team, track IDs, action labels, motion trails, ball marker, legend, and frame counter.
2. **Game report** (`output/game_report.json`) — summary statistics:
   - Total unique players tracked
   - Average players visible per frame
   - Per-player: team, most common action, max speed, total distance
   - Per-stage timing breakdown (ms/call)
3. **Data export** (optional) — per-frame per-player CSV or JSON-lines file.

### Example Output Description

The annotated video contains:
- **Bounding boxes** around each player, coloured by team (e.g. orange-red vs blue).
- **Track ID** label above each box (`#1`, `#2`, …).
- **Action label** below each box (e.g. `sprinting · 18 mph`).
- **Motion trails** — fading polylines showing each player's recent path.
- **Ball marker** — orange circle with "BALL" label.
- **Legend** (top-left) — team colours and player counts.
- **Frame counter** (top-right) — frame number and timestamp.
- **Mini-map** (bottom-right, if calibrated) — 200×120px bird's-eye view of the field with coloured dots for each player.

## Robustness Features

| Feature | Description |
|---|---|
| **Camera cuts** | Detects when most tracks jump a large distance; resets the tracker. |
| **Zoom changes** | Detects when most bbox areas change by >35% simultaneously; resets the tracker. |
| **Replay detection** | Compares frame fingerprints against a rolling buffer; pauses tracking during replays. |
| **ROI masking** | Ignores detections in the top/bottom margins (score overlays, tickers). |
| **Frame skipping** | Runs detection every Nth frame with linear interpolation for ~N× speedup. |
| **Graceful errors** | Single-frame failures are logged and skipped. Ctrl+C saves partial output. |

## Known Limitations

- **Warmup jackets / undershirts** that differ from game jerseys will confuse team classification until the colour buffer flushes (~10 frames).
- **White jerseys on a white field boundary** reduce team-colour separation quality due to low hue information.
- **Action classifier thresholds** (px/frame) must be tuned per camera angle and zoom level. Use `ActionClassifier.calibrate()` on a short clip to find good starting values.
- **Replay detection** uses a simple frame-similarity heuristic; it may miss slow-motion replays or flag legitimate similar plays.
- **Auto field-line detection** (MODE 2) is experimental and unreliable — always use manual calibration for production.
- **Pose-based actions** (TIER 2) require a GPU and the `yolov8x-pose.pt` model; they are disabled by default.
- **Interactive calibration** requires `opencv-python` (not `opencv-python-headless`) for GUI windows.
- **Speed/distance accuracy** depends entirely on calibration quality; a 4-point homography is a planar approximation and has errors far from the calibration points.

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run a specific test module
pytest tests/test_detection.py -v

# Run with coverage (if pytest-cov installed)
pytest tests/ --cov=src --cov-report=term-missing
```

## License

MIT
